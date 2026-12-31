"""
Arteria/vena, fase A (2026-12-30): reentrenamiento con más datos y más contexto.

Diferencias con av_classifier.py (16 fotos de DRIVE, parches de 64 px, solo entropía cruzada):
  - Datos: RITE training, HRF-AV, LES-AV (SMDG) y RAV desarrollo (ds010 + lote 2).
  - La foto se recorta al campo retinal y se lleva a FOV = 1024 px, igual para toda cámara.
  - Parches de 512 px: la red ve el recorrido del vaso, no solo su color local.
  - Salidas: arteria, vena (sigmoides independientes, un cruce puede ser ambas) y radio.
  - Pérdida: BCE + Dice + arteria-contra-vena en píxeles de vaso + 0.1 * radio L1 en el
    esqueleto (MARVEL, ec. 4). La ley de Murray queda para la fase B.

RAV `sellado/` NO se usa: los pares salen solo de las clases ds010_par y desarrollo del manifiesto.
El holdout se fija antes de entrenar (splits.json) y no elige época: se usa la última.

  python3 -m vascular.av_seg --prepare --respaldo <Mirada/fundus_images> --cache <carpeta>
  python3 -m vascular.av_seg --train --cache <carpeta> --output models/av_seg_a.pth
  python3 -m vascular.av_seg --evaluate --cache <carpeta> --output models/av_seg_a.pth
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from fundus.color_balance import gray_world_balance, remove_reflections
from fundus.disc_seg import fov_square
from vascular.unet_model import UNet, get_device

FOV_PX = 1024
PATCH = 512
RADIUS_UNIT = 8.0  # el canal de radio se predice en unidades de 8 px (a FOV 1024)
RITE_DIR = "fundus_images/dataset_drive_av/AV_groundTruth"
PREVIOUS_MODEL = "models/av_classifier_gw.pth"  # contra el que se compara en --evaluate
SOURCE_WEIGHT = {"rite": 0.2, "hrf": 0.3, "les": 0.15, "rav": 0.35}


# ------------------------------------------------------------------------------------- etiquetas

def read_label(path, source):
    """Retorna (arteria, vena, ignorar), booleanos, en la grilla original.
    El verde es cruce en RITE y 'desconocido' en RAV; en HRF no está documentado y se ignora."""
    if source == "les":
        a = np.array(Image.open(path[0]).convert("L")) > 127
        v = np.array(Image.open(path[1]).convert("L")) > 127
        return a, v, np.zeros_like(a)
    rgb = np.array(Image.open(path[0]).convert("RGB")) > 127
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    a, v = r & ~g, b & ~g
    if source == "rite":
        cross = g & ~r & ~b
        return a | cross, v | cross, r & g & b
    return a, v, g


def list_cases(respaldo: Path):
    cases = []
    for split in ("training", "test"):
        d = Path(RITE_DIR) / split
        for av in sorted((d / "av").glob("*.png")):
            img = d / "images" / f"{av.stem}.tif"
            if img.exists():
                cases.append(dict(id=f"rite_{av.stem}", source="rite", img=img, lab=[av],
                                  group="test" if split == "test" else "train"))
    hrf = respaldo / "dataset_hrf"
    imgs = {p.stem: p for p in (hrf / "all/images").iterdir()}
    for av in sorted((hrf / "HRF_AV_GT").glob("*_AVmanual.png")):
        k = av.stem.replace("_AVmanual", "")
        cases.append(dict(id=f"hrf_{k}", source="hrf", img=imgs[k], lab=[av], group=k.split("_")[1]))
    sm = respaldo / "dataset_smdg"
    for a in sorted((sm / "vessel-artery/vessel-artery").glob("LES-AV-*.png")):
        cases.append(dict(id=a.stem, source="les", img=sm / "full-fundus/full-fundus" / a.name,
                          lab=[a, sm / "vessel-vein/vessel-vein" / a.name], group="les"))
    meta = {r["id"]: r for r in csv.DictReader(open(respaldo / "dataset_rav/dataset/metadata.csv"))}
    for r in csv.DictReader(open(respaldo / "dataset_rav_lote2/MANIFEST_LOTE2.csv")):
        if r["clase"] not in ("ds010_par", "desarrollo"):
            continue
        assert "sellado" not in r["foto_ruta"] + r["mascara_ruta"], r
        m = meta[r["sample_id"].split("_")[1]]
        # sin ID de paciente: mismo equipo+edad+sexo se trata como el mismo, para no filtrar al holdout
        cases.append(dict(id=r["sample_id"], source="rav", img=respaldo / r["foto_ruta"],
                          lab=[respaldo / r["mascara_ruta"]],
                          group="|".join((m["device"], m["patient_age"], m["patient_sex"]))))
    return cases


def assign_splits(cases, seed=20261230):
    """train / val (solo vigilancia) / holdout (se mide una vez, al final)."""
    rng = random.Random(seed)
    out = {}
    rite = [c["id"] for c in cases if c["source"] == "rite" and c["group"] == "train"]
    rng.shuffle(rite)
    out.update({i: "val" if k < 2 else "train" for k, i in enumerate(rite)})
    out.update({c["id"]: "holdout" for c in cases if c["source"] == "rite" and c["group"] == "test"})
    for g in ("h", "dr", "g"):
        ids = [c["id"] for c in cases if c["source"] == "hrf" and c["group"] == g]
        rng.shuffle(ids)
        out.update({i: "holdout" if k < 4 else "val" if k < 5 else "train" for k, i in enumerate(ids)})
    out.update({c["id"]: "train" for c in cases if c["source"] == "les"})
    groups = sorted({c["group"] for c in cases if c["source"] == "rav"})
    rng.shuffle(groups)
    n = {"holdout": 0, "val": 0}
    for g in groups:
        ids = [c["id"] for c in cases if c["source"] == "rav" and c["group"] == g]
        s = "holdout" if n["holdout"] < 26 else "val" if n["val"] < 6 else "train"
        if s != "train":
            n[s] += len(ids)
        out.update({i: s for i in ids})
    return out


# ----------------------------------------------------------------------------------- preparación

def standardize(image_bgr):
    """gray-world + reflejos, recorte al campo y FOV a 1024 px. Retorna (rgb, (x0, y0, lado))."""
    clean = remove_reflections(gray_world_balance(image_bgr))
    # fuera del campo, negro puro (en DRIVE el balance de blancos amplifica el ruido del fondo)
    fov = (image_bgr.max(axis=2) > 15).astype(np.uint8)
    k = np.ones((5, 5), np.uint8)
    fov = cv2.morphologyEx(cv2.morphologyEx(fov, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    clean = clean * fov[..., None]
    _, x0, y0, side = fov_square(image_bgr)
    interp = cv2.INTER_AREA if side > FOV_PX else cv2.INTER_CUBIC
    sq = crop_square(clean, x0, y0, side)
    return cv2.cvtColor(cv2.resize(sq, (FOV_PX, FOV_PX), interpolation=interp), cv2.COLOR_BGR2RGB), (x0, y0, side)


def crop_square(a, x0, y0, side):
    h, w = a.shape[:2]
    out = np.zeros((side, side) + a.shape[2:], a.dtype)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x0 + side), min(h, y0 + side)
    out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = a[sy0:sy1, sx0:sx1]
    return out


def prepare_case(job):
    from skimage.morphology import skeletonize
    c, dst = job
    bgr = cv2.imread(str(c["img"]))
    if bgr is None:  # .tif de DRIVE con compresión que OpenCV no lee
        bgr = np.array(Image.open(c["img"]).convert("RGB"))[:, :, ::-1].copy()
    a, v, ign = read_label(c["lab"], c["source"])
    assert a.shape == bgr.shape[:2], (c["id"], a.shape, bgr.shape)
    rgb, (x0, y0, side) = standardize(bgr)

    def rs(m):
        m = cv2.resize(crop_square(m.astype(np.float32), x0, y0, side), (FOV_PX, FOV_PX),
                       interpolation=cv2.INTER_AREA if side > FOV_PX else cv2.INTER_LINEAR)
        return m >= 0.4
    a, v, ign = rs(a), rs(v), rs(ign)
    vessel = a | v | ign
    dist = cv2.distanceTransform(vessel.astype(np.uint8), cv2.DIST_L2, 5)
    radius = np.where(skeletonize(vessel) & ~ign, dist, 0).astype(np.float32)
    lab = a.astype(np.uint8) | (v.astype(np.uint8) << 1) | (ign.astype(np.uint8) << 2)
    rad8 = np.clip(np.round(radius * 8), 0, 255).astype(np.uint8)  # 1/8 px
    np.save(dst / f"{c['id']}.npy", np.dstack([rgb, lab, rad8]))
    return c["id"], int(a.sum()), int(v.sum())


def prepare(args):
    from multiprocessing import Pool
    dst = Path(args.cache)
    dst.mkdir(parents=True, exist_ok=True)
    cases = list_cases(Path(args.respaldo))
    split = assign_splits(cases)
    t = time.time()
    with Pool(3) as p:
        for i, na, nv in p.imap_unordered(prepare_case, [(c, dst) for c in cases]):
            if min(na, nv) < 500:
                print(f"[AVISO] {i}: arteria {na} px, vena {nv} px")
    index = [dict(id=c["id"], source=c["source"], split=split[c["id"]], img=str(c["img"]),
                  lab=[str(x) for x in c["lab"]]) for c in cases]
    (dst / "splits.json").write_text(json.dumps(index, indent=1))
    count = {}
    for c in index:
        count[(c["source"], c["split"])] = count.get((c["source"], c["split"]), 0) + 1
    print(f"[OK] {len(cases)} fotos en {time.time() - t:.0f}s:", count)


# --------------------------------------------------------------------------------------- dataset

def normalize(rgb):
    """Media/desvío del campo, por foto (robusto a cámara)."""
    x = rgb.astype(np.float32) / 255.0
    fov = rgb.max(axis=2) > 15
    if fov.sum() < 100:
        fov = np.ones(fov.shape, bool)
    x = (x - x[fov].mean(0)) / (x[fov].std(0) + 1e-3)
    x[~fov] = 0
    return x.transpose(2, 0, 1)


class AVDataset(torch.utils.data.Dataset):
    def __init__(self, cache, index, length):
        self.by_source = {}
        for c in index:
            self.by_source.setdefault(c["source"], []).append(np.load(Path(cache) / f"{c['id']}.npy", mmap_mode="r"))
        self.sources = list(self.by_source)
        self.weights = [SOURCE_WEIGHT[s] for s in self.sources]
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, _):
        src = random.choices(self.sources, self.weights)[0]
        arr = random.choice(self.by_source[src])
        ang, sc = random.uniform(0, 360), random.uniform(0.75, 1.35)
        rho, th = 0.42 * FOV_PX * random.random() ** 0.5, random.uniform(0, 2 * np.pi)
        cx, cy = FOV_PX / 2 + rho * np.cos(th), FOV_PX / 2 + rho * np.sin(th)
        M = cv2.getRotationMatrix2D((cx, cy), ang, sc)
        M[:, 2] += (PATCH / 2 - cx, PATCH / 2 - cy)
        rgb = cv2.warpAffine(np.array(arr[..., :3]), M, (PATCH, PATCH), flags=cv2.INTER_LINEAR)
        lr = cv2.warpAffine(np.array(arr[..., 3:]), M, (PATCH, PATCH), flags=cv2.INTER_NEAREST)
        if random.random() < 0.5:
            rgb, lr = rgb[:, ::-1], lr[:, ::-1]
        x = rgb.astype(np.float32)
        black = x.max(2) <= 15
        # color: la razón entre canales distingue A de V, así que se perturba con moderación
        x *= np.random.uniform(0.88, 1.12, 3).astype(np.float32)
        x = 255.0 * (np.clip(x, 0, 255) / 255.0) ** random.uniform(0.7, 1.4)
        if random.random() < 0.3:
            x = cv2.GaussianBlur(x, (0, 0), random.uniform(0.5, 1.8))
        if random.random() < 0.3:
            x += np.random.normal(0, random.uniform(1, 6), x.shape).astype(np.float32)
        x = np.clip(x, 0, 255).astype(np.uint8)
        x[black] = 0
        lab, rad = lr[..., 0], lr[..., 1].astype(np.float32) / 8 * sc / RADIUS_UNIT
        y = np.stack([lab & 1, (lab >> 1) & 1, (lab >> 2) & 1, rad]).astype(np.float32)
        return torch.from_numpy(normalize(x)), torch.from_numpy(y)


def av_loss(out, y):
    a, v, ign, rad = y[:, 0], y[:, 1], y[:, 2], y[:, 3]
    keep = 1 - ign
    seg, target = out[:, :2], y[:, :2]
    bce = (F.binary_cross_entropy_with_logits(seg, target, reduction="none") * keep[:, None]).mean()
    p = torch.sigmoid(seg) * keep[:, None]
    t = target * keep[:, None]
    dice = 1 - ((2 * (p * t).sum((0, 2, 3)) + 1) / (p.sum((0, 2, 3)) + t.sum((0, 2, 3)) + 1)).mean()
    # arteria contra vena, solo donde la etiqueta es pura; cada clase pesa la mitad
    pa, pv = a * (1 - v) * keep, v * (1 - a) * keep
    d = out[:, 0] - out[:, 1]
    vs = 0.5 * ((F.softplus(-d) * pa).sum() / (pa.sum() + 1) + (F.softplus(d) * pv).sum() / (pv.sum() + 1))
    sk = (rad > 0).float()
    lrad = ((out[:, 2] - rad).abs() * sk).sum() / (sk.sum() + 1)
    return bce + dice + 0.5 * vs + 0.1 * lrad, (bce, dice, vs, lrad)


# ------------------------------------------------------------------------------------ inferencia

@torch.no_grad()
def predict_square(net, rgb1024, flip=True):
    """(arteria, vena) en la grilla de 1024. La foto entera entra de una vez (sin baldosas)."""
    dev = next(net.parameters()).device
    x = torch.from_numpy(normalize(rgb1024))[None].to(dev)
    with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
        p = torch.sigmoid(net(x)[:, :2].float())
        if flip:
            p = (p + torch.sigmoid(net(x.flip(-1))[:, :2].float()).flip(-1)) / 2
    return p[0].cpu().numpy()


def predict_av(net, image_bgr, flip=True):
    """(p_arteria, p_vena) en píxeles de la foto original: mismo contrato que get_av_probs()."""
    rgb, (x0, y0, side) = standardize(image_bgr)
    p = predict_square(net, rgb, flip)
    h, w = image_bgr.shape[:2]
    out = np.zeros((2, h, w), np.float32)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x0 + side), min(h, y0 + side)
    for k in range(2):
        big = cv2.resize(p[k], (side, side), interpolation=cv2.INTER_LINEAR)
        out[k, sy0:sy1, sx0:sx1] = big[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
    return out[0], out[1]


def load_av_seg(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = UNet(out_ch=3, base=ck["base_channels"], depth=ck["depth"])
    net.load_state_dict(ck["state_dict"])
    return net.to(get_device()).eval()


# --------------------------------------------------------------------------------- entrenamiento

def balanced(conf):
    ra, rv = conf[0, 0] / max(conf[0].sum(), 1), conf[1, 1] / max(conf[1].sum(), 1)
    return (ra + rv) / 2, ra, rv


def confusion(pa, pv, a, v, ign):
    pred_a = pa >= pv
    ga, gv = a & ~v & ~ign, v & ~a & ~ign
    return np.array([[(ga & pred_a).sum(), (ga & ~pred_a).sum()], [(gv & pred_a).sum(), (gv & ~pred_a).sum()]], float)


def validate(net, cache, index):
    net.eval()
    conf = {}
    for c in index:
        arr = np.load(Path(cache) / f"{c['id']}.npy")
        p = predict_square(net, arr[..., :3], flip=False)
        lab = arr[..., 3]
        conf[c["source"]] = conf.get(c["source"], 0) + confusion(p[0], p[1], lab & 1 > 0, lab & 2 > 0, lab & 4 > 0)
    return {s: balanced(m)[0] for s, m in conf.items()}


def seed_worker(_):
    s = torch.initial_seed() % 2 ** 32
    random.seed(s)
    np.random.seed(s)
    cv2.setNumThreads(1)


def train(args):
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    index = json.loads((Path(args.cache) / "splits.json").read_text())
    tr = [c for c in index if c["split"] == "train"]
    va = [c for c in index if c["split"] == "val"]
    ds = AVDataset(args.cache, tr, args.patches)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers, drop_last=True,
                                     worker_init_fn=seed_worker, pin_memory=True)
    dev = get_device()
    net = UNet(out_ch=3, base=args.base, depth=args.depth).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(dl))
    scaler = torch.amp.GradScaler("cuda")
    state, start = Path(args.cache) / (Path(args.output).stem + "_resume.pt"), 1
    if args.resume and state.exists():
        s = torch.load(state, map_location="cpu", weights_only=False)
        net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        scaler.load_state_dict(s["scaler"]); start = s["epoch"] + 1
        torch.manual_seed(start)
    print(f"[INFO] {len(tr)} train, {len(va)} val; {sum(p.numel() for p in net.parameters()) / 1e6:.1f} M parámetros; "
          f"{len(dl)} pasos/época; desde época {start}", flush=True)
    for ep in range(start, args.epochs + 1):
        net.train(); t = time.time(); tot = np.zeros(5)
        for i, (x, y) in enumerate(dl):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                out = net(x)
            loss, parts = av_loss(out.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += [loss.item()] + [q.item() for q in parts]
            if args.max_steps and i + 1 >= args.max_steps:
                print(f"[PRUEBA] {(time.time() - t) / (i + 1):.2f} s/paso, memoria {torch.cuda.max_memory_allocated() / 1e9:.2f} GB, "
                      f"pérdida {tot[0] / (i + 1):.3f}")
                return
        tot /= len(dl)
        if not np.isfinite(tot[0]):
            raise RuntimeError("pérdida no finita")
        val = validate(net, args.cache, va)
        print(f"ep {ep:2d}/{args.epochs} pérdida {tot[0]:.3f} (bce {tot[1]:.3f} dice {tot[2]:.3f} av {tot[3]:.3f} radio {tot[4]:.3f}) | "
              "val exact. bal. " + " ".join(f"{s} {b:.3f}" for s, b in val.items()) + f" | {time.time() - t:.0f}s", flush=True)
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=ep), state)
    torch.save(dict(state_dict=net.state_dict(), base_channels=args.base, depth=args.depth, fov_px=FOV_PX,
                    epochs=args.epochs, val=val), args.output)
    print(f"[OK] guardado {args.output}")


def evaluate(args):
    """Holdout en la grilla original, modelo nuevo y el actual (get_av_probs) sobre los mismos píxeles."""
    from vascular.risk_score import get_av_probs
    net = load_av_seg(args.output) if not args.baseline_only else None
    index = [c for c in json.loads((Path(args.cache) / "splits.json").read_text()) if c["split"] == "holdout"]
    conf, rows = {}, []
    for c in index:
        bgr = cv2.imread(c["img"])
        if bgr is None:
            bgr = np.array(Image.open(c["img"]).convert("RGB"))[:, :, ::-1].copy()
        lab = read_label(c["lab"], c["source"])
        preds = {"actual": get_av_probs(bgr, Path(PREVIOUS_MODEL))}
        if net is not None:
            preds["nuevo"] = predict_av(net, bgr)
        for name, (pa, pv) in preds.items():
            m = confusion(pa, pv, *lab)
            conf[(c["source"], name)] = conf.get((c["source"], name), 0) + m
            rows.append(dict(id=c["id"], source=c["source"], model=name, balanced=balanced(m)[0]))
    for (s, name), m in sorted(conf.items()):
        b, ra, rv = balanced(m)
        per = [r["balanced"] for r in rows if r["source"] == s and r["model"] == name]
        print(f"{s:5s} {name:7s} n={len(per):2d} exact. balanceada {b:.3f} (arteria {ra:.3f}, vena {rv:.3f}) | "
              f"por foto: mediana {np.median(per):.3f} mín {min(per):.3f}")
    out = Path(args.cache) / ("eval_actual.json" if args.baseline_only else f"eval_{Path(args.output).stem}.json")
    out.write_text(json.dumps(rows, indent=1))


def main():
    p = argparse.ArgumentParser(description="Arteria/vena, fase A")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--train", action="store_true")
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--baseline-only", action="store_true")
    p.add_argument("--respaldo", default="fundus_images")
    p.add_argument("--cache", required=True)
    p.add_argument("--output", default="models/av_seg_a.pth")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patches", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--base", type=int, default=24)
    p.add_argument("--depth", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-steps", type=int, default=0)
    a = p.parse_args()
    if a.prepare:
        prepare(a)
    if a.train:
        train(a)
    if a.evaluate:
        evaluate(a)


if __name__ == "__main__":
    main()
