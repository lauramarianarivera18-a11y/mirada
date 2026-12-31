"""
Detector de lesiones de retinopatía (2026-12-30): microaneurismas, hemorragias, exudados duros y blandos.

U-Net entrenada con las máscaras de IDRiD parte A (54 fotos; 6 se apartan para vigilar y elegir los
umbrales) más fotos sin retinopatía de IDRiD parte B, para que aprenda a no marcar nada en una retina
sana. La prueba son las 27 fotos oficiales de IDRiD y las 34 sin retinopatía de su conjunto de prueba.
Parte de los pesos del modelo de arterias y venas (models/av_seg_a.pth), que ya conoce la retina.

Segunda etapa (models/lesion_seg.pth): 20 épocas más sumando sanas del entrenamiento de FIVES.

Uso en el reporte (vascular/risk_score.py): solo apoyo de fundus/retinopathy.py, no decide nada.
Fotos que superan el corte, sin RD / con RD: lesiones rojas (hemorragias o microaneurismas) FIVES
2/62 %, HRF 0/100 %, IDRiD 53/96 %; exudados duros FIVES 58/62 %, HRF 0/73 %, IDRiD 6/100 %. En FIVES
los reflejos de retinas jóvenes se marcan como exudados: por eso los exudados solo se dibujan.
IDRiD prueba, AUPR: exudados duros 0.85, blandos 0.72, hemorragias 0.63, microaneurismas 0.51.

La foto se recorta al campo retinal y se lleva a FOV = 1536 px. No se le aplica gray-world ni
remove_reflections(): esa función borra zonas brillantes, y los exudados lo son.

  python3 -m fundus.lesion_seg --prepare --cache <carpeta>
  python3 -m fundus.lesion_seg --train --cache <carpeta> --output <modelo.pth>
  python3 -m fundus.lesion_seg --evaluate --cache <carpeta> --output <modelo.pth>
Segunda etapa: --prepare con --fives <dataset_fives>, y --train con --init <modelo.pth> --epochs 20 --lr 3e-4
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

from fundus.disc_seg import fov_square
from vascular.av_seg import crop_square, seed_worker
from vascular.unet_model import UNet, get_device

FOV_PX = 1536
PATCH = 512
CLASSES = ("MA", "HE", "EX", "SE")
NAMES = {"MA": "microaneurismas", "HE": "hemorragias", "EX": "exudados duros", "SE": "exudados blandos"}
IDRID = Path("fundus_images/dataset_idrid")
SEG = IDRID / "A.%20Segmentation/A. Segmentation"
GRADING = IDRID / "B.%20Disease%20Grading/B. Disease Grading"
INIT_MODEL = "models/av_seg_a.pth"
DEFAULT_MODEL_PATH = "models/lesion_seg.pth"
# Filtro de marcas: (probabilidad máxima mínima, descartar si está pegada al borde del campo). Ajustado
# con las fotos de control de IDRiD y sanas de ajuste, conservando >= 90 % de los aciertos.
MARK_FILTER = {"MA": (0.9495, True), "HE": (0.9945, False), "EX": (0.7995, False), "SE": (0.7995, False)}
BORDER_PX = 40
# Área (px a FOV 1536) desde la que se informan lesiones rojas: p95 de las sanas de ajuste.
RED_AREA = {"MA": 247, "HE": 115}
COLORS_BGR = {"EX": (0, 255, 0), "SE": (255, 120, 0), "HE": (0, 0, 255), "MA": (0, 255, 255)}
HEALTHY_SHARE = 0.35  # recortes de fotos sin lesiones; la mitad de cada cámara si hay dos


def list_fives_healthy(fives: Path, n_val=25, seed=20261231):
    """Sanas (clase N) del conjunto de ENTRENAMIENTO de FIVES: retinas jóvenes con reflejos plateados
    que el modelo entrenado solo con IDRiD tomaba por exudados. El conjunto de prueba no se usa."""
    imgs = sorted((fives / "train" / "Original").glob("*_N.png"))
    random.Random(seed).shuffle(imgs)
    return [dict(id=f"fives_{p.stem}", split="val" if k < n_val else "train", img=str(p),
                 masks={c: None for c in CLASSES}, healthy=True) for k, p in enumerate(imgs)]


def list_cases(seed=20261230):
    cases = []
    for folder, split in (("a. Training Set", "train"), ("b. Testing Set", "test")):
        for img in sorted((SEG / "1. Original Images" / folder).glob("*.jpg")):
            masks = {}
            for c in CLASSES:
                hit = list((SEG / "2. All Segmentation Groundtruths" / folder).glob(f"*/{img.stem}_{c}.tif"))
                masks[c] = str(hit[0]) if hit else None  # sin archivo = sin esa lesión
            cases.append(dict(id=img.stem, split=split, img=str(img), masks=masks, healthy=False))
    rng = random.Random(seed)
    with_se = [c for c in cases if c["split"] == "train" and c["masks"]["SE"]]
    without = [c for c in cases if c["split"] == "train" and not c["masks"]["SE"]]
    for c in rng.sample(with_se, 3) + rng.sample(without, 3):
        c["split"] = "val"
    for folder, table, split, n in (("a. Training Set", "a. IDRiD_Disease Grading_Training Labels.csv", "train", 66),
                                    ("b. Testing Set", "b. IDRiD_Disease Grading_Testing Labels.csv", "test", None)):
        rows = csv.DictReader(open(GRADING / "2. Groundtruths" / table))
        ids = [r["Image name"] for r in rows if r["Retinopathy grade"] == "0"]
        ids = rng.sample(ids, n) if n else ids
        for k, i in enumerate(ids):
            cases.append(dict(id=f"sana_{split}_{i}", split="val" if split == "train" and k < 6 else split,
                              img=str(GRADING / "1. Original Images" / folder / f"{i}.jpg"),
                              masks={c: None for c in CLASSES}, healthy=True))
    return cases


def standardize(image_bgr):
    """Retorna (rgb de 1536 px, (x0, y0, lado)) con el exterior del campo en negro."""
    _, x0, y0, side = fov_square(image_bgr)
    sq = crop_square(image_bgr, x0, y0, side)
    sq = cv2.resize(sq, (FOV_PX, FOV_PX), interpolation=cv2.INTER_AREA if side > FOV_PX else cv2.INTER_CUBIC)
    fov = cv2.morphologyEx((sq.max(axis=2) > 15).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    fov = cv2.morphologyEx(fov, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    # solo la retina: fuera quedan textos de la cámara (en FIVES hay un carácter en la esquina que se
    # marcaba como exudado)
    _, comp, stats, _ = cv2.connectedComponentsWithStats(fov)
    if len(stats) > 1:
        fov = (comp == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    return cv2.cvtColor(sq * fov[..., None], cv2.COLOR_BGR2RGB), (x0, y0, side)


def field_stats(rgb):
    """Media y desvío del campo completo: normalizan igual un recorte y la foto entera."""
    s = rgb[::4, ::4]
    px = s[s.max(axis=2) > 15].astype(np.float32) / 255.0
    if len(px) < 100:
        px = s.reshape(-1, 3).astype(np.float32) / 255.0
    return px.mean(axis=0), px.std(axis=0) + 1e-3


def normalize(rgb, mean, std):
    x = (rgb.astype(np.float32) / 255.0 - mean) / std
    x[rgb.max(axis=2) == 0] = 0
    return x


def prepare_case(job):
    c, dst = job
    cv2.setNumThreads(1)
    bgr = cv2.imread(c["img"])
    rgb, (x0, y0, side) = standardize(bgr)
    lab = np.zeros((FOV_PX, FOV_PX), np.uint8)
    for k, name in enumerate(CLASSES):
        if c["masks"][name]:
            m = cv2.imread(c["masks"][name], cv2.IMREAD_UNCHANGED)
            m = m if m.ndim == 2 else m[..., :3].max(axis=2)
            assert m.shape == bgr.shape[:2], c["id"]
            m = cv2.resize(crop_square((m > 0).astype(np.float32), x0, y0, side), (FOV_PX, FOV_PX), interpolation=cv2.INTER_AREA)
            lab |= (m >= 0.35).astype(np.uint8) << k
    np.save(dst / f"{c['id']}.npy", np.dstack([rgb, lab]))
    return c["id"], [int(((lab >> k) & 1).sum()) for k in range(4)]


def prepare(args):
    from multiprocessing import Pool
    dst = Path(args.cache)
    dst.mkdir(parents=True, exist_ok=True)
    cases = list_cases() + (list_fives_healthy(Path(args.fives)) if args.fives else [])
    with Pool(4) as p:
        px = dict(p.imap_unordered(prepare_case, [(c, dst) for c in cases]))
    for c in cases:
        c["pixels"] = px[c["id"]]
        assert c["healthy"] or sum(c["pixels"]) > 0, c["id"]
    (dst / "cases.json").write_text(json.dumps(cases, indent=1))
    for s in ("train", "val", "test"):
        q = [c for c in cases if c["split"] == s]
        print(s, "con lesiones", sum(not c["healthy"] for c in q), "sanas", sum(c["healthy"] for c in q),
              "fotos por clase", {n: sum(c["pixels"][k] > 0 for c in q) for k, n in enumerate(CLASSES)})


class LesionDataset(torch.utils.data.Dataset):
    def __init__(self, cache, cases, length):
        self.length, self.sick, self.healthy = length, [], {}
        for c in cases:
            arr = np.load(Path(cache) / f"{c['id']}.npy", mmap_mode="r")
            mean, std = field_stats(np.array(arr[..., :3]))
            lab = np.array(arr[..., 3])
            centers = {}
            for k in range(4):  # un punto por lesión, así las grandes no acaparan los recortes
                n, _, _, cen = cv2.connectedComponentsWithStats(((lab >> k) & 1).astype(np.uint8))
                if n > 1:
                    centers[k] = cen[1:]
            group = self.healthy.setdefault(c["id"].split("_")[0], []) if c["healthy"] else self.sick
            group.append((arr, mean, std, centers))
        self.by_class = {k: [s for s in self.sick if k in s[3]] for k in range(4)}

    def __len__(self):
        return self.length

    def __getitem__(self, _):
        u = random.random()
        if u < 0.85 - HEALTHY_SHARE:
            k = random.randrange(4)
            arr, mean, std, centers = random.choice(self.by_class[k])
            cx, cy = random.choice(centers[k]) + np.random.uniform(-160, 160, 2)
        else:
            arr, mean, std, _ = random.choice(
                self.sick if u < 1 - HEALTHY_SHARE else random.choice(list(self.healthy.values())))
            rho, th = 0.45 * FOV_PX * random.random() ** 0.5, random.uniform(0, 2 * np.pi)
            cx, cy = FOV_PX / 2 + rho * np.cos(th), FOV_PX / 2 + rho * np.sin(th)
        cx, cy = float(cx), float(cy)
        ang, sc = random.uniform(0, 360), random.uniform(0.75, 1.35)
        M = cv2.getRotationMatrix2D((cx, cy), ang, sc)
        M[:, 2] += (PATCH / 2 - cx, PATCH / 2 - cy)
        # solo la ventana necesaria del archivo (el recorte rotado cabe en este radio)
        r = int(PATCH / sc * 0.71) + 4
        x0, y0 = max(0, int(cx) - r), max(0, int(cy) - r)
        win = np.array(arr[y0:int(cy) + r, x0:int(cx) + r])
        M[:, 2] += M[:, :2] @ (x0, y0)
        rgb = cv2.warpAffine(win[..., :3], M, (PATCH, PATCH), flags=cv2.INTER_LINEAR)
        lab = cv2.warpAffine(win[..., 3], M, (PATCH, PATCH), flags=cv2.INTER_NEAREST)
        if random.random() < 0.5:
            rgb, lab = rgb[:, ::-1], lab[:, ::-1]
        if random.random() < 0.2:
            rgb = cv2.GaussianBlur(np.ascontiguousarray(rgb), (0, 0), random.uniform(0.4, 1.2))
        out = rgb.max(axis=2) == 0
        x = normalize(rgb, mean, std)
        x = x * np.random.uniform(0.8, 1.2, 3).astype(np.float32) + np.random.uniform(-0.25, 0.25, 3).astype(np.float32)
        if random.random() < 0.3:
            x += np.random.normal(0, random.uniform(0.02, 0.12), x.shape).astype(np.float32)
        x[out] = 0
        y = np.stack([(lab >> k) & 1 for k in range(4)]).astype(np.float32)
        return torch.from_numpy(x.transpose(2, 0, 1).copy()).float(), torch.from_numpy(y)


def lesion_loss(logit, y):
    bce = F.binary_cross_entropy_with_logits(logit, y, pos_weight=logit.new_tensor([4.0, 2.0, 2.0, 2.0])[:, None, None])
    p = torch.sigmoid(logit)
    tp = (p * y).sum((0, 2, 3))
    dice = 1 - (2 * tp + 1) / (p.sum((0, 2, 3)) + y.sum((0, 2, 3)) + 1)
    present = (y.sum((0, 2, 3)) > 0).float()  # Dice solo de las clases presentes en el lote
    return 5 * bce + (dice * present).sum() / present.sum().clamp(min=1)


@torch.no_grad()
def predict_square(net, rgb, flip=True):
    """Probabilidades 4x1536x1536."""
    dev = next(net.parameters()).device
    x = torch.from_numpy(normalize(rgb, *field_stats(rgb)).transpose(2, 0, 1).copy())[None].float().to(dev)
    with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
        p = torch.sigmoid(net(x).float())
        if flip:
            p = (p + torch.sigmoid(net(x.flip(-1)).float()).flip(-1)) / 2
    return p[0].cpu().numpy()


def load_lesion_seg(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = UNet(out_ch=4, base=ck["base_channels"], depth=ck["depth"])
    net.load_state_dict(ck["state_dict"])
    return net.to(get_device()).eval(), ck.get("thresholds")


_cache = {}


def filter_marks(prob, rgb, thresholds):
    """Máscara y cantidad de marcas por clase tras MARK_FILTER."""
    fov = cv2.resize((rgb.max(axis=2) > 0).astype(np.uint8), (FOV_PX // 4, FOV_PX // 4), interpolation=cv2.INTER_NEAREST)
    dist = cv2.distanceTransform(np.pad(fov, 1), cv2.DIST_L2, 5)[1:-1, 1:-1] * 4
    near_border = cv2.resize(dist, (FOV_PX, FOV_PX)) < BORDER_PX
    masks, counts = {}, {}
    for k, name in enumerate(CLASSES):
        min_peak, drop_border = MARK_FILTER[name]
        n, lab = cv2.connectedComponents((prob[k] >= thresholds[name]).astype(np.uint8))
        px = np.nonzero(lab.ravel())[0]
        ids = lab.ravel()[px]
        peak = np.zeros(n, np.float32)
        np.maximum.at(peak, ids, prob[k].ravel()[px])
        keep = peak >= min_peak
        if drop_border:
            total = np.maximum(np.bincount(ids, minlength=n), 1)
            keep &= np.bincount(ids, weights=near_border.ravel()[px], minlength=n) / total <= 0.5
        keep[0] = False
        masks[name], counts[name] = keep[lab], int(keep.sum())
    return masks, counts


def draw_lesions(rgb, masks):
    """Foto y foto con las lesiones coloreadas, lado a lado (BGR)."""
    photo = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    marked = (photo * 0.65).astype(np.uint8)
    for name, color in COLORS_BGR.items():  # las rojas al final, encima de los exudados
        marked[cv2.dilate(masks[name].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = color
    for i, (name, color) in enumerate(COLORS_BGR.items()):
        cv2.putText(marked, NAMES[name], (12, 34 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    return np.hstack([photo, marked])


def detect_lesions(image_bgr, path=DEFAULT_MODEL_PATH):
    """image_bgr: foto ORIGINAL. Retorna (resultado para el reporte, imagen BGR), o (None, None) si
    falta el modelo."""
    if not Path(path).exists():
        return None, None
    if str(path) not in _cache:
        _cache[str(path)] = load_lesion_seg(path)
    net, thresholds = _cache[str(path)]
    rgb, _ = standardize(image_bgr)
    masks, counts = filter_marks(predict_square(net, rgb), rgb, thresholds)
    area = {n: int(m.sum()) for n, m in masks.items()}
    return {"red_lesions": any(area[n] > limit for n, limit in RED_AREA.items()),
            "counts": {NAMES[n]: c for n, c in counts.items()},
            "area_px": {NAMES[n]: a for n, a in area.items()}, "fov_px": FOV_PX}, draw_lesions(rgb, masks)


# ----------------------------------------------------------------------------------- evaluación

BINS = 1000


def pr_curve(pos, neg):
    """pos/neg: histogramas de probabilidad. Retorna (precisión, sensibilidad) por umbral ascendente."""
    tp, fp = pos[::-1].cumsum()[::-1], neg[::-1].cumsum()[::-1]
    return tp / np.maximum(tp + fp, 1), tp / max(pos.sum(), 1)


def average_precision(pos, neg):
    pr, re = pr_curve(pos, neg)
    pr, re = pr[::-1], re[::-1]
    return float((np.diff(np.r_[0, re]) * pr).sum())


def histograms(net, cache, cases, flip):
    pos, neg = np.zeros((4, BINS)), np.zeros((4, BINS))
    for c in cases:
        arr = np.load(Path(cache) / f"{c['id']}.npy")
        p = predict_square(net, arr[..., :3], flip)
        inside = arr[..., :3].max(axis=2) > 0
        for k in range(4):
            y = (arr[..., 3] >> k) & 1 > 0
            q = np.minimum((p[k] * BINS).astype(int), BINS - 1)
            pos[k] += np.bincount(q[y], minlength=BINS)
            neg[k] += np.bincount(q[inside & ~y], minlength=BINS)
    return pos, neg


def train(args):
    cv2.setNumThreads(1)  # antes de crear los procesos de carga: con hilos de OpenCV vivos se traban
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    cases = json.loads((Path(args.cache) / "cases.json").read_text())
    va = [c for c in cases if c["split"] == "val"]  # con las sanas: bajan la precisión si marca de más
    ds = LesionDataset(args.cache, [c for c in cases if c["split"] == "train"], args.patches)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers, drop_last=True,
                                     worker_init_fn=seed_worker, pin_memory=True)
    dev = get_device()
    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    resume_lesions = "classes" in ck  # seguir desde un modelo de lesiones: conserva la capa de salida
    net = UNet(out_ch=4, base=ck["base_channels"], depth=ck["depth"])
    own = net.state_dict()
    own.update({k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items() if resume_lesions or not k.startswith("out_conv")})
    net.load_state_dict(own)
    if not resume_lesions:
        torch.nn.init.constant_(net.out_conv.bias, -4.0)  # las lesiones ocupan <1 % de la foto
    net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(dl), pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda")
    state, start = Path(args.cache) / (Path(args.output).stem + "_resume.pt"), 1
    if args.resume and state.exists():
        s = torch.load(state, map_location="cpu", weights_only=False)
        net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        scaler.load_state_dict(s["scaler"]); start = s["epoch"] + 1
        torch.manual_seed(start)
    print(f"[INFO] {len(ds.sick)} fotos con lesiones, { {k: len(v) for k, v in ds.healthy.items()} } sanas; {len(dl)} pasos/época; desde época {start}", flush=True)
    for ep in range(start, args.epochs + 1):
        net.train(); t = time.time(); tot = 0.0
        for i, (x, y) in enumerate(dl):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                out = net(x)
            loss = lesion_loss(out.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
            if args.max_steps and i + 1 >= args.max_steps:
                net.eval(); histograms(net, args.cache, va[:1], True)
                print(f"[PRUEBA] {(time.time() - t) / (i + 1):.2f} s/paso, pérdida {tot / (i + 1):.3f}, "
                      f"memoria máx. con foto entera {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
                return
        if not np.isfinite(tot):
            raise RuntimeError("pérdida no finita")
        msg = ""
        if ep % 5 == 0 or ep == args.epochs:
            net.eval()
            pos, neg = histograms(net, args.cache, va, False)
            msg = " | val AUPR " + " ".join(f"{n} {average_precision(pos[k], neg[k]):.3f}" for k, n in enumerate(CLASSES))
        print(f"ep {ep:2d}/{args.epochs} pérdida {tot / len(dl):.3f}{msg} | {time.time() - t:.0f}s", flush=True)
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=ep), state)
    # umbral por clase: el de mejor F1 en validación
    net.eval()
    pos, neg = histograms(net, args.cache, va, True)
    thresholds = {}
    for k, n in enumerate(CLASSES):
        pr, re = pr_curve(pos[k], neg[k])
        thresholds[n] = float(np.argmax(2 * pr * re / np.maximum(pr + re, 1e-9)) / BINS)
    half = {k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}
    torch.save(dict(state_dict=half, base_channels=ck["base_channels"], depth=ck["depth"], fov_px=FOV_PX,
                    classes=CLASSES, thresholds=thresholds), args.output)
    print(f"[OK] guardado {args.output}; umbrales {thresholds}")


def evaluate(args):
    net, thr = load_lesion_seg(args.output)
    cases = [c for c in json.loads((Path(args.cache) / "cases.json").read_text()) if c["split"] == "test"]
    pos, neg = histograms(net, args.cache, [c for c in cases if not c["healthy"]], True)
    print("IDRiD prueba, 27 fotos con lesiones")
    rows, found = [], np.zeros((4, 3))  # lesiones, encontradas, falsas
    for c in cases:
        arr = np.load(Path(args.cache) / f"{c['id']}.npy")
        p = predict_square(net, arr[..., :3])
        area = []
        for k, n in enumerate(CLASSES):
            b = (p[k] >= thr[n]).astype(np.uint8)
            area.append(int(b.sum()))
            if not c["healthy"]:
                y = ((arr[..., 3] >> k) & 1).astype(np.uint8)
                ny, ly = cv2.connectedComponents(y)
                nb, lb = cv2.connectedComponents(b)
                found[k] += (ny - 1, len(np.setdiff1d(np.unique(ly[b > 0]), 0)), nb - 1 - len(np.setdiff1d(np.unique(lb[y > 0]), 0)))
        rows.append(dict(id=c["id"], healthy=c["healthy"], area=area))
    for k, n in enumerate(CLASSES):
        pr, re = pr_curve(pos[k], neg[k])
        i = min(int(thr[n] * BINS), BINS - 1)
        print(f"  {NAMES[n]:17s} AUPR {average_precision(pos[k], neg[k]):.3f} | umbral {thr[n]:.2f}: precisión {pr[i]:.2f} "
              f"sensibilidad {re[i]:.2f} (píxeles) | lesiones encontradas {found[k, 1]:.0f}/{found[k, 0]:.0f}, "
              f"falsas por foto {found[k, 2] / 27:.1f}")
    print("Fotos con al menos una marca: " + ", ".join(
        f"{n} {sum(r['area'][k] > 0 for r in rows if not r['healthy'])}/27 enfermas {sum(r['area'][k] > 0 for r in rows if r['healthy'])}/34 sanas"
        for k, n in enumerate(CLASSES)))
    (Path(args.cache) / "eval.json").write_text(json.dumps(rows))


def main():
    p = argparse.ArgumentParser(description="Detector de lesiones de retinopatía")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--train", action="store_true")
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--cache", required=True)
    p.add_argument("--output", default=DEFAULT_MODEL_PATH)
    p.add_argument("--fives", help="carpeta dataset_fives, para sumar sus sanas de entrenamiento")
    p.add_argument("--init", default=INIT_MODEL, help="pesos iniciales (A/V o un modelo de lesiones)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patches", type=int, default=960)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--lr", type=float, default=7e-4)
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
