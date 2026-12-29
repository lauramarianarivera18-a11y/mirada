"""
Disco óptico por segmentación (2026-12-28).

Reemplaza al esquema híbrido (heurística de brillo + regresor SMDG + convergencia de vasos), que
nunca tuvo precisión: el regresor solo adivinaba coordenadas y quedaba corrido ~1 radio, la
heurística se engancha en exudados/reflejos, y el radio salía de un umbral de brillo (hasta 2x
el real). Acá una U-Net chica dibuja el contorno del disco; de la máscara salen el centro
(centroide) y el radio (sqrt(área/pi)) directamente.

Datos (del proyecto de la PC, fundus_images/dataset_smdg): máscaras de disco expertas de SMDG
(G1020, ORIGA, REFUGE, DRISHTI-GS, CRFO; ~2600 fotos). PAPILA se excluye del entrenamiento para
usarlo como prueba independiente, junto con IDRiD (centro anotado), DRIVE y HRF.

La foto se recorta al campo retinal y se lleva a un cuadrado (igual que las fotos de SMDG), así el
modelo ve lo mismo sea DRIVE (565 px) o un retinógrafo (HRF 3504 px).

  python -m fundus.disc_seg --train --smdg <carpeta dataset_smdg>
"""

import argparse
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from vascular.unet_model import UNet, get_device

DEFAULT_MODEL_PATH = "models/disc_seg.pth"
INPUT_SIZE = 256
TRAIN_SOURCES = ("G1020", "ORIGA", "REFUGE1-train", "REFUGE1-val", "DRISHTI-GS1-train", "DRISHTI-GS1-test", "CRFO-v4")
MIN_CONFIDENCE = 0.5  # probabilidad máxima del disco por debajo de esto -> needs_review

_cache = {}


def fov_square(image_bgr: np.ndarray, thresh: int = 15):
    """Recorta el campo retinal a un cuadrado centrado (relleno negro donde la foto está cortada,
    ej. arriba/abajo en HRF). Retorna (cuadrado, x0, y0, lado) en coordenadas de la foto."""
    h, w = image_bgr.shape[:2]
    gray = image_bgr.max(axis=2) if image_bgr.ndim == 3 else image_bgr
    small = cv2.resize(gray, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA)
    mask = cv2.morphologyEx((small > thresh).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n > 1:
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, bw, bh = stats[i, :4] * 8
        bw, bh = min(bw + 8, w - x), min(bh + 8, h - y)
    else:
        x, y, bw, bh = 0, 0, w, h
    side = int(max(bw, bh))
    cx, cy = x + bw / 2, y + bh / 2
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    sq = np.zeros((side, side, 3), np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x0 + side), min(h, y0 + side)
    sq[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = image_bgr[sy0:sy1, sx0:sx1]
    return sq, x0, y0, side


def normalize_input(rgb256: np.ndarray) -> np.ndarray:
    """Normalización por foto (media/desvío de los píxeles del campo): robusta a cámara y color."""
    x = rgb256.astype(np.float32) / 255.0
    fov = rgb256.max(axis=2) > 15
    if fov.sum() < 100:
        fov = np.ones(fov.shape, bool)
    mean = x[fov].mean(axis=0)
    std = x[fov].std(axis=0) + 1e-3
    x = (x - mean) / std
    x[~fov] = 0
    return x.transpose(2, 0, 1)


def load_disc_seg(path=DEFAULT_MODEL_PATH):
    if path not in _cache:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net = UNet(out_ch=1, base=ck["base_channels"], depth=ck["depth"])
        net.load_state_dict(ck["state_dict"])
        _cache[path] = net.to(get_device()).eval()
    return _cache[path]


@torch.no_grad()
def predict_disc(image_bgr: np.ndarray, model=None, flip_tta: bool = True) -> dict:
    """Retorna {"pos": (x, y), "radius": r, "confidence": p, "needs_review": bool} en píxeles de
    la foto original (pos None si no encuentra disco)."""
    if model is None:
        model = load_disc_seg()
    sq, x0, y0, side = fov_square(image_bgr)
    rgb = cv2.cvtColor(cv2.resize(sq, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(normalize_input(rgb))[None].to(next(model.parameters()).device)
    prob = torch.sigmoid(model(x))
    if flip_tta:  # promedio con la foto espejada: mismo disco, menos ruido
        prob = (prob + torch.sigmoid(model(x.flip(-1))).flip(-1)) / 2
    prob = prob[0, 0].cpu().numpy()

    conf = float(prob.max())
    binary = (prob >= 0.5).astype(np.uint8)
    n, lab = cv2.connectedComponents(binary)
    if n <= 1:
        if conf < 0.1:
            return {"pos": None, "radius": None, "confidence": conf, "needs_review": True}
        # sin región sobre 0.5: centro en el máximo, radio desconocido
        yy, xx = np.unravel_index(int(np.argmax(prob)), prob.shape)
        comp = (prob >= conf * 0.5)
        n2, lab2 = cv2.connectedComponents(comp.astype(np.uint8))
        comp = lab2 == lab2[yy, xx]
    else:
        scores = [prob[lab == i].sum() for i in range(1, n)]
        comp = lab == (1 + int(np.argmax(scores)))
    ys, xs = np.nonzero(comp)
    w = prob[ys, xs]
    cx, cy = (xs * w).sum() / w.sum(), (ys * w).sum() / w.sum()
    k = side / INPUT_SIZE
    radius = float(np.sqrt(comp.sum() / np.pi) * k)
    pos = (int(round(x0 + (cx + 0.5) * k - 0.5)), int(round(y0 + (cy + 0.5) * k - 0.5)))
    h, wd = image_bgr.shape[:2]
    pos = (min(max(pos[0], 0), wd - 1), min(max(pos[1], 0), h - 1))
    return {"pos": pos, "radius": radius, "confidence": conf, "needs_review": conf < MIN_CONFIDENCE}


# ----------------------------------------------------------------------------------- entrenamiento

def list_smdg(smdg_dir: Path):
    imgs = smdg_dir / "full-fundus" / "full-fundus"
    masks = smdg_dir / "optic-disc" / "optic-disc"
    out = []
    for m in sorted(masks.glob("*.png")):
        src = m.stem.rsplit("-", 1)[0]
        if src in TRAIN_SOURCES and (imgs / m.name).exists():
            out.append((imgs / m.name, m))
    return out


def _load_pair(img_p, mask_p):
    img = cv2.imread(str(img_p))
    mask = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
    sq, x0, y0, side = fov_square(img)
    msq = np.zeros((side, side), np.uint8)
    h, w = mask.shape
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x0 + side), min(h, y0 + side)
    msq[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = mask[sy0:sy1, sx0:sx1]
    rgb = cv2.cvtColor(cv2.resize(sq, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    m = (cv2.resize(msq, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA) > 127).astype(np.uint8)
    return rgb, m


class DiscDataset(torch.utils.data.Dataset):
    def __init__(self, rgbs, masks, augment):
        self.rgbs, self.masks, self.augment = rgbs, masks, augment

    def __len__(self):
        return len(self.rgbs)

    def __getitem__(self, i):
        rgb, m = self.rgbs[i], self.masks[i]
        if self.augment:
            rgb, m = augment(rgb, m)
        return torch.from_numpy(normalize_input(rgb)), torch.from_numpy(m[None].astype(np.float32))


def augment(rgb, m):
    if random.random() < 0.5:
        rgb, m = rgb[:, ::-1], m[:, ::-1]
    s = INPUT_SIZE
    ang = random.uniform(-20, 20)
    sc = random.uniform(0.85, 1.15)
    tx, ty = random.uniform(-0.06, 0.06) * s, random.uniform(-0.06, 0.06) * s
    M = cv2.getRotationMatrix2D((s / 2, s / 2), ang, sc)
    M[:, 2] += (tx, ty)
    rgb = cv2.warpAffine(np.ascontiguousarray(rgb), M, (s, s), flags=cv2.INTER_LINEAR, borderValue=0)
    m = cv2.warpAffine(np.ascontiguousarray(m), M, (s, s), flags=cv2.INTER_NEAREST, borderValue=0)
    x = rgb.astype(np.float32)
    x *= np.random.uniform(0.8, 1.2, 3)                      # balance de color de otra cámara
    x = 255.0 * (np.clip(x, 0, 255) / 255.0) ** random.uniform(0.7, 1.4)  # gamma / exposición
    if random.random() < 0.3:
        x = cv2.GaussianBlur(x, (0, 0), random.uniform(0.5, 1.5))
    if random.random() < 0.3:                                # reflejo / exudado brillante falso
        cx, cy, r = random.randint(40, s - 40), random.randint(40, s - 40), random.randint(4, 14)
        blob = np.zeros((s, s), np.float32)
        cv2.circle(blob, (cx, cy), r, 1.0, -1)
        x += cv2.GaussianBlur(blob, (0, 0), r / 2)[..., None] * random.uniform(40, 110)
    return np.clip(x, 0, 255).astype(np.uint8), m


def train(args):
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    pairs = list_smdg(Path(args.smdg))
    random.shuffle(pairs)
    print(f"[INFO] {len(pairs)} pares SMDG (sin PAPILA); cargando a {INPUT_SIZE}px...", flush=True)
    rgbs, masks = zip(*[_load_pair(*p) for p in pairs])
    n_val = args.val_images
    tr = DiscDataset(rgbs[n_val:], masks[n_val:], True)
    va = DiscDataset(rgbs[:n_val], masks[:n_val], False)
    dl = torch.utils.data.DataLoader(tr, batch_size=args.batch_size, shuffle=True, num_workers=3, drop_last=True)
    dv = torch.utils.data.DataLoader(va, batch_size=args.batch_size, num_workers=2)
    dev = get_device()
    net = UNet(out_ch=1, base=args.base, depth=args.depth).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(dl))
    best = 1e9
    for ep in range(1, args.epochs + 1):
        net.train(); t = time.time(); tot = 0.0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            logit = net(x)
            p = torch.sigmoid(logit)
            dice = 1 - (2 * (p * y).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
            loss = F.binary_cross_entropy_with_logits(logit, y) + dice.mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        # validación: error de centro (px a 256) y Dice
        net.eval(); errs, dices = [], []
        with torch.no_grad():
            for x, y in dv:
                p = torch.sigmoid(net(x.to(dev))).cpu().numpy()[:, 0]
                for pi, yi in zip(p, y.numpy()[:, 0]):
                    b = pi >= 0.5
                    dices.append(2 * (b & (yi > 0)).sum() / max(b.sum() + (yi > 0).sum(), 1))
                    gy, gx = np.nonzero(yi)
                    py, px = np.nonzero(b) if b.any() else np.unravel_index([int(np.argmax(pi))], pi.shape)
                    errs.append(np.hypot(px.mean() - gx.mean(), py.mean() - gy.mean()))
        med, p95 = float(np.median(errs)), float(np.percentile(errs, 95))
        print(f"ep {ep:2d} loss {tot / len(dl):.3f} | val Dice {np.mean(dices):.3f} centro mediana {med:.2f}px p95 {p95:.1f}px "
              f"| {time.time() - t:.0f}s", flush=True)
        score = p95 + med
        if score < best:
            best = score
            torch.save({"state_dict": net.state_dict(), "base_channels": args.base, "depth": args.depth,
                        "input_size": INPUT_SIZE, "epoch": ep, "val_dice": float(np.mean(dices)),
                        "val_center_median_px": med, "val_center_p95_px": p95,
                        "train_sources": TRAIN_SOURCES, "n_train": len(tr)}, args.output)
            print(f"   [OK] guardado {args.output}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Disco óptico por segmentación")
    p.add_argument("--train", action="store_true")
    p.add_argument("--smdg", default=str(Path.home() / "Downloads/Modular Frank Respaldo/Mirada/fundus_images/dataset_smdg"))
    p.add_argument("--output", default=DEFAULT_MODEL_PATH)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--base", type=int, default=16)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--val-images", type=int, default=150)
    p.add_argument("--image", help="Predice el disco en una foto")
    args = p.parse_args()
    if args.train:
        train(args)
    elif args.image:
        img = cv2.imread(args.image)
        print(predict_disc(img))
    else:
        p.print_help()


if __name__ == "__main__":
    main()
