"""
Commit 9 — Segmentación de vasos sobre una imagen de fondo de ojo.

Uso (imagen original, SIN pasar por fundus_processed/ — ver nota de dominio abajo):
  python vascular/segmentation.py --input fundus_images/dataset_drive/DRIVE/training/images/21_training.tif --show

Nota: el checkpoint por defecto (models/unet_fives_e010.pth, U-Net entrenada en FIVES en el proyecto de
la PC, "Modular Frank Respaldo") corre en PyTorch, en GPU si está disponible (si no, en CPU).
La inferencia usa baldosas fijas de 512 px con 128 px de contexto (vascular/tiling.py, tomado del
proyecto de la PC), igual que su runtime ONNX/TensorRT; --full-image conserva la inferencia anterior.

Nota de dominio (encontrado en la sesión del esquema híbrido de disco, 2026-09-05): el modelo
se entrena sobre DRIVE con balance de blancos + reflejos, sin el CLAHE que aplica fundus/preprocess.py. Si se le
da una imagen ya pasada por CLAHE (ej. fundus_processed/*.png), sobre-detecta vasos por todos
lados (~30% de la imagen en vez de ~9%) porque el contraste de textura exagerado por CLAHE se
parece a un borde de vaso. `segment()` por eso aplica acá mismo el balance de blancos +
eliminación de reflejos (mismo primer tramo que preprocess.py, sin el CLAHE) antes de inferir.
Desde 2026-11-01 el entrenamiento aplica ese mismo paso: el checkpoint anterior (unet_drive.pth),
entrenado en crudo, perdía Dice en este pipeline (0.779 vs 0.828). No pasarle imágenes crudas.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from vascular.unet_model import UNet, get_device, infer_full_image
from vascular.tiling import infer_tiled_pytorch, DEFAULT_TILE_SIZE, DEFAULT_HALO
from vascular.fov_scale import estimate_fov_diameter_px, FIVES_FIT_MEDIAN_FOV_DIAMETER_PX
from vascular.overlay import side_by_side
from fundus.roi_extractor import compute_fov_mask
from fundus.color_balance import gray_world_balance, remove_reflections
from fundus.storage import load_image

DEFAULT_MODEL = "models/unet_fives_e010.pth"  # 2026-12-28; antes models/unet_drive_gw.pth
DEFAULT_OUTPUT = "masks/"
WIN_SIZE = (480, 360)

# Reescalado de fotos con campo retinal (FOV) chico al tamaño con que se entrenó FIVES (~2013 px).
# Medido en la Jetson 2026-12-28 con unet_fives_e010: DRIVE test (FOV 539 px) Dice 0.645 -> 0.799
# (20/20 mejoran); RAV (1024 px) 0.682 -> 0.713 (44/57). Nunca se achica: en HRF (3263 px) el
# experimento H11 del proyecto de la PC dio resultado negativo, así que las fotos grandes van nativas.
UPSCALE_BELOW_FRACTION = 0.9   # reescalar solo si FOV < 90 % de 2013 px (FIVES nativo mide 2005-2048)
MAX_UPSCALE = 4.0


def parse_args():
    p = argparse.ArgumentParser(description="Segmentación de vasos retinales con U-Net")
    p.add_argument("--input", type=str, required=True, help="Imagen ORIGINAL de retina (no fundus_processed/)")
    p.add_argument("--model", type=str, default=DEFAULT_MODEL, help=f"Checkpoint .pth (default: {DEFAULT_MODEL})")
    p.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="Carpeta de salida para la máscara")
    p.add_argument("--threshold", type=float, default=0.5, help="Umbral de probabilidad para binarizar (default: 0.5)")
    p.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE, help="Lado fijo de baldosa (default: 512)")
    p.add_argument("--halo", type=int, default=DEFAULT_HALO, help="Contexto descartado en bordes internos (default: 128)")
    p.add_argument("--full-image", action="store_true", help="Inferencia de imagen completa (anterior); consume más memoria")
    p.add_argument("--no-trt", action="store_true", help="No usar el motor TensorRT aunque exista")
    p.add_argument("--show", action="store_true", help="Muestra original + vasos superpuestos")
    p.add_argument("--save", action="store_true", help="Guarda la máscara en --output (default: no guarda)")
    p.add_argument("--win-size", type=int, nargs=2, default=list(WIN_SIZE), metavar=("W", "H"))
    return p.parse_args()


# Motor TensorRT por checkpoint (commit 12, vascular/trt_infer.py). Solo el modelo FIVES tiene
# motor; el resto (ej. unet_drive_gw en disc_vessel_convergence) sigue en PyTorch.
TRT_ENGINES = {"unet_fives_e010.pth": Path("models/engines/unet_fives_e010_fp32.engine")}


def load_model(model_path: Path, use_trt=True):
    model_path = Path(model_path)
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    model = UNet(base=ckpt["base_channels"], depth=ckpt["depth"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(get_device()).eval()
    model.trt_predictor = None
    engine = TRT_ENGINES.get(model_path.name)
    if use_trt and engine is not None and engine.exists() and torch.cuda.is_available():
        try:
            from vascular.trt_infer import TrtTilePredictor
            model.trt_predictor = TrtTilePredictor(engine)
        except Exception as e:  # sin tensorrt o motor de otra versión: sigue en PyTorch
            print(f"[WARN] No se pudo usar TensorRT ({e}); se usa PyTorch")
    return model, np.array(ckpt["mean"]), np.array(ckpt["std"])


def segment(model, mean, std, image_bgr: np.ndarray, threshold: float, *,
            tile_size=DEFAULT_TILE_SIZE, halo=DEFAULT_HALO, full_image=False, upscale_small_fov=True):
    """image_bgr: imagen ORIGINAL (no pasada por CLAHE) — ver nota de dominio arriba.
    full_image=True es la inferencia anterior (imagen completa, sin reescalado); la usa
    disc_vessel_convergence con unet_drive_gw."""
    clean = remove_reflections(gray_world_balance(image_bgr))
    rgb = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("El umbral debe estar estrictamente entre cero y uno")
    t0 = time.time()
    if full_image:
        prob = infer_full_image(model, rgb, mean, std, device=next(model.parameters()).device)
    else:
        # Sin TF32 en las convoluciones: con TF32 (default de PyTorch en GPU Ampere) la máscara difiere
        # 5-56 px de la referencia de la PC; sin TF32 es idéntica (0 px en los 5 casos, 2026-12-28).
        prev_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        try:
            h, w = rgb.shape[:2]
            scale = 1.0
            if upscale_small_fov:
                fov_d = estimate_fov_diameter_px(image_bgr)
                if fov_d < UPSCALE_BELOW_FRACTION * FIVES_FIT_MEDIAN_FOV_DIAMETER_PX:
                    scale = min(MAX_UPSCALE, FIVES_FIT_MEDIAN_FOV_DIAMETER_PX / fov_d)
            net_rgb = rgb if scale == 1.0 else cv2.resize(
                rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_LINEAR)
            trt = getattr(model, "trt_predictor", None)
            if trt is not None and (tile_size, halo) == (DEFAULT_TILE_SIZE, DEFAULT_HALO):
                from vascular.trt_infer import tiled_probabilities_trt
                prob = tiled_probabilities_trt(net_rgb, mean, std, trt, tile_size=tile_size, halo=halo,
                                               multiple=2 ** len(model.downs))
            else:
                prob = infer_tiled_pytorch(model, net_rgb, mean, std, device=next(model.parameters()).device,
                                           tile_size=tile_size, halo=halo, multiple=2 ** len(model.downs))
            if scale != 1.0:
                prob = np.clip(cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
        finally:
            torch.backends.cudnn.allow_tf32 = prev_tf32
    dt_ms = (time.time() - t0) * 1000
    fov_mask, _, _ = compute_fov_mask(clean)
    fov_mask = cv2.erode(fov_mask, np.ones((15, 15), np.uint8))  # descarta el borde del recorte circular (falsos positivos por contraste alto)
    mask = (prob > threshold) & (fov_mask > 0)
    return mask, dt_ms


def main():
    args = parse_args()
    input_path = Path(args.input)
    model_path = Path(args.model)

    if not input_path.exists():
        print(f"[ERROR] No existe: {input_path}")
        sys.exit(1)
    if not model_path.exists():
        print(f"[ERROR] No existe el modelo: {model_path}")
        print("[INFO] Entrenalo primero con: python vascular/unet_model.py --train")
        sys.exit(1)

    image = load_image(input_path)
    if image is None:
        print(f"[ERROR] No se pudo leer la imagen: {input_path}")
        sys.exit(1)

    print(f"→ Cargando modelo ({get_device().upper()})... ", end="")
    model, mean, std = load_model(model_path, use_trt=not args.no_trt)
    print("OK (TensorRT)" if model.trt_predictor is not None else "OK (PyTorch)")

    mask, dt_ms = segment(model, mean, std, image, args.threshold, tile_size=args.tile_size,
                          halo=args.halo, full_image=args.full_image)
    vessel_px = int(mask.sum())
    print(f"→ Inferencia: {dt_ms:.0f}ms | Vasos detectados: {vessel_px:,} píxeles")

    if args.save:
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{input_path.stem}_mask.png"
        cv2.imwrite(str(out_path), (mask.astype(np.uint8) * 255))
        print(f"→ Máscara guardada en: {out_path}")
    else:
        print("→ No guardada (falta --save)")

    if args.show:
        combined = side_by_side(image, mask, win_size=tuple(args.win_size))
        win_name = "Mirada — vasos retinales (izq: original | der: segmentado)"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, args.win_size[0] * 2, args.win_size[1])
        cv2.imshow(win_name, combined)
        print("[INFO] Presiona cualquier tecla sobre la ventana para continuar...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
