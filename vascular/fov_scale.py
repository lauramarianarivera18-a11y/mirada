# Edgar Danyael Arellano Hernandez
# 220448792
"""Inferencia vascular con escala normalizada por diametro de campo retinal."""
from __future__ import annotations

import time
from typing import Callable

import cv2
import numpy as np

from fundus.color_balance import gray_world_balance, remove_reflections
from fundus.roi_extractor import compute_fov_mask


# Mediana medida sobre los 472 casos de ajuste oficial FIVES (seed 20261111) con thresh=10 + apertura/cierre 15x15.
FIVES_FIT_MEDIAN_FOV_DIAMETER_PX = 2013.0


def estimate_fov_diameter_px(image_bgr: np.ndarray, *, thresh: int = 10) -> float:
    """Estima el diametro horizontal/vertical maximo del campo retinal sin recorte por borde vertical."""
    if image_bgr is None or image_bgr.ndim not in (2, 3) or image_bgr.size == 0:
        raise ValueError("Se esperaba una imagen no vacia 2D o BGR")
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    height, width = gray.shape[:2]
    if height < 1 or width < 1:
        raise ValueError("Dimensiones de imagen invalidas")
    _, binary = cv2.threshold(gray, int(thresh), 255, cv2.THRESH_BINARY)
    ksize = min(15, max(3, (min(height, width) // 8) | 1))
    kernel = np.ones((ksize, ksize), np.uint8)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return float(max(height, width))
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) <= 0.0:
        return float(max(height, width))
    _, _, bbox_w, bbox_h = cv2.boundingRect(largest)
    span = max(int(bbox_w), int(bbox_h))
    return float(span if span > 0 else max(height, width))


def compute_fov_normalized_scale(
    fov_diameter_px: float,
    *,
    target_fov_diameter_px: float = FIVES_FIT_MEDIAN_FOV_DIAMETER_PX,
    multiplier: float = 1.0,
    min_scale: float = 0.25,
    max_scale: float = 4.0,
) -> float:
    """Calcula el factor de reescalado de inferencia manteniendo limites seguros."""
    for label, val in (
        ("fov_diameter_px", fov_diameter_px),
        ("target_fov_diameter_px", target_fov_diameter_px),
        ("multiplier", multiplier),
        ("min_scale", min_scale),
        ("max_scale", max_scale),
    ):
        if isinstance(val, bool) or not np.isfinite(float(val)) or float(val) <= 0.0:
            raise ValueError(f"{label} debe ser finito y positivo")
    if float(min_scale) > float(max_scale):
        raise ValueError("min_scale no puede superar a max_scale")
    raw = (float(target_fov_diameter_px) / float(fov_diameter_px)) * float(multiplier)
    return float(min(float(max_scale), max(float(min_scale), raw)))


def predict_probability_with_fov_scale(
    image_bgr: np.ndarray,
    predict_rgb_fn: Callable[[np.ndarray], np.ndarray],
    *,
    threshold: float = 0.5,
    target_fov_diameter_px: float | None = None,
    scale_multiplier: float = 1.0,
    explicit_scale: float | None = None,
    min_scale: float = 0.25,
    max_scale: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Segmenta a la escala elegida y remuestrea la probabilidad a la cuadricula nativa."""
    if not np.isfinite(threshold) or not 0.0 < float(threshold) < 1.0:
        raise ValueError("threshold debe estar estrictamente entre 0 y 1")
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Se esperaba imagen BGR uint8 de 3 canales")
    height, width = image_bgr.shape[:2]
    clean = remove_reflections(gray_world_balance(image_bgr))
    rgb = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)

    t0 = time.perf_counter()
    fov_diameter = estimate_fov_diameter_px(image_bgr)
    if explicit_scale is not None:
        if isinstance(explicit_scale, bool) or not np.isfinite(float(explicit_scale)) or float(explicit_scale) <= 0.0:
            raise ValueError("explicit_scale debe ser finito y positivo")
        scale = float(min(max_scale, max(min_scale, float(explicit_scale))))
    elif target_fov_diameter_px is not None:
        scale = compute_fov_normalized_scale(
            fov_diameter,
            target_fov_diameter_px=target_fov_diameter_px,
            multiplier=scale_multiplier,
            min_scale=min_scale,
            max_scale=max_scale,
        )
    else:
        scale = 1.0

    scaled_h = height if scale == 1.0 else max(16, int(round(height * scale)))
    scaled_w = width if scale == 1.0 else max(16, int(round(width * scale)))
    if scaled_h == height and scaled_w == width:
        prob_native = np.asarray(predict_rgb_fn(rgb), dtype=np.float32)
        if prob_native.shape != (height, width):
            raise ValueError(f"Forma de probabilidad inesperada: {prob_native.shape} vs {(height, width)}")
    else:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        rgb_scaled = cv2.resize(rgb, (scaled_w, scaled_h), interpolation=interp)
        prob_scaled = np.asarray(predict_rgb_fn(rgb_scaled), dtype=np.float32)
        if prob_scaled.shape != (scaled_h, scaled_w):
            raise ValueError(f"Forma de probabilidad escalada inesperada: {prob_scaled.shape} vs {(scaled_h, scaled_w)}")
        prob_native = cv2.resize(prob_scaled, (width, height), interpolation=cv2.INTER_LINEAR)
        prob_native = np.clip(prob_native, 0.0, 1.0).astype(np.float32, copy=False)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    fov_mask, _, _ = compute_fov_mask(clean)
    fov_mask = cv2.erode(fov_mask, np.ones((15, 15), np.uint8))
    mask = (prob_native > float(threshold)) & (fov_mask > 0)
    details = {
        "fov_diameter_px": float(fov_diameter),
        "target_fov_diameter_px": float(target_fov_diameter_px) if target_fov_diameter_px is not None else None,
        "scale_multiplier": float(scale_multiplier),
        "applied_scale": float(scale),
        "native_shape": [int(height), int(width)],
        "scaled_shape": [int(scaled_h), int(scaled_w)],
        "dt_ms": float(dt_ms),
    }
    return mask, prob_native, details
