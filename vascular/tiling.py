"""Fixed-shape, context-cropped inference without a full-image GPU tensor.

Python 3.10-compatible runtime. Only the uint8 source and float32 output scale
with image area on the CPU. Normalization and accelerator tensors are per tile.
The global bottom/right reflected envelope is a multiple of the network stride
and at least one tile. Tile origins share the pooling lattice. Output cores
partition that envelope; context predictions are discarded rather than blended.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np


DEFAULT_TILE_SIZE = 512
DEFAULT_HALO = 128
DEFAULT_MULTIPLE = 16


@dataclass(frozen=True)
class Tile:
    y: int
    x: int
    output_y0: int
    output_y1: int
    output_x0: int
    output_x1: int


def validate_geometry(tile_size: int, halo: int, multiple: int) -> None:
    for name, value in (("tile_size", tile_size), ("halo", halo), ("multiple", multiple)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(name + " must be an integer")
    if multiple <= 0 or halo < 0 or tile_size <= 2 * halo:
        raise ValueError("Require positive multiple and tile_size > 2*halo >= 0")
    if tile_size % multiple or halo % multiple:
        raise ValueError("Tile and halo must be multiples of the network stride")


def validate_unet_context(tile_size: int, halo: int, depth: int) -> None:
    """Conservative halo for this two-3x3-convolution-per-stage U-Net.

    For depth four its longest receptive field is about 200 input pixels;
    128 pixels on either side also accommodate the pooling phase. This bound
    applies to Mirada.UNet, not to arbitrary models with nonlocal operations.
    """
    multiple = 2 ** depth
    validate_geometry(tile_size, halo, multiple)
    if halo < 8 * multiple:
        raise ValueError("Halo is smaller than this U-Net's conservative context bound")


def padded_extent(length: int, tile_size: int, multiple: int) -> int:
    if length < 1:
        raise ValueError("Image dimensions must be positive")
    return max(tile_size, ((length + multiple - 1) // multiple) * multiple)


def _axis(length: int, tile_size: int, halo: int, multiple: int):
    extent = padded_extent(length, tile_size, multiple)
    last = extent - tile_size
    step = tile_size - 2 * halo
    origins = list(range(0, last + 1, step))
    if origins[-1] != last:
        origins.append(last)
    cuts = [0] + [(a + b + tile_size) // 2 for a, b in zip(origins, origins[1:])] + [extent]
    return [(origin, cuts[i], cuts[i + 1]) for i, origin in enumerate(origins)]


def iter_tiles(height: int, width: int, tile_size: int = DEFAULT_TILE_SIZE,
               halo: int = DEFAULT_HALO, multiple: int = DEFAULT_MULTIPLE) -> Iterator[Tile]:
    validate_geometry(tile_size, halo, multiple)
    for y, y0, y1 in _axis(height, tile_size, halo, multiple):
        for x, x0, x1 in _axis(width, tile_size, halo, multiple):
            yield Tile(y, x, y0, min(y1, height), x0, min(x1, width))


def _reflect_indices(start: int, count: int, length: int) -> np.ndarray:
    if length == 1:
        return np.zeros(count, dtype=np.int64)
    period = 2 * (length - 1)
    indices = np.arange(start, start + count, dtype=np.int64) % period
    return np.where(indices < length, indices, period - indices)


def extract_tile(rgb: np.ndarray, tile: Tile, tile_size: int, tile_width: int | None = None) -> np.ndarray:
    ys = _reflect_indices(tile.y, tile_size, rgb.shape[0])
    xs = _reflect_indices(tile.x, tile_size if tile_width is None else tile_width, rgb.shape[1])
    return rgb[ys[:, None], xs[None, :], :]


def normalization(mean, std) -> tuple[np.ndarray, np.ndarray]:
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    if mean.shape != (3,) or std.shape != (3,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Require three finite RGB means and positive standard deviations")
    return mean, std


def tiled_probabilities(rgb_uint8: np.ndarray, mean, std,
                        predict_tile: Callable[[np.ndarray], np.ndarray], *,
                        tile_size: int = DEFAULT_TILE_SIZE, halo: int = DEFAULT_HALO,
                        multiple: int = DEFAULT_MULTIPLE, output_channels: int = 1,
                        compact_short_axes: bool = False) -> np.ndarray:
    """Call an NCHW float32 probability predictor once per fixed tile.

    Input is RGB after the checkpoint's documented global preprocessing.
    Returns HW for one channel or CHW for multiple channels. A dynamic-shape
    predictor can keep the original stride-padded border on axes shorter than
    one tile. Fixed-shape predictors use the full reflected envelope. Unknown native
    import/runtime errors deliberately propagate; there is no backend fallback.
    """
    rgb = np.asarray(rgb_uint8)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an HxWx3 uint8 RGB image")
    if type(output_channels) is not int or output_channels < 1:
        raise ValueError("output_channels must be a positive integer")
    validate_geometry(tile_size, halo, multiple)
    center, scale = normalization(mean, std)
    height, width = rgb.shape[:2]
    if not height or not width:
        raise ValueError("Empty image")
    tile_height = tile_width = tile_size
    if compact_short_axes:
        tile_height = min(tile_size, padded_extent(height, multiple, multiple))
        tile_width = min(tile_size, padded_extent(width, multiple, multiple))
    result = np.empty((output_channels, height, width), dtype=np.float32)
    for tile in iter_tiles(height, width, tile_size, halo, multiple):
        pixels = extract_tile(rgb, tile, tile_height, tile_width).astype(np.float32)
        pixels /= np.float32(255.0)
        pixels -= center
        pixels /= scale
        batch = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])
        probabilities = np.asarray(predict_tile(batch))
        if probabilities.shape != (1, output_channels, tile_height, tile_width):
            raise ValueError("Predictor probability shape does not match the tile contract")
        if not np.isfinite(probabilities).all() or np.any(probabilities < -1e-5) or np.any(probabilities > 1.0 + 1e-5):
            raise ValueError("Predictor returned nonfinite or out-of-range probabilities")
        probabilities = np.clip(probabilities, 0.0, 1.0)
        if tile.output_y1 <= tile.output_y0 or tile.output_x1 <= tile.output_x0:
            continue
        local_y0, local_x0 = tile.output_y0 - tile.y, tile.output_x0 - tile.x
        local_y1, local_x1 = tile.output_y1 - tile.y, tile.output_x1 - tile.x
        result[:, tile.output_y0:tile.output_y1, tile.output_x0:tile.output_x1] = probabilities[0, :, local_y0:local_y1, local_x0:local_x1]
    return result[0] if output_channels == 1 else result


def infer_tiled_pytorch(model, rgb_uint8, mean, std, *, device=None,
                        tile_size=DEFAULT_TILE_SIZE, halo=DEFAULT_HALO,
                        multiple=DEFAULT_MULTIPLE, output_channels=1, compact_short_axes=False):
    """FP32 PyTorch adapter. Model weights/device are never copied or changed."""
    import torch

    if hasattr(model, "downs") and hasattr(model, "ups"):
        depth = len(model.downs)
        if multiple != 2 ** depth:
            raise ValueError("Pooling lattice does not match this U-Net depth")
        validate_unet_context(tile_size, halo, depth)
    parameters = list(model.parameters())
    if not parameters:
        actual_device = torch.device(device or "cpu")
    else:
        actual_device = parameters[0].device
        if any(p.device != actual_device or p.dtype != torch.float32 for p in parameters):
            raise ValueError("Expected model parameters on one device in FP32")
        if device is not None:
            requested = torch.device(device)
            if requested.type == "cuda" and requested.index is None:
                requested = torch.device("cuda", torch.cuda.current_device())
            if requested != actual_device:
                raise ValueError("Requested device differs from the resident model")
    training_states = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        with torch.inference_mode():
            def predict(batch):
                tensor = torch.from_numpy(batch).to(actual_device)
                logits = model(tensor)
                probabilities = torch.sigmoid(logits) if output_channels == 1 else torch.softmax(logits, dim=1)
                return probabilities.cpu().numpy()
            return tiled_probabilities(rgb_uint8, mean, std, predict, tile_size=tile_size,
                                       halo=halo, multiple=multiple, output_channels=output_channels,
                                       compact_short_axes=compact_short_axes)
    finally:
        for module, training in training_states:
            module.training = training
