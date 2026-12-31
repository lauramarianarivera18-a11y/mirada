"""
Retinopatía diabética (RD) — clasificador Delfin-RD, integrado 2026-12-30.

Cinco EfficientNet-B0 entrenadas en la PC con APTOS 2019 sin duplicados (`models/rd_agrupado` del
proyecto de la PC); acá van juntas en models/rd_agrupado.pth (media precisión). La red está escrita
en este archivo para no depender de torchvision; el preprocesado es el del original: recorte del
borde negro, CLAHE en luminosidad, 384x384, máscara circular y normalización ImageNet.

Se promedian las probabilidades de las cinco y se calcula el grado esperado (0 = sin RD ... 4 =
proliferativa). Medido en la Jetson sobre fotos ajenas al entrenamiento (detecta RD / falsas alarmas):
  grado >= 0.5 "posible":  IDRiD 93/34 %, FIVES 80/22 %, HRF 80/13 %
  grado >= 1.5 "probable": IDRiD 71/2 %,  FIVES 54/12 %, HRF 47/0 %
AUC RD vs sanos: IDRiD 0.93 (n=516), FIVES 0.84 (n=100), HRF 0.92 (n=30).
Límites: el grado exacto acierta ~51 %, y otras enfermedades de la retina también lo activan (en la
clase A de FIVES marca el 88 % con el corte bajo). No es un diagnóstico.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from vascular.unet_model import get_device

DEFAULT_MODEL_PATH = "models/rd_agrupado.pth"
SIDE = 384
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
POSSIBLE_GRADE, PROBABLE_GRADE = 0.5, 1.5

_cache = {}


def _conv(i, o, k, stride=1, groups=1, act=True):
    layers = [nn.Conv2d(i, o, k, stride, (k - 1) // 2, groups=groups, bias=False), nn.BatchNorm2d(o)]
    return nn.Sequential(*layers, *([nn.SiLU()] if act else []))


class _SqueezeExcitation(nn.Module):
    def __init__(self, channels, squeeze):
        super().__init__()
        self.fc1, self.fc2 = nn.Conv2d(channels, squeeze, 1), nn.Conv2d(squeeze, channels, 1)

    def forward(self, x):
        s = nn.functional.silu(self.fc1(x.mean((2, 3), keepdim=True)))
        return x * torch.sigmoid(self.fc2(s))


class _MBConv(nn.Module):
    def __init__(self, expand, k, stride, i, o):
        super().__init__()
        e = i * expand
        self.residual = stride == 1 and i == o
        self.block = nn.Sequential(*([_conv(i, e, 1)] if expand != 1 else []), _conv(e, e, k, stride, e),
                                   _SqueezeExcitation(e, max(1, i // 4)), _conv(e, o, 1, act=False))

    def forward(self, x):
        y = self.block(x)
        return x + y if self.residual else y


class EfficientNetB0(nn.Module):
    """Mismos nombres de parámetros que torchvision.models.efficientnet_b0."""
    # expansión, kernel, stride, canales de entrada, de salida, repeticiones
    STAGES = ((1, 3, 1, 32, 16, 1), (6, 3, 2, 16, 24, 2), (6, 5, 2, 24, 40, 2), (6, 3, 2, 40, 80, 3),
              (6, 5, 1, 80, 112, 3), (6, 5, 2, 112, 192, 4), (6, 3, 1, 192, 320, 1))

    def __init__(self, num_classes=5):
        super().__init__()
        layers = [_conv(3, 32, 3, 2)]
        for t, k, s, i, o, n in self.STAGES:
            layers.append(nn.Sequential(*[_MBConv(t, k, s if j == 0 else 1, i if j == 0 else o, o) for j in range(n)]))
        layers.append(_conv(320, 1280, 1))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x).mean((2, 3)))


def prepare(image_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    nonblack = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) > 7
    rows, cols = np.flatnonzero(nonblack.any(axis=1)), np.flatnonzero(nonblack.any(axis=0))
    if rows.size and cols.size:
        rgb = rgb[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    x = cv2.resize(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    mask = np.zeros((SIDE, SIDE), np.uint8)
    cv2.circle(mask, (SIDE // 2, SIDE // 2), SIDE // 2, 1, -1)
    x = ((x * mask[..., None]).astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def load_models(path=DEFAULT_MODEL_PATH):
    key = str(path)
    if key not in _cache:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        nets = []
        for state in ckpt["state_dicts"]:
            net = EfficientNetB0()
            net.load_state_dict(state)
            nets.append(net.to(get_device()).eval())
        _cache[key] = nets
    return _cache[key]


@torch.no_grad()
def predict_retinopathy(image_bgr: np.ndarray, path=DEFAULT_MODEL_PATH):
    """image_bgr: foto ORIGINAL. Retorna el resultado, o None si falta el modelo."""
    if not Path(path).exists():
        return None
    nets = load_models(path)
    x = torch.from_numpy(prepare(image_bgr))[None].to(next(nets[0].parameters()).device)
    probs = np.mean([torch.softmax(net(x), 1)[0].cpu().numpy() for net in nets], axis=0)
    grade = float(probs @ np.arange(5))
    result = ("probable" if grade >= PROBABLE_GRADE else "posible" if grade >= POSSIBLE_GRADE
              else "sin signos detectados")
    return {"result": result, "expected_grade": round(grade, 2),
            "grade_probabilities": [round(float(p), 3) for p in probs]}
