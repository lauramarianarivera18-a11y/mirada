"""
Commit 10 — Métricas vasculares y score de riesgo.

El doc original pedía AVR (razón arteria/vena). Al principio no se calculaba (DRIVE/commit 9
no distinguen arteria de vena), pero se sumó un clasificador A/V (hoy vascular/av_seg.py, entrenado
sobre RITE, HRF-AV, LES-AV y RAV) + vascular/avr.py para calcular un AVR real. Si el modelo
(models/av_seg_a.pth) no está entrenado, o no se detecta el disco óptico, cae de nuevo
al proxy sin AVR (calibre, variabilidad, densidad, tortuosidad).

Los umbrales del score están calibrados contra la distribución observada en los 15 sanos de HRF
(retinógrafo Canon CR-1; ver notas abajo), NO contra un protocolo clínico estandarizado (Knudtson).
Es un proxy relativo para uso del proyecto, no un diagnóstico.

Uso (imagen ORIGINAL, no fundus_processed/ — ver nota de dominio en vascular/segmentation.py):
  python vascular/risk_score.py --input fundus_images/dataset_drive/DRIVE/training/images/21_training.tif \
      --mask masks/21_training_mask.png --session paciente01
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import cv2
import torch

from vascular.caliber import caliber_stats
from vascular.tortuosity import tortuosity_index
from vascular.avr import compute_avr
from vascular.av_classifier import infer_av_probs
from vascular.unet_model import UNet, get_device
from vascular.overlay import side_by_side_av
from fundus.preprocess import preprocess_image
from fundus.color_balance import gray_world_balance, remove_reflections
from fundus.storage import load_image, dicom_metadata

# Umbrales calibrados contra las 20 imágenes de DRIVE/RITE (~percentil 75 de cada métrica,
# o percentil 25 para AVR/densidad ya que valores más bajos = más riesgo). No son puntos de
# corte clínicos estandarizados — son relativos a este dataset de referencia. La literatura
# general de calibre vascular retinal (ej. estudios poblacionales tipo ARIC) asocia un AVR
# reducido con mayor riesgo cardiovascular/hipertensivo, en la misma dirección que se usa acá.
#
# Recalibrados en la sesión 2026-09-05 tras arreglar el bug de dominio del segmentador de vasos
# (ver vascular/segmentation.py) — la máscara vieja sobre-detectaba ~30% de la imagen como vaso
# en vez de ~9%, así que calibre/variabilidad/densidad/tortuosidad calculados sobre ella no
# eran representativos. Valores viejos (con la máscara rota): 0.68 / 1.10 / 0.25 / 0.76.
# Recalibrados 2026-11-01 para models/unet_drive_gw.pth sobre las 20 imágenes de DRIVE/training
# (antes: 0.45 / 1.09 / 0.11 / 0.74). Si cambia el segmentador, hay que recalibrarlos.
#
# Recalibrados 2026-12-28 al cambiar a models/unet_fives_e010.pth (+ reescalado de FOV chico) y
# models/av_classifier_gw.pth, ahora sobre los 15 SANOS de HRF (*_h, retinógrafo Canon CR-1) en vez
# de DRIVE: las métricas dependen de la cámara (variabilidad mediana 0.44 en DRIVE vs 0.57 en HRF
# sanos; densidad 0.10 vs 0.14) y con umbrales de DRIVE ninguna foto HRF salía BAJO. Mismo método
# (p75 / p25). Resultado en HRF (BAJO/MOD/ALTO): sanos 4/7/4, retinopatía diabética 0/5/10,
# glaucoma 4/10/1 (evaluado sobre el mismo HRF, n=15 por grupo: orientativo). Separan RD:
# variabilidad y tortuosidad (AUC 0.85); el AVR no (AUC 0.34, invertido). Con estos umbrales las
# fotos tipo DRIVE salen casi todas ALTO (0/2/18): los umbrales son por cámara, recalibrar con
# sanos del retinógrafo propio cuando haya. Antes (DRIVE training): 0.44 / 1.09 / 0.115 / 0.588.
# AVR_LOW recalibrado (mismo p25 de los sanos HRF) al cambiar el disco óptico al modelo de
# segmentación fundus/disc_seg.py: centro y radio del disco, y con ellos la zona de medición del
# AVR, ahora salen de una máscara del disco (radio ±10 % del experto en el 90 % de las fotos).
# Disco "revisar" en HRF 40/45 -> 0/45. El AVR sigue sin separar enfermos (AUC RD 0.34, glaucoma
# 0.46): el límite está en el clasificador A/V, no en el disco. HRF (BAJO/MOD/ALTO): sanos 4/7/4,
# RD 0/4/11, glaucoma 4/10/1.
REL_VARIABILITY_HIGH = 0.579  # variabilidad de calibre (std/mean) por encima de esto: vaso irregular
TORTUOSITY_HIGH = 1.087       # tortuosidad por encima de esto: vasos más curvados de lo típico
DENSITY_LOW = 0.138           # densidad vascular por debajo de esto: posible rarefacción vascular
#
# AVR_LOW recalibrado 2026-12-30 (mismo p25 de los 15 sanos HRF) al cambiar el clasificador A/V a
# models/av_seg_a.pth. El anterior llamaba arteria a muchas venas y achicaba el AVR (~0.2-0.3 bajo el
# calculado con las etiquetas del experto); el nuevo no tiene sesgo (HRF apartado: error abs. 0.033).
# AUC del AVR sanos vs RD: 0.34 -> 0.84 (IC95 0.68-0.96); glaucoma 0.46 -> 0.69 (0.49-0.86, no
# concluyente). HRF (BAJO/MOD/ALTO): sanos 3/9/3, RD 0/2/13, glaucoma 3/7/5. Orientativo: n=15 por
# grupo, umbral ajustado en esos mismos sanos y 33 de las 45 fotos se usaron en el entrenamiento A/V.
AVR_LOW = 0.896               # AVR por debajo de esto: arterias angostas (0.623 con av_classifier_gw.pth)

DEFAULT_OUTPUT = "reports/"
AV_MODEL_PATH = "models/av_seg_a.pth"  # 2026-12-30: vascular/av_seg.py, fase A (antes: av_classifier_gw.pth)


def parse_args():
    p = argparse.ArgumentParser(description="Métricas vasculares y score de riesgo (commit 10)")
    p.add_argument("--input", type=str, required=True, help="Imagen ORIGINAL de retina (no fundus_processed/)")
    p.add_argument("--mask", type=str, required=True, help="Máscara de vasos (commit 9)")
    p.add_argument("--session", type=str, required=True, help="Identificador de sesión/paciente")
    p.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="Carpeta de reportes (default: reports/)")
    p.add_argument("--av-model", type=str, default=AV_MODEL_PATH, help="Checkpoint del clasificador A/V (AVR_LOW solo vale para el default)")
    p.add_argument("--show", action="store_true", help="Muestra original + arteria (rojo) / vena (azul)")
    return p.parse_args()


def get_av_probs(frame_bgr, av_model_path: Path):
    """
    Retorna (p_artery, p_vein) del clasificador A/V, o (None, None) si no está entrenado.
    frame_bgr: imagen ORIGINAL (no CLAHE). Se le aplica gray-world + reflejos, el mismo
    preprocesado con el que se entrenaron los dos modelos. Acepta models/av_seg_a.pth y también el
    anterior, models/av_classifier_gw.pth (con --av-model; AVR_LOW está calibrado para el nuevo).
    """
    if not av_model_path.exists():
        return None, None
    model, mean, std, trt = _load_av_model(av_model_path)
    if mean is None:  # vascular/av_seg.py: normaliza por foto y ve el campo entero a 1024 px
        from vascular.av_seg import predict_av
        return predict_av(model, frame_bgr)
    clean = remove_reflections(gray_world_balance(frame_bgr))
    rgb = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
    if trt is not None:  # motor TensorRT (vascular/trt_infer.py): mismas baldosas, en la GPU
        from vascular.trt_infer import tiled_probabilities_trt
        probs = tiled_probabilities_trt(rgb, mean, std, trt, output_channels=2)
        return probs[0], probs[1]  # 0 = arteria, 1 = vena (igual que av_classifier.py)
    return infer_av_probs(model, rgb, mean, std, device=get_device(), tiled=True)


_AV_CACHE = {}


def _load_av_model(av_model_path: Path):
    """Carga el clasificador A/V una sola vez por proceso (antes se releía del disco en cada foto)."""
    key = str(Path(av_model_path).resolve())
    if key not in _AV_CACHE:
        ckpt = torch.load(av_model_path, map_location="cpu", weights_only=False)
        if "fov_px" in ckpt:  # modelo de vascular/av_seg.py
            from vascular.av_seg import load_av_seg
            _AV_CACHE[key] = (load_av_seg(av_model_path), None, None, None)
            return _AV_CACHE[key]
        model = UNet(out_ch=2, base=ckpt["base_channels"], depth=ckpt["depth"])
        model.load_state_dict(ckpt["state_dict"])
        model.to(get_device()).eval()
        trt = None
        if torch.cuda.is_available():
            from vascular.trt_infer import predictor_for
            trt = predictor_for(av_model_path)
        _AV_CACHE[key] = (model, ckpt["mean"], ckpt["std"], trt)
    return _AV_CACHE[key]


def compute_metrics(frame, vessel_mask, av_model_path: Path, av_probs=None) -> dict:
    """frame: imagen ORIGINAL (no CLAHE) de fondo de ojo. El disco se detecta acá mismo con el
    esquema híbrido de fundus/preprocess.py (heurística + modelo SMDG) en vez de recalcularlo."""
    result = preprocess_image(frame)
    fov_mask = result["fov_mask"]
    cs = caliber_stats(vessel_mask, fov_mask=fov_mask)
    ti = tortuosity_index(vessel_mask)
    rel_variability = cs["std_caliber_px"] / cs["mean_caliber_px"] if cs["mean_caliber_px"] else 0.0

    metrics = {
        "mean_caliber_px": round(cs["mean_caliber_px"], 2),
        "caliber_relative_variability": round(rel_variability, 3),
        "vascular_density": round(cs["vascular_density"], 3),
        "tortuosity_index": round(ti["tortuosity_index"], 3),
        "tortuosity_segments_used": ti["segments_used"],
        "disc_needs_review": result["disc_needs_review"],
        "avr": None,
        "avr_unavailable_reason": None,
    }

    disc_pos = result["disc_pos"]
    if av_probs is None:
        av_probs = get_av_probs(frame, av_model_path)
    p_artery, p_vein = av_probs

    if disc_pos is None:
        metrics["avr_unavailable_reason"] = "no se detectó el disco óptico"
    elif p_artery is None:
        metrics["avr_unavailable_reason"] = f"falta entrenar el modelo ({av_model_path})"
    else:
        avr_result = compute_avr(result["clahe"], vessel_mask, p_artery, p_vein, disc_pos, fov_mask=fov_mask,
                                 disc_radius=result["disc_radius"])
        metrics["avr"] = avr_result["avr"]
        metrics["avr_detail"] = avr_result

    return metrics


def compute_risk(metrics: dict) -> tuple:
    """Retorna (nivel, lista de factores presentes)."""
    factors = []
    if metrics["caliber_relative_variability"] > REL_VARIABILITY_HIGH:
        factors.append("calibre irregular")
    if metrics["tortuosity_index"] > TORTUOSITY_HIGH:
        factors.append("tortuosidad elevada")
    if metrics["vascular_density"] < DENSITY_LOW:
        factors.append("posible rarefacción vascular")
    if metrics["avr"] is not None and metrics["avr"] < AVR_LOW:
        factors.append("AVR reducido")

    if len(factors) == 0:
        level = "BAJO"
    elif len(factors) == 1:
        level = "MODERADO"
    else:
        level = "ALTO"
    return level, factors


def main():
    args = parse_args()
    input_path, mask_path = Path(args.input), Path(args.mask)

    if not input_path.exists():
        print(f"[ERROR] No existe: {input_path}")
        sys.exit(1)
    if not mask_path.exists():
        print(f"[ERROR] No existe la máscara: {mask_path}")
        print("[INFO] Generala primero con: python vascular/segmentation.py --input ... --save")
        sys.exit(1)

    image = load_image(input_path)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        print("[ERROR] No se pudo leer la imagen o la máscara")
        sys.exit(1)
    vessel_mask = mask > 127

    av_model_path = Path(args.av_model)
    av_probs = get_av_probs(image, av_model_path)
    metrics = compute_metrics(image, vessel_mask, av_model_path, av_probs=av_probs)
    risk_level, factors = compute_risk(metrics)

    print("─" * 45)
    print(f"REPORTE VASCULAR — {args.session}")
    print("─" * 45)
    if metrics["avr"] is not None:
        print(f"AVR (razón arteria-vena):   {metrics['avr']}")
    else:
        print(f"AVR (razón arteria-vena): no disponible ({metrics['avr_unavailable_reason']})")
    print(f"Índice de tortuosidad:      {metrics['tortuosity_index']}")
    print(f"Calibre promedio de vasos:  {metrics['mean_caliber_px']} px")
    print(f"Variabilidad de calibre:    {metrics['caliber_relative_variability']}")
    print(f"Densidad vascular:          {metrics['vascular_density']}")
    print("─" * 45)
    print(f"Score de riesgo (proxy, no clínico): {risk_level}")
    if factors:
        print(f"Factores detectados: {', '.join(factors)}")
    print("─" * 45)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / f"{args.session}_{date.today().isoformat()}.json"
    report = {
        "session": args.session,
        "date": date.today().isoformat(),
        "input": str(input_path),
        "mask": str(mask_path),
        "dicom": dicom_metadata(input_path) or None,
        "metrics": metrics,
        "risk_level": risk_level,
        "risk_factors": factors,
        "disclaimer": "Score proxy calibrado contra los sanos del dataset HRF, no validado clínicamente. "
                       "El AVR (si está disponible) usa una zona de medición simplificada, no el "
                       "protocolo clínico estandarizado (Knudtson revised formula, 6 vasos principales). "
                       "El clasificador arteria/vena acierta 93-96% en fotos apartadas de RITE, HRF y RAV; "
                       "con otras cámaras puede ser menor, y puede confundir un vaso completo.",
    }
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Reporte guardado en: {report_path}")

    if args.show:
        p_artery, p_vein = av_probs
        if p_artery is None:
            print("[WARN] --show pedido pero no hay clasificador A/V entrenado, no hay nada que colorear")
        else:
            combined = side_by_side_av(image, vessel_mask, p_artery, p_vein, win_size=(480, 360))
            win_name = "Mirada — arteria (rojo) / vena (azul)"
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win_name, 960, 360)
            cv2.imshow(win_name, combined)
            print("[INFO] Presiona cualquier tecla sobre la ventana para continuar...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
