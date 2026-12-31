"""
Commit 10 — Métricas vasculares y score de riesgo.

El doc original pedía AVR (razón arteria/vena). Al principio no se calculaba (DRIVE/commit 9
no distinguen arteria de vena), pero se sumó un clasificador A/V (hoy vascular/av_seg.py, entrenado
sobre RITE, HRF-AV, LES-AV y RAV) + vascular/avr.py para calcular un AVR real. Si el modelo
(models/av_seg_a.pth) no está entrenado, o no se detecta el disco óptico, el
score usa solo la densidad vascular.

El score compara densidad vascular y AVR con los sanos de una cámara de referencia (--camera, ver
CAMERA_REFERENCES), NO con un protocolo clínico estandarizado (Knudtson).
Es un proxy relativo para uso del proyecto, no un diagnóstico.

El reporte incluye aparte la detección de retinopatía diabética (fundus/retinopathy.py). No se mezcla
con el score vascular: miden cosas distintas. El detector de lesiones (fundus/lesion_seg.py) la
respalda y guarda una imagen con lo que marcó, pero no cambia su resultado.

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
from fundus.retinopathy import predict_retinopathy, DEFAULT_MODEL_PATH as RD_MODEL_PATH
from fundus.lesion_seg import detect_lesions, DEFAULT_MODEL_PATH as LESION_MODEL_PATH

# Score (2026-12-30): densidad vascular + AVR. Cada una se mide como cuánto cae por debajo de la
# mediana de los SANOS de la misma cámara, en desvíos robustos (1.4826 * MAD); el score es el
# promedio de las dos (0 = sano típico, más alto = más alejado).
#   MODERADO: por encima del percentil 75 de los sanos.   ALTO: por encima del percentil 90.
#
# Antes se contaban umbrales superados de cuatro métricas (calibrados en 15 sanos de HRF): en FIVES
# ningún sano salía BAJO y se marcaban ALTO más sanos (82 %) que enfermos. Variabilidad de calibre y
# tortuosidad separan retinopatía en HRF (AUC ~0.85) pero se invierten en FIVES (0.45 / 0.36): quedan
# en el reporte como dato, sin contar para el nivel.
#
# Marcados ALTO ajustando con la mitad de los sanos y probando en el resto (sanos / RD / glaucoma):
# FIVES 12 / 49 / 50 %, HRF 19 / 62 / 56 %. Se escapa cerca de la mitad de los enfermos: no sirve
# para descartar enfermedad. Las métricas dependen de la cámara: para otra hay que agregar su
# referencia con fotos de sanos propias (idealmente ~50). Si cambian el segmentador, el disco o el
# clasificador A/V, hay que recalcularlas.
# métrica: (mediana, desvío robusto) de los sanos; cuts: percentiles 75 y 90 del score en esos sanos.
CAMERA_REFERENCES = {
    "hrf": {"vascular_density": (0.144, 0.0133), "avr": (0.980, 0.0904), "cuts": (0.490, 0.775), "n": 15},
    "fives": {"vascular_density": (0.114, 0.0193), "avr": (0.928, 0.0882), "cuts": (0.722, 1.354), "n": 50},
}
DEFAULT_CAMERA = "hrf"
SCORE_METRICS = {"vascular_density": "densidad vascular baja", "avr": "AVR reducido"}
Z_LIMITS = (-3.0, 6.0)  # que una sola métrica extrema no domine
FACTOR_Z = 1.0          # se informa como factor si cae al menos un desvío
MIN_READABLE_DENSITY = 0.02  # con menos vasos que esto lo más probable es una foto ilegible: se avisa

DEFAULT_OUTPUT = "reports/"
AV_MODEL_PATH = "models/av_seg_a.pth"  # 2026-12-30: vascular/av_seg.py, fase A (antes: av_classifier_gw.pth)


def parse_args():
    p = argparse.ArgumentParser(description="Métricas vasculares y score de riesgo (commit 10)")
    p.add_argument("--input", type=str, required=True, help="Imagen ORIGINAL de retina (no fundus_processed/)")
    p.add_argument("--mask", type=str, required=True, help="Máscara de vasos (commit 9)")
    p.add_argument("--session", type=str, required=True, help="Identificador de sesión/paciente")
    p.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="Carpeta de reportes (default: reports/)")
    p.add_argument("--av-model", type=str, default=AV_MODEL_PATH, help="Checkpoint del clasificador A/V (las referencias solo valen para el default)")
    p.add_argument("--camera", choices=sorted(CAMERA_REFERENCES), default=DEFAULT_CAMERA,
                   help=f"Referencia de sanos con la que se compara (default: {DEFAULT_CAMERA})")
    p.add_argument("--show", action="store_true", help="Muestra original + arteria (rojo) / vena (azul)")
    return p.parse_args()


def get_av_probs(frame_bgr, av_model_path: Path):
    """
    Retorna (p_artery, p_vein) del clasificador A/V, o (None, None) si no está entrenado.
    frame_bgr: imagen ORIGINAL (no CLAHE). Se le aplica gray-world + reflejos, el mismo
    preprocesado con el que se entrenaron los dos modelos. Acepta models/av_seg_a.pth y también el
    anterior, models/av_classifier_gw.pth (con --av-model; CAMERA_REFERENCES está calculado con el nuevo).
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
        if avr_result["avr"] is None:
            metrics["avr_unavailable_reason"] = "no se ven venas en la zona de medición"

    return metrics


def compute_risk(metrics: dict, camera: str = DEFAULT_CAMERA) -> dict:
    """Retorna {"level", "score", "factors", "deviations", "camera"}. Sin AVR el score usa solo la
    densidad (y "avr" no aparece en deviations)."""
    ref = CAMERA_REFERENCES[camera]
    deviations = {}
    for name in SCORE_METRICS:
        if metrics[name] is not None:
            median, spread = ref[name]
            z = (median - metrics[name]) / spread
            deviations[name] = min(max(z, Z_LIMITS[0]), Z_LIMITS[1])
    score = sum(deviations.values()) / len(deviations)
    moderate, high = ref["cuts"]
    level = "ALTO" if score > high else "MODERADO" if score > moderate else "BAJO"
    factors = [SCORE_METRICS[k] for k, z in deviations.items() if z >= FACTOR_Z]
    return {"level": level, "score": round(score, 2), "factors": factors,
            "deviations": {k: round(z, 2) for k, z in deviations.items()}, "camera": camera}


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
    risk = compute_risk(metrics, args.camera)
    retinopathy = predict_retinopathy(image)
    lesions, lesion_image = detect_lesions(image)
    red = lesions is not None and lesions["red_lesions"]
    image_warning = None
    if metrics["vascular_density"] < MIN_READABLE_DENSITY:
        image_warning = "Casi no se ven vasos: revisar la calidad de la foto antes de usar el resultado"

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
    print(f"Score de riesgo (proxy, no clínico): {risk['level']} ({risk['score']}, referencia {args.camera})")
    if risk["factors"]:
        print(f"Factores detectados: {', '.join(risk['factors'])}")
    if metrics["avr"] is None:
        print("[WARN] Sin AVR: el score usa solo la densidad vascular")
    if image_warning:
        print(f"[WARN] {image_warning}")
    if retinopathy is None:
        print(f"Retinopatía diabética: no disponible (falta {RD_MODEL_PATH})")
    else:
        none_found = retinopathy["result"] == "sin signos detectados"
        support = "" if not red else ", pero hay lesiones rojas marcadas" if none_found else ", con lesiones rojas visibles"
        print(f"Retinopatía diabética (experimental): {retinopathy['result']}{support} "
              f"(grado esperado {retinopathy['expected_grade']} de 4)")
        if not none_found or red:
            print("  Otras enfermedades de la retina también pueden activarlo: revisar la foto")
    if lesions is None:
        print(f"Lesiones: no disponible (falta {LESION_MODEL_PATH})")
    else:
        c = lesions["counts"]
        print(f"Marcas rojas:     {c['hemorragias']} hemorragias, {c['microaneurismas']} microaneurismas"
              + ("" if red else " (dentro de lo que se ve en retinas sanas)"))
        print(f"Marcas claras:    {c['exudados duros']} exudados duros, {c['exudados blandos']} blandos "
              "(pueden ser reflejos)")
    print("─" * 45)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / f"{args.session}_{date.today().isoformat()}.json"
    lesion_path = None
    if lesion_image is not None:
        lesion_path = report_path.with_name(report_path.stem + "_lesiones.jpg")
        cv2.imwrite(str(lesion_path), lesion_image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    report = {
        "session": args.session,
        "date": date.today().isoformat(),
        "input": str(input_path),
        "mask": str(mask_path),
        "dicom": dicom_metadata(input_path) or None,
        "metrics": metrics,
        "risk_level": risk["level"],
        "risk_score": risk["score"],
        "risk_factors": risk["factors"],
        "risk_deviations": risk["deviations"],
        "risk_camera_reference": args.camera,
        "retinopathy": retinopathy,
        "lesions": lesions,
        "lesion_image": str(lesion_path) if lesion_path else None,
        "image_warning": image_warning,
        "disclaimer": f"Score proxy relativo a {CAMERA_REFERENCES[args.camera]['n']} sanos del dataset {args.camera.upper()}, no validado "
                       "clínicamente: no detecta cerca de la mitad de los enfermos, BAJO no descarta enfermedad. "
                       "El AVR (si está disponible) usa una zona de medición simplificada, no el "
                       "protocolo clínico estandarizado (Knudtson revised formula, 6 vasos principales). "
                       "El clasificador arteria/vena acierta 93-96% en fotos apartadas de RITE, HRF y RAV; "
                       "con otras cámaras puede ser menor, y puede confundir un vaso completo. "
                       "La detección de retinopatía es experimental: con el corte 'posible' detecta 80-93% de los "
                       "casos con 13-34% de falsas alarmas, otras enfermedades también la activan y el grado "
                       "exacto no es fiable. Las lesiones marcadas son una ayuda para saber dónde mirar: puede "
                       "haber lesiones sin marcar y marcas falsas, sobre todo exudados en fotos con reflejos.",
    }
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Reporte guardado en: {report_path}")
    if lesion_path:
        print(f"Imagen de lesiones:  {lesion_path}")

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
