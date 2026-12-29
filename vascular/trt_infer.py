"""
Commit 12 — Inferencia con TensorRT en la Jetson.

Ejecuta motores TensorRT (.engine) de las U-Net de Mirada sobre las mismas baldosas de 512 px que
vascular/tiling.py, usando la memoria CUDA de PyTorch (no hace falta cuda-python ni pycuda).

Modelos con motor (ENGINES): vasos FIVES (segmentación por defecto), vasos DRIVE (ubicación del
disco en fundus/disc_vessel_convergence.py) y clasificador arteria/vena. Los ONNX (opset 17,
entrada fija 1x3x512x512, salida = probabilidad ya con sigmoide/softmax) de los dos de vasos vienen
del proyecto de la PC; el de A/V se exporta acá con export_onnx() (requiere el paquete onnx). FP32 sin TF32 a propósito: en la Jetson el motor
FP16 cambió calibres/Γ en 2 de los 5 casos de referencia y solo ahorraba ~3 % del estudio; FP32 dio
máscaras idénticas a la PC (0 px). Los motores dependen del equipo y de la versión de TensorRT:
no se versionan, se compilan con

  python vascular/trt_infer.py --build

y segment() los usa solo si existen (si no, cae a PyTorch).
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

# checkpoint .pth -> (ONNX, SHA-256 del ONNX, motor). Si el checkpoint se reentrena, hay que
# reexportar el ONNX (export_onnx) y actualizar su SHA-256 acá; el motor viejo deja de usarse.
ENGINES = {
    "unet_fives_e010.pth": (Path("models/portable/unet_fives_supervised_e010_opset17_t512.onnx"),
                            "752b68a31486b99179051340448b0a9c66e0ac05ab0402c09ea1d3fd7bae6df3",
                            Path("models/engines/unet_fives_e010_fp32.engine")),
    "unet_drive_gw.pth": (Path("models/portable/unet_drive_gw_opset17_t512.onnx"),
                          "9c047b0793e856f17e267ec4139a787cdb8b88f9379edbe409c1e56025926992",
                          Path("models/engines/unet_drive_gw_fp32.engine")),
    "av_classifier_gw.pth": (Path("models/portable/av_classifier_gw_opset17_t512.onnx"),
                             "14b522a88a05b10fc2b964087536f9e42ea9cbe110d60a1110fff2c7a579b56f",
                             Path("models/engines/av_classifier_gw_fp32.engine")),
}
ENGINE_PATH = ENGINES["unet_fives_e010.pth"][2]
TRTEXEC = Path("/usr/src/tensorrt/bin/trtexec")
_PREDICTORS = {}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def predictor_for(checkpoint_path):
    """Predictor TensorRT para un checkpoint, o None si no tiene motor compilado o no hay TensorRT.
    Se carga una sola vez por proceso."""
    name = Path(checkpoint_path).name
    if name not in ENGINES:
        return None
    if name not in _PREDICTORS:
        engine = ENGINES[name][2]
        pred = None
        if engine.exists():
            try:
                pred = TrtTilePredictor(engine)
            except Exception as e:  # sin tensorrt, sin GPU o motor de otra versión
                print(f"[WARN] No se pudo usar TensorRT para {name} ({e}); se usa PyTorch")
        _PREDICTORS[name] = pred
    return _PREDICTORS[name]


class TrtTilePredictor:
    """Predictor NCHW float32 -> probabilidad, compatible con vascular.tiling.tiled_probabilities."""

    def __init__(self, engine_path=ENGINE_PATH):
        import tensorrt as trt
        import torch

        self.torch = torch
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"No se pudo cargar el motor TensorRT: {engine_path}")
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.input_name = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.output_name = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
        self.input_shape = tuple(self.engine.get_tensor_shape(self.input_name))
        self.output_shape = tuple(self.engine.get_tensor_shape(self.output_name))
        dev = torch.device("cuda")
        self.d_in = torch.empty(self.input_shape, dtype=torch.float32, device=dev)
        self.d_out = torch.empty(self.output_shape, dtype=torch.float32, device=dev)
        self.context.set_tensor_address(self.input_name, self.d_in.data_ptr())
        self.context.set_tensor_address(self.output_name, self.d_out.data_ptr())
        self.stream = torch.cuda.Stream()

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        if batch.shape != self.input_shape:
            raise ValueError(f"Baldosa {batch.shape} distinta de la entrada fija del motor {self.input_shape}")
        torch = self.torch
        with torch.cuda.stream(self.stream):
            self.d_in.copy_(torch.from_numpy(batch), non_blocking=False)
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT no pudo ejecutar la baldosa")
            out = self.d_out.cpu().numpy()
        self.stream.synchronize()
        return out


def tiled_probabilities_trt(rgb_uint8: np.ndarray, mean, std, predictor: TrtTilePredictor, *,
                            tile_size=512, halo=128, multiple=16, output_channels=1) -> np.ndarray:
    """Igual que vascular.tiling.tiled_probabilities (mismas baldosas, reflejo y recorte de contexto),
    pero la imagen se sube una sola vez a la GPU y el recorte/normalización de cada baldosa se hace
    ahí: en la versión por CPU ese trabajo costaba más que la propia red en fotos grandes.
    Devuelve HxW con un canal, o CxHxW con varios (ej. arteria/vena)."""
    import torch
    from vascular.tiling import iter_tiles, normalization, validate_geometry, _reflect_indices

    rgb = np.asarray(rgb_uint8)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Se esperaba imagen RGB uint8 HxWx3")
    validate_geometry(tile_size, halo, multiple)
    if predictor.input_shape != (1, 3, tile_size, tile_size) or predictor.output_shape[1] != output_channels:
        raise ValueError("El motor no coincide con el tamaño de baldosa o la cantidad de canales")
    center, scale = normalization(mean, std)
    h, w = rgb.shape[:2]
    dev = predictor.d_in.device
    with torch.cuda.stream(predictor.stream):
        img = torch.from_numpy(np.ascontiguousarray(rgb)).to(dev).permute(2, 0, 1).float()
        img /= 255.0
        img -= torch.from_numpy(center).to(dev)[:, None, None]
        img /= torch.from_numpy(scale).to(dev)[:, None, None]
        result = torch.empty((output_channels, h, w), dtype=torch.float32, device=dev)
        idx_cache = {}

        def idx(start, length):
            key = (start, length)
            if key not in idx_cache:
                idx_cache[key] = torch.from_numpy(_reflect_indices(start, tile_size, length)).to(dev)
            return idx_cache[key]

        for t in iter_tiles(h, w, tile_size, halo, multiple):
            if t.output_y1 <= t.output_y0 or t.output_x1 <= t.output_x0:
                continue
            tile = img.index_select(1, idx(t.y, h)).index_select(2, idx(t.x, w))
            predictor.d_in[0].copy_(tile)
            if not predictor.context.execute_async_v3(predictor.stream.cuda_stream):
                raise RuntimeError("TensorRT no pudo ejecutar la baldosa")
            ly0, lx0 = t.output_y0 - t.y, t.output_x0 - t.x
            ly1, lx1 = t.output_y1 - t.y, t.output_x1 - t.x
            result[:, t.output_y0:t.output_y1, t.output_x0:t.output_x1] = predictor.d_out[0, :, ly0:ly1, lx0:lx1]
        out = result.clamp_(0.0, 1.0).cpu().numpy()
    predictor.stream.synchronize()
    return out[0] if output_channels == 1 else out


def export_onnx(checkpoint_path, onnx_path, tile_size=512):
    """Exporta un checkpoint U-Net de Mirada a ONNX opset 17 (FP32, entrada fija, salida con
    sigmoide si tiene 1 canal o softmax si tiene varios), igual que vascular/export_onnx.py del
    proyecto de la PC. Requiere el paquete onnx."""
    import torch
    from vascular.unet_model import UNet

    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    out_ch = ck["state_dict"]["out_conv.weight"].shape[0]
    net = UNet(out_ch=out_ch, base=ck["base_channels"], depth=ck["depth"])
    net.load_state_dict(ck["state_dict"])

    class Probability(torch.nn.Module):
        def __init__(self, network):
            super().__init__()
            self.network = network

        def forward(self, x):
            logits = self.network(x)
            return torch.sigmoid(logits) if out_ch == 1 else torch.softmax(logits, dim=1)

    wrapper = Probability(net).eval()
    dummy = torch.zeros(1, 3, tile_size, tile_size)
    torch.onnx.export(wrapper, (dummy,), str(onnx_path), input_names=["normalized_rgb"],
                      output_names=["vessel_probability" if out_ch == 1 else "av_probability"],
                      opset_version=17, dynamo=False, export_params=True)
    print(f"[OK] {onnx_path} sha256={sha256_file(onnx_path)} (actualizar ENGINES)")


def build_engine(onnx_path, expected_sha, engine_path):
    if not TRTEXEC.exists():
        sys.exit(f"[ERROR] Falta {TRTEXEC}: sudo apt-get install -y libnvinfer-bin")
    actual = sha256_file(onnx_path)
    if actual != expected_sha:
        sys.exit(f"[ERROR] SHA-256 del ONNX no coincide ({actual})")
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(TRTEXEC), f"--onnx={onnx_path}", "--noTF32", f"--saveEngine={engine_path}"]
    print("→", " ".join(cmd))
    log = subprocess.run(cmd, capture_output=True, text=True)
    if log.returncode != 0:
        print(log.stdout[-3000:], log.stderr[-3000:])
        sys.exit("[ERROR] trtexec falló")
    import tensorrt as trt
    meta = {"onnx": str(onnx_path), "onnx_sha256": actual, "engine_sha256": sha256_file(engine_path),
            "precision": "fp32_noTF32", "tensorrt": trt.__version__}
    engine_path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[OK] Motor guardado en {engine_path}")


def main():
    p = argparse.ArgumentParser(description="Motores TensorRT de Mirada")
    p.add_argument("--build", action="store_true", help="Compila los motores FP32 desde los ONNX")
    p.add_argument("--export", nargs=2, metavar=("CHECKPOINT", "ONNX"), help="Exporta un .pth a ONNX")
    args = p.parse_args()
    if args.export:
        export_onnx(*args.export)
    elif args.build:
        for onnx_path, sha, engine in ENGINES.values():
            build_engine(onnx_path, sha, engine)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
