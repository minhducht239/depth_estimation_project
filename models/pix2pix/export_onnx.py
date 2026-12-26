"""Export Pix2Pix U-Net Generator to ONNX & Benchmark Optimization (Module 6.2).

Implements:
- Export PyTorch UNetGenerator -> ONNX (dynamic batch axis)
- Numerical parity verification (PyTorch FP32 vs ONNX Runtime FP32)
- Optional INT8 dynamic quantization (ONNX Runtime)
- Latency (ms), FPS, and model size (MB) benchmark report saved to JSON
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.pix2pix.dataset import DEPTH_MAX_METERS, denormalize_depth  # noqa: E402
from models.pix2pix.networks import UNetGenerator, init_weights  # noqa: E402


def export_generator_to_onnx(
    net_g: UNetGenerator,
    onnx_path: Path,
    image_size: int = 256,
    opset_version: int = 18,
) -> Path:
    """Export UNetGenerator to ONNX and verify graph validity."""
    net_g.eval().cpu()
    dummy = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        net_g,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["rgb"],
        output_names=["depth_norm"],
        dynamic_axes={"rgb": {0: "batch"}, "depth_norm": {0: "batch"}},
    )
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    return onnx_path


def benchmark_pytorch_vs_onnx(
    net_g: UNetGenerator,
    onnx_path: Path,
    image_size: int = 256,
    n_warmup: int = 3,
    n_runs: int = 15,
    quantize: bool = False,
) -> dict:
    """Benchmark PyTorch FP32 vs ONNX Runtime FP32 (and optional INT8 quantized)."""
    net_g.eval().cpu()
    x_torch = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    x_np = x_torch.numpy()

    # 1. PyTorch CPU FP32
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = net_g(x_torch)
        pt_times = []
        pt_out = None
        for _ in range(n_runs):
            t0 = time.perf_counter()
            pt_out = net_g(x_torch)
            pt_times.append((time.perf_counter() - t0) * 1000.0)
    pt_np = pt_out.numpy()

    # 2. ONNX Runtime CPU FP32
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    for _ in range(n_warmup):
        _ = sess.run(None, {inp_name: x_np})
    ort_times = []
    ort_out = None
    for _ in range(n_runs):
        t0 = time.perf_counter()
        ort_out = sess.run(None, {inp_name: x_np})[0]
        ort_times.append((time.perf_counter() - t0) * 1000.0)

    max_diff_norm = float(np.max(np.abs(pt_np - ort_out)))
    max_diff_meters = float(
        np.max(
            np.abs(
                denormalize_depth(pt_np, DEPTH_MAX_METERS)
                - denormalize_depth(ort_out, DEPTH_MAX_METERS)
            )
        )
    )

    pt_mean = float(np.mean(pt_times))
    ort_mean = float(np.mean(ort_times))
    report: dict = {
        "image_size": image_size,
        "onnx_path": str(onnx_path),
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024**2), 2),
        "pytorch_cpu_fp32": {
            "latency_mean_ms": round(pt_mean, 2),
            "fps": round(1000.0 / max(pt_mean, 1e-6), 2),
        },
        "onnxruntime_cpu_fp32": {
            "latency_mean_ms": round(ort_mean, 2),
            "fps": round(1000.0 / max(ort_mean, 1e-6), 2),
            "speedup_vs_pytorch": round(pt_mean / max(ort_mean, 1e-6), 2),
            "max_abs_diff_norm": round(max_diff_norm, 6),
            "max_abs_diff_meters": round(max_diff_meters, 6),
        },
    }

    if quantize:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            q_path = onnx_path.with_name(f"{onnx_path.stem}_int8.onnx")
            quantize_dynamic(str(onnx_path), str(q_path), weight_type=QuantType.QUInt8)
            q_sess = ort.InferenceSession(str(q_path), providers=["CPUExecutionProvider"])
            for _ in range(n_warmup):
                _ = q_sess.run(None, {inp_name: x_np})
            q_times = []
            q_out = None
            for _ in range(n_runs):
                t0 = time.perf_counter()
                q_out = q_sess.run(None, {inp_name: x_np})[0]
                q_times.append((time.perf_counter() - t0) * 1000.0)
            q_mean = float(np.mean(q_times))
            q_diff_m = float(
                np.mean(
                    np.abs(
                        denormalize_depth(pt_np, DEPTH_MAX_METERS)
                        - denormalize_depth(q_out, DEPTH_MAX_METERS)
                    )
                )
            )
            report["onnxruntime_cpu_int8"] = {
                "onnx_path": str(q_path),
                "size_mb": round(q_path.stat().st_size / (1024**2), 2),
                "latency_mean_ms": round(q_mean, 2),
                "fps": round(1000.0 / max(q_mean, 1e-6), 2),
                "speedup_vs_pytorch": round(pt_mean / max(q_mean, 1e-6), 2),
                "mean_abs_diff_meters": round(q_diff_m, 4),
            }
        except Exception as exc:
            report["onnxruntime_cpu_int8"] = {"error": str(exc)}

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Pix2Pix Generator to ONNX & benchmark")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to best.pt")
    parser.add_argument("--image-size", type=int, default=256, choices=[128, 256, 512])
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "checkpoints" / "pix2pix_generator.onnx"
    )
    parser.add_argument(
        "--quantize", action="store_true", help="Also run INT8 dynamic quantization"
    )
    parser.add_argument("--runs", type=int, default=15)
    parser.add_argument(
        "--report-json",
        type=Path,
        default=PROJECT_ROOT / "eval" / "results" / "onnx_benchmark.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_size = args.image_size

    if args.checkpoint is not None and args.checkpoint.exists():
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        image_size = int(ckpt.get("image_size", image_size))
        net_g = UNetGenerator(
            image_size=image_size,
            ngf=int(ckpt.get("ngf", 64)),
            norm_type=str(ckpt.get("norm", "batch")),
        )
        net_g.load_state_dict(ckpt["net_g"])
    else:
        net_g = UNetGenerator(image_size=image_size)
        init_weights(net_g)

    export_generator_to_onnx(net_g, args.output, image_size=image_size)
    report = benchmark_pytorch_vs_onnx(
        net_g, args.output, image_size=image_size, n_runs=args.runs, quantize=args.quantize
    )
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
