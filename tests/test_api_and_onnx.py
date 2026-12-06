"""Unit tests for FastAPI serving endpoint (api/app.py) & ONNX export."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from api.app import create_app
from models.pix2pix.export_onnx import benchmark_pytorch_vs_onnx, export_generator_to_onnx
from models.pix2pix.networks import UNetGenerator, init_weights


def _make_png_bytes(width: int, height: int, brightness: int = 128) -> bytes:
    arr = np.full((height, width, 3), brightness, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_fastapi_health_predict_and_metrics() -> None:
    app = create_app(checkpoint_path="", image_size=128)
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.json()["backend"] == "pytorch"

    # Standard NYU-like indoor image
    r_pred = client.post(
        "/predict?return_png=true",
        files={"file": ("indoor.png", _make_png_bytes(320, 240, 120), "image/png")},
    )
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["wide_mode_used"] == "resize"
    assert body["colormap_png_b64"] is not None
    assert body["drift_warnings"] == []

    # Wide KITTI-like image triggers sliding-window + drift warning
    r_wide = client.post(
        "/predict?wide_mode=sliding",
        files={"file": ("kitti.png", _make_png_bytes(600, 200, 15), "image/png")},
    )
    assert r_wide.status_code == 200
    w_body = r_wide.json()
    assert w_body["wide_mode_used"] == "sliding"
    assert len(w_body["drift_warnings"]) >= 2  # wide aspect + low-light

    # Invalid image upload returns 400
    r_bad = client.post("/predict", files={"file": ("bad.png", b"not-an-image", "image/png")})
    assert r_bad.status_code == 400

    # Metrics telemetry recorded both valid predictions
    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    m = r_metrics.json()
    assert m["total_requests"] == 2
    assert m["wide_aspect_requests"] == 1
    assert m["avg_latency_ms"] > 0.0


def test_onnx_export_and_parity(tmp_path: Path) -> None:
    net_g = UNetGenerator(image_size=128, ngf=16)
    init_weights(net_g)
    onnx_path = tmp_path / "pix2pix_128.onnx"

    export_generator_to_onnx(net_g, onnx_path, image_size=128)
    assert onnx_path.exists()

    report = benchmark_pytorch_vs_onnx(
        net_g, onnx_path, image_size=128, n_warmup=1, n_runs=3, quantize=False
    )
    assert report["onnxruntime_cpu_fp32"]["max_abs_diff_norm"] < 1e-4

    # Verify FastAPI can also load and serve the exported ONNX model directly
    onnx_app = create_app(checkpoint_path=str(onnx_path), image_size=128)
    client = TestClient(onnx_app)
    assert client.get("/health").json()["backend"] == "onnx"
    r_pred = client.post(
        "/predict",
        files={"file": ("sample.png", _make_png_bytes(160, 120, 140), "image/png")},
    )
    assert r_pred.status_code == 200
    assert r_pred.json()["backend"] == "onnx"
