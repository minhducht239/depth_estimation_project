"""FastAPI Online Inference Service for Pix2Pix Depth Estimation.

Features:
- Pydantic request/response schemas & input validation
- Supports both PyTorch (.pt) and ONNX Runtime (.onnx) backends via PIX2PIX_CHECKPOINT
- Zero-downtime hot reload via POST /reload (path or Champion/Challenger registry alias)
- Aspect-ratio-aware inference (sliding window for wide scenes like KITTI)
- Built-in JSON telemetry (/metrics), Prometheus exposition (/metrics/prometheus),
  and JSONL prediction logging (api/logger.py)
"""

from __future__ import annotations

import base64
import io
import os
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from PIL import Image, UnidentifiedImageError
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

from api.logger import PredictionLogger
from models.pix2pix.dataset import DEPTH_MAX_METERS, denormalize_depth, rgb_pil_to_tensor
from models.pix2pix.infer import predict_single_image
from models.pix2pix.networks import UNetGenerator
from models.registry import DEFAULT_REGISTRY_PATH, ModelRegistry


class HealthResponse(BaseModel):
    status: str = "ok"
    backend: str
    device: str
    image_size: int
    checkpoint_loaded: bool
    checkpoint_path: str | None = None
    model_version: str = "unregistered"


class DepthStats(BaseModel):
    min_m: float
    max_m: float
    mean_m: float
    std_m: float
    p50_m: float
    p95_m: float


class InputFeatures(BaseModel):
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    aspect_ratio: float = Field(..., gt=0)
    brightness_mean: float = Field(..., ge=0.0, le=1.0)
    contrast_std: float = Field(..., ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    backend: str
    model_version: str = "unregistered"
    latency_ms: float
    wide_mode_used: str
    input_features: InputFeatures
    depth_stats: DepthStats
    drift_warnings: list[str]
    colormap_png_b64: str | None = None


class MetricsResponse(BaseModel):
    total_requests: int
    avg_latency_ms: float
    p95_latency_ms: float
    avg_pred_depth_m: float
    wide_aspect_requests: int
    reload_count: int = 0


class ReloadRequest(BaseModel):
    checkpoint_path: str | None = None
    alias: str | None = None
    image_size: int | None = Field(default=None, gt=0)


class ReloadResponse(BaseModel):
    status: str = "reloaded"
    backend: str
    image_size: int
    checkpoint_loaded: bool
    checkpoint_path: str | None = None
    model_version: str
    reload_count: int


class Pix2PixService:
    """Thread-safe inference wrapper supporting PyTorch, ONNX Runtime, Prometheus, and hot reload."""

    def __init__(
        self,
        checkpoint_path: str | None = None,
        image_size: int = 256,
        model_version: str = "unregistered",
        registry_path: str | Path = DEFAULT_REGISTRY_PATH,
        prediction_log_path: str | Path | None = None,
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.image_size = image_size
        self.max_depth = DEPTH_MAX_METERS
        self.checkpoint_path = checkpoint_path or None
        self.checkpoint_loaded = False
        self.backend = "pytorch"
        self.model_version = model_version
        self.registry_path = Path(registry_path)
        self.net_g: UNetGenerator | None = None
        self.ort_session = None
        self._lock = threading.Lock()
        self.prediction_logger = PredictionLogger(prediction_log_path)

        # Sliding telemetry buffer (JSON /metrics)
        self.total_requests = 0
        self.wide_aspect_requests = 0
        self.reload_count = 0
        self._latencies_ms: deque[float] = deque(maxlen=500)
        self._pred_means: deque[float] = deque(maxlen=500)

        # Isolated Prometheus registry per service instance (test-safe & scrape-ready)
        self.prom_registry = CollectorRegistry()
        self.prom_requests = Counter(
            "depth_requests_total",
            "Total depth estimation inference requests",
            ["backend", "wide_mode"],
            registry=self.prom_registry,
        )
        self.prom_latency = Histogram(
            "depth_inference_latency_seconds",
            "Depth estimation inference latency in seconds",
            buckets=(0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
            registry=self.prom_registry,
        )
        self.prom_drift_warnings = Counter(
            "depth_drift_warnings_total",
            "Total online drift warnings triggered at serving time",
            ["warning_type"],
            registry=self.prom_registry,
        )
        self.prom_pred_mean = Gauge(
            "depth_pred_mean_meters",
            "Mean predicted depth of the latest request in meters",
            registry=self.prom_registry,
        )
        self.prom_reloads = Counter(
            "depth_model_reloads_total",
            "Number of zero-downtime model reloads executed",
            registry=self.prom_registry,
        )
        self.prom_model_info = Gauge(
            "depth_model_info",
            "Active serving model metadata (value is always 1)",
            ["backend", "model_version", "image_size"],
            registry=self.prom_registry,
        )

        self._load_model()

    def _update_model_info_gauge(self) -> None:
        self.prom_model_info.clear()
        self.prom_model_info.labels(
            backend=self.backend,
            model_version=self.model_version,
            image_size=str(self.image_size),
        ).set(1.0)

    def _load_model(self) -> None:
        self.net_g = None
        self.ort_session = None

        if self.checkpoint_path and Path(self.checkpoint_path).exists():
            p = Path(self.checkpoint_path)
            if p.suffix.lower() == ".onnx":
                import onnxruntime as ort

                providers = (
                    ["CUDAExecutionProvider", "CPUExecutionProvider"]
                    if torch.cuda.is_available()
                    else ["CPUExecutionProvider"]
                )
                self.ort_session = ort.InferenceSession(str(p), providers=providers)
                shape = self.ort_session.get_inputs()[0].shape
                if isinstance(shape[-1], int):
                    self.image_size = int(shape[-1])
                self.backend = "onnx"
                self.checkpoint_loaded = True
                self._update_model_info_gauge()
                return

            ckpt = torch.load(p, map_location=self.device, weights_only=False)
            self.image_size = int(ckpt.get("image_size", self.image_size))
            self.max_depth = float(ckpt.get("max_depth", DEPTH_MAX_METERS))
            self.net_g = UNetGenerator(
                image_size=self.image_size,
                ngf=int(ckpt.get("ngf", 64)),
                norm_type=str(ckpt.get("norm", "batch")),
            ).to(self.device)
            self.net_g.load_state_dict(ckpt["net_g"])
            self.net_g.eval()
            self.backend = "pytorch"
            self.checkpoint_loaded = True
            self._update_model_info_gauge()
            return

        # Fallback uninitialized model so API /health and smoke tests work cleanly without weights
        self.net_g = UNetGenerator(image_size=self.image_size).to(self.device)
        self.net_g.eval()
        self.backend = "pytorch"
        self.checkpoint_loaded = False
        self._update_model_info_gauge()

    def reload(
        self,
        checkpoint_path: str | None = None,
        alias: str | None = None,
        image_size: int | None = None,
    ) -> ReloadResponse:
        resolved_ckpt = checkpoint_path
        resolved_size = image_size
        resolved_version = self.model_version

        if alias is not None:
            reg = ModelRegistry(self.registry_path)
            ver = reg.get_alias(alias)
            if ver is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Registry alias '@{alias}' not found in {self.registry_path.name}.",
                )
            resolved_ckpt = ver.checkpoint_path
            resolved_size = resolved_size or ver.image_size
            resolved_version = f"{ver.version} (@{alias})"
        elif resolved_ckpt is not None:
            resolved_version = Path(resolved_ckpt).stem if resolved_ckpt else "unregistered"

        with self._lock:
            if resolved_ckpt is not None:
                self.checkpoint_path = resolved_ckpt or None
            if resolved_size is not None:
                self.image_size = int(resolved_size)
            self.model_version = resolved_version
            self._load_model()
            self.reload_count += 1
            self.prom_reloads.inc()
            return ReloadResponse(
                backend=self.backend,
                image_size=self.image_size,
                checkpoint_loaded=self.checkpoint_loaded,
                checkpoint_path=self.checkpoint_path,
                model_version=self.model_version,
                reload_count=self.reload_count,
            )

    def predict(
        self, rgb_pil: Image.Image, wide_mode: str = "sliding", return_png: bool = False
    ) -> PredictResponse:
        orig_w, orig_h = rgb_pil.size
        rgb_np = np.asarray(rgb_pil, dtype=np.float32) / 255.0
        gray = 0.299 * rgb_np[:, :, 0] + 0.587 * rgb_np[:, :, 1] + 0.114 * rgb_np[:, :, 2]
        aspect = orig_w / max(orig_h, 1)

        input_feats = InputFeatures(
            width=orig_w,
            height=orig_h,
            aspect_ratio=round(aspect, 4),
            brightness_mean=round(float(gray.mean()), 4),
            contrast_std=round(float(gray.std()), 4),
        )

        # Online domain-shift sanity flags (NYU reference: aspect ~1.33, brightness ~0.43)
        warnings: list[str] = []
        warning_types: list[str] = []
        if aspect > 1.8:
            warnings.append(
                f"Wide aspect ratio ({aspect:.2f} > 1.80, outdoor/KITTI-like domain shift)"
            )
            warning_types.append("wide_aspect")
        if input_feats.brightness_mean < 0.18:
            warnings.append(f"Low-light input (brightness={input_feats.brightness_mean:.2f})")
            warning_types.append("low_light")
        elif input_feats.brightness_mean > 0.85:
            warnings.append(f"Overexposed input (brightness={input_feats.brightness_mean:.2f})")
            warning_types.append("overexposed")

        t0 = time.perf_counter()
        with self._lock:
            backend = self.backend
            model_version = self.model_version
            if self.backend == "onnx" and self.ort_session is not None:
                tensor = rgb_pil_to_tensor(rgb_pil, self.image_size).unsqueeze(0).numpy()
                inp_name = self.ort_session.get_inputs()[0].name
                out = self.ort_session.run(None, {inp_name: tensor})[0]
                pred_m = denormalize_depth(out[0, 0], max_depth=self.max_depth)
                if pred_m.shape != (orig_h, orig_w):
                    pred_m = cv2.resize(pred_m, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
                used_mode = "resize"
            else:
                assert self.net_g is not None
                pred_m = predict_single_image(
                    net_g=self.net_g,
                    rgb_pil=rgb_pil,
                    image_size=self.image_size,
                    device=self.device,
                    use_amp=self.device.type == "cuda",
                    max_depth=self.max_depth,
                    wide_mode=wide_mode,
                )
                used_mode = wide_mode if (wide_mode == "sliding" and aspect > 1.8) else "resize"
        latency_sec = time.perf_counter() - t0
        latency_ms = latency_sec * 1000.0

        stats = DepthStats(
            min_m=round(float(pred_m.min()), 4),
            max_m=round(float(pred_m.max()), 4),
            mean_m=round(float(pred_m.mean()), 4),
            std_m=round(float(pred_m.std()), 4),
            p50_m=round(float(np.percentile(pred_m, 50)), 4),
            p95_m=round(float(np.percentile(pred_m, 95)), 4),
        )

        # Update JSON & Prometheus telemetry
        self.total_requests += 1
        if "wide_aspect" in warning_types:
            self.wide_aspect_requests += 1
        self._latencies_ms.append(latency_ms)
        self._pred_means.append(stats.mean_m)

        self.prom_requests.labels(backend=backend, wide_mode=used_mode).inc()
        self.prom_latency.observe(latency_sec)
        self.prom_pred_mean.set(stats.mean_m)
        for wt in warning_types:
            self.prom_drift_warnings.labels(warning_type=wt).inc()

        self.prediction_logger.log(
            {
                "backend": backend,
                "model_version": model_version,
                "latency_ms": round(latency_ms, 2),
                "wide_mode_used": used_mode,
                "input_features": input_feats.model_dump(),
                "depth_stats": stats.model_dump(),
                "drift_warnings": warnings,
                "warning_types": warning_types,
            }
        )

        png_b64 = None
        if return_png:
            p2, p98 = np.percentile(pred_m, [2, 98])
            norm = np.clip((pred_m - p2) / max(p98 - p2, 1e-6), 0.0, 1.0)
            inv = ((1.0 - norm) * 255.0).astype(np.uint8)  # near=bright/warm, far=dark/cool
            colored = cv2.applyColorMap(inv, cv2.COLORMAP_INFERNO)
            ok, buf = cv2.imencode(".png", colored)
            if ok:
                png_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

        return PredictResponse(
            backend=backend,
            model_version=model_version,
            latency_ms=round(latency_ms, 2),
            wide_mode_used=used_mode,
            input_features=input_feats,
            depth_stats=stats,
            drift_warnings=warnings,
            colormap_png_b64=png_b64,
        )

    def get_metrics(self) -> MetricsResponse:
        lats = list(self._latencies_ms)
        means = list(self._pred_means)
        return MetricsResponse(
            total_requests=self.total_requests,
            avg_latency_ms=round(float(np.mean(lats)) if lats else 0.0, 2),
            p95_latency_ms=round(float(np.percentile(lats, 95)) if lats else 0.0, 2),
            avg_pred_depth_m=round(float(np.mean(means)) if means else 0.0, 4),
            wide_aspect_requests=self.wide_aspect_requests,
            reload_count=self.reload_count,
        )

    def render_prometheus(self) -> bytes:
        return generate_latest(self.prom_registry)


def create_app(
    checkpoint_path: str | None = None,
    image_size: int | None = None,
    registry_path: str | Path | None = None,
    prediction_log_path: str | Path | None = None,
) -> FastAPI:
    ckpt = (
        checkpoint_path if checkpoint_path is not None else os.environ.get("PIX2PIX_CHECKPOINT", "")
    )
    sz = image_size if image_size is not None else int(os.environ.get("PIX2PIX_IMAGE_SIZE", "256"))
    reg_p = (
        registry_path
        if registry_path is not None
        else os.environ.get("PIX2PIX_REGISTRY_PATH", str(DEFAULT_REGISTRY_PATH))
    )
    log_p_env = os.environ.get("PIX2PIX_PREDICTION_LOG", "")
    log_p = prediction_log_path if prediction_log_path is not None else (log_p_env or None)

    service = Pix2PixService(
        checkpoint_path=ckpt or None,
        image_size=sz,
        registry_path=reg_p,
        prediction_log_path=log_p,
    )

    application = FastAPI(
        title="Pix2Pix Monocular Depth Estimation API",
        version="0.3.0",
        description="Online RGB-to-Depth serving with Pydantic validation, Prometheus observability, JSONL prediction logging & zero-downtime hot reload",
    )
    application.state.service = service

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            backend=service.backend,
            device=str(service.device),
            image_size=service.image_size,
            checkpoint_loaded=service.checkpoint_loaded,
            checkpoint_path=service.checkpoint_path,
            model_version=service.model_version,
        )

    @application.get("/metrics", response_model=MetricsResponse)
    def metrics() -> MetricsResponse:
        return service.get_metrics()

    @application.get("/metrics/prometheus")
    def metrics_prometheus() -> Response:
        return Response(content=service.render_prometheus(), media_type=CONTENT_TYPE_LATEST)

    @application.post("/reload", response_model=ReloadResponse)
    def reload_model(payload: ReloadRequest | None = None) -> ReloadResponse:
        req = payload or ReloadRequest()
        return service.reload(
            checkpoint_path=req.checkpoint_path,
            alias=req.alias,
            image_size=req.image_size,
        )

    @application.post("/predict", response_model=PredictResponse)
    async def predict(
        file: UploadFile = File(...),
        wide_mode: str = Query("sliding", pattern="^(sliding|resize)$"),
        return_png: bool = Query(False),
    ) -> PredictResponse:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty file uploaded.")
        try:
            rgb_pil = Image.open(io.BytesIO(raw)).convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc
        return service.predict(rgb_pil=rgb_pil, wide_mode=wide_mode, return_png=return_png)

    return application


app = create_app()
