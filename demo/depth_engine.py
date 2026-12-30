"""Depth Anything V2 inference engine (Hugging Face checkpoints, lazy-loaded, cached).

Two kinds of output:
- relative: DAv2-Base, the exact model benchmarked in reports/ (affine-invariant disparity,
  larger = closer, no unit).
- metric:   DAv2-Metric-{Indoor,Outdoor}-Base, fine-tuned on Hypersim / Virtual KITTI,
  outputs depth in metres. Needed for 3D reconstruction and parallax.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MODEL_IDS: dict[str, str] = {
    "relative": "depth-anything/Depth-Anything-V2-Base-hf",
    "indoor": "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf",
    "outdoor": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
}
MAX_DEPTH_M = {"indoor": 20.0, "outdoor": 80.0}
WIDE_ASPECT_THRESHOLD = 1.80  # same rule as the drift warning in api/app.py


def route_domain(width: int, height: int, choice: str = "auto") -> str:
    if choice in ("indoor", "outdoor"):
        return choice
    return "outdoor" if width / height > WIDE_ASPECT_THRESHOLD else "indoor"


@dataclass
class DepthResult:
    rgb: np.ndarray  # (H, W, 3) uint8
    relative: np.ndarray  # (H, W) float32 disparity, larger = closer
    metric: np.ndarray  # (H, W) float32 metres
    domain: str
    latency_ms: dict[str, float] = field(default_factory=dict)
    device: str = "cpu"
    source_size: tuple[int, int] = (0, 0)  # (w, h) of the uploaded image
    crop: tuple[int, int, int, int] = (0, 0, 0, 0)  # (left, top, w, h) kept after border trim

    @property
    def sky(self) -> np.ndarray:
        """Pixels the relative model places at (near) infinity: disparity ~ 0."""
        return self.relative <= 0.01 * float(np.percentile(self.relative, 99))


def trim_uniform_border(image: Image.Image, max_frac: float = 0.1, std_tol: float = 3.0):
    """Remove flat padding (e.g. the white frame around NYU images); returns (image, box).

    A border row/column is "flat" when its pixel std is below `std_tol`. One extra transition
    pixel is removed on every trimmed side.
    """
    a = np.asarray(image, dtype=np.float32)
    h, w = a.shape[:2]
    row_flat = a.std(axis=1).mean(axis=-1) < std_tol
    col_flat = a.std(axis=0).mean(axis=-1) < std_tol

    def run(flags: np.ndarray, limit: int) -> int:
        n = 0
        while n < limit and flags[n]:
            n += 1
        return n + 1 if n else 0

    top, bottom = run(row_flat, int(h * max_frac)), run(row_flat[::-1], int(h * max_frac))
    left, right = run(col_flat, int(w * max_frac)), run(col_flat[::-1], int(w * max_frac))
    box = (left, top, w - left - right, h - top - bottom)
    if box == (0, 0, w, h):
        return image, box
    return image.crop((left, top, w - right, h - bottom)), box


class DepthEngine:
    def __init__(self, device: str | None = None, fp16: bool = True) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = torch.float16 if (fp16 and self.device.type == "cuda") else torch.float32
        self._models: dict[str, tuple[object, torch.nn.Module]] = {}
        self._lock = threading.Lock()

    def _get(self, key: str):
        with self._lock:
            if key not in self._models:
                from transformers import AutoImageProcessor, AutoModelForDepthEstimation

                repo = MODEL_IDS[key]
                processor = AutoImageProcessor.from_pretrained(repo)
                model = AutoModelForDepthEstimation.from_pretrained(repo, dtype=self.dtype)
                self._models[key] = (processor, model.to(self.device).eval())
            return self._models[key]

    @torch.inference_mode()
    def infer(self, image: Image.Image, key: str) -> tuple[np.ndarray, float]:
        processor, model = self._get(key)
        w, h = image.size
        pixel_values = processor(images=image, return_tensors="pt")["pixel_values"]
        pixel_values = pixel_values.to(self.device, self.dtype)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred = model(pixel_values=pixel_values).predicted_depth  # (1, h', w')
        pred = F.interpolate(
            pred.unsqueeze(1).float(), size=(h, w), mode="bicubic", align_corners=False
        )[0, 0]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency = (time.perf_counter() - t0) * 1000.0
        return pred.clamp_min(0).cpu().numpy().astype(np.float32), latency

    def run(
        self, image: Image.Image, domain_choice: str = "auto", max_side: int = 1280
    ) -> DepthResult:
        image = image.convert("RGB")
        source_size = image.size
        image, crop = trim_uniform_border(image)
        if max(image.size) > max_side:
            scale = max_side / max(image.size)
            image = image.resize(
                (round(image.width * scale), round(image.height * scale)), Image.BICUBIC
            )
        domain = route_domain(image.width, image.height, domain_choice)
        relative, t_rel = self.infer(image, "relative")
        metric, t_met = self.infer(image, domain)
        metric = np.clip(metric, 1e-3, MAX_DEPTH_M[domain])
        return DepthResult(
            rgb=np.asarray(image, dtype=np.uint8),
            relative=relative,
            metric=metric,
            domain=domain,
            latency_ms={"relative": t_rel, "metric": t_met},
            device=f"{self.device.type} ({str(self.dtype).replace('torch.', '')})",
            source_size=source_size,
            crop=crop,
        )
