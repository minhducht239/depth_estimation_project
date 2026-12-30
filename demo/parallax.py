"""Depth-based novel-view synthesis ("3D Ken Burns" parallax).

For a camera translated by t = (tx, ty, tz), each 3D point P = backproject(u, v, Z) is seen
at P' = P - t and re-projected with the same intrinsics. Near points (small Z) move by
fx * tx / Z pixels, far points barely move: that difference *is* motion parallax.

Forward splatting with a z-buffer keeps the nearest point per target pixel; target pixels that
receive nothing are disocclusions (background that was hidden behind foreground) and are filled
by inpainting.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np

from demo.geometry import Intrinsics, backproject

TRAJECTORIES = ("circle", "swing", "dolly")


@dataclass
class WarpResult:
    image: np.ndarray  # (H, W, 3) uint8, holes left black
    holes: np.ndarray  # (H, W) bool, True where no source pixel landed


def warp_view(
    rgb: np.ndarray, depth: np.ndarray, K: Intrinsics, t: tuple[float, float, float]
) -> WarpResult:
    """Forward-warp `rgb` to a camera translated by `t` (metres), z-buffered."""
    h, w = depth.shape
    pts = backproject(depth, K)
    x = pts[..., 0] - t[0]
    y = pts[..., 1] - t[1]
    z = pts[..., 2] - t[2]
    Kc = K.scaled(w, h) if (w, h) != (K.width, K.height) else K

    valid = z > 1e-3
    zs = np.where(valid, z, 1.0)
    u = np.rint(Kc.fx * x / zs + Kc.cx).astype(np.int64)
    v = np.rint(Kc.fy * y / zs + Kc.cy).astype(np.int64)
    inside = valid & (u >= 0) & (u < w) & (v >= 0) & (v < h)

    target = (v * w + u)[inside]
    depth_t = z[inside]
    colors = rgb.reshape(-1, 3)[inside.ravel()]

    order = np.argsort(depth_t, kind="stable")  # nearest first
    target_sorted = target[order]
    uniq, first = np.unique(target_sorted, return_index=True)  # first hit = nearest point

    out = np.zeros((h * w, 3), np.uint8)
    filled = np.zeros(h * w, bool)
    out[uniq] = colors[order][first]
    filled[uniq] = True
    return WarpResult(image=out.reshape(h, w, 3), holes=~filled.reshape(h, w))


def inpaint_holes(result: WarpResult, radius: int = 3) -> np.ndarray:
    """Fill disocclusions and splatting cracks with Telea inpainting."""
    mask = result.holes.astype(np.uint8) * 255
    if not mask.any():
        return result.image
    return cv2.inpaint(result.image, mask, radius, cv2.INPAINT_TELEA)


def camera_path(kind: str, n_frames: int, amplitude_m: float) -> list[tuple[float, float, float]]:
    """Periodic camera trajectories (loop seamlessly). `amplitude_m` = max sideways shift."""
    if kind not in TRAJECTORIES:
        raise ValueError(f"Unknown trajectory '{kind}', expected one of {TRAJECTORIES}")
    theta = 2.0 * np.pi * np.arange(n_frames) / n_frames
    a = amplitude_m
    if kind == "circle":
        return [(a * np.cos(th), 0.5 * a * np.sin(th), 0.0) for th in theta]
    if kind == "swing":
        return [(a * np.sin(th), 0.0, 0.0) for th in theta]
    # dolly: push in toward the scene and back, with a gentle sideways drift
    return [(0.3 * a * np.sin(th), 0.0, 1.5 * a * (0.5 - 0.5 * np.cos(th))) for th in theta]


def displacement_map(depth: np.ndarray, K: Intrinsics, tx: float) -> np.ndarray:
    """Horizontal pixel shift |du| = fx * |tx| / Z for a sideways camera move of `tx` metres."""
    h, w = depth.shape
    Kc = K.scaled(w, h) if (w, h) != (K.width, K.height) else K
    return Kc.fx * abs(tx) / np.maximum(depth.astype(np.float32), 1e-3)


def crop_border(img: np.ndarray, frac: float) -> np.ndarray:
    """Crop `frac` of each side and resize back, hiding out-of-frame borders."""
    if frac <= 0:
        return img
    h, w = img.shape[:2]
    my, mx = int(h * frac), int(w * frac)
    cropped = img[my : h - my, mx : w - mx]
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)


def render_frames(
    rgb: np.ndarray,
    depth: np.ndarray,
    K: Intrinsics,
    kind: str = "circle",
    n_frames: int = 72,
    amplitude_ratio: float = 0.04,
    border_crop: float = 0.04,
) -> Iterator[np.ndarray]:
    """Yield inpainted novel views along a trajectory scaled to the scene's median depth."""
    amplitude = amplitude_ratio * float(np.median(depth))
    for t in camera_path(kind, n_frames, amplitude):
        frame = inpaint_holes(warp_view(rgb, depth, K, t))
        yield crop_border(frame, border_crop)
