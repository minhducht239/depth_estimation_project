"""Pinhole-camera geometry for the depth demo.

Camera convention (OpenCV): X right, Y down, Z forward (metres).
glTF / viewer convention:   X right, Y up,   Z toward the viewer  ->  (X, -Y, -Z).

Only numpy + OpenCV are needed here; trimesh is imported lazily inside the export helpers,
so this module stays importable (and unit-testable) in the lean CI environment.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole intrinsics for an image of size (width, height)."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float) -> Intrinsics:
        """Square pixels, principal point at the image centre, horizontal FOV in degrees."""
        fx = (width / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
        return cls(float(fx), float(fx), (width - 1) / 2.0, (height - 1) / 2.0, width, height)

    def scaled(self, width: int, height: int) -> Intrinsics:
        """Intrinsics of the same camera after resizing the image to (width, height)."""
        sx, sy = width / self.width, height / self.height
        return Intrinsics(
            self.fx * sx,
            self.fy * sy,
            (self.cx + 0.5) * sx - 0.5,
            (self.cy + 0.5) * sy - 0.5,
            width,
            height,
        )

    def cropped(self, left: int, top: int, width: int, height: int) -> Intrinsics:
        """Intrinsics after cropping a (width, height) window whose top-left is (left, top)."""
        return Intrinsics(self.fx, self.fy, self.cx - left, self.cy - top, width, height)

    @property
    def hfov_deg(self) -> float:
        return float(np.degrees(2.0 * np.arctan(self.width / (2.0 * self.fx))))


# Calibrated cameras of the two benchmark datasets (native resolutions).
PRESETS: dict[str, Intrinsics] = {
    "nyu": Intrinsics(518.8579, 519.4696, 325.5824, 253.7362, 640, 480),
    "kitti": Intrinsics(721.5377, 721.5377, 609.5593, 172.8540, 1242, 375),
}


def backproject(depth: np.ndarray, K: Intrinsics) -> np.ndarray:
    """Lift every pixel (u, v) with depth Z to a 3D point: X=(u-cx)Z/fx, Y=(v-cy)Z/fy.

    Returns an (H, W, 3) float32 array in camera coordinates.
    """
    h, w = depth.shape
    if (w, h) != (K.width, K.height):
        K = K.scaled(w, h)
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    z = depth.astype(np.float32)
    x = (u - K.cx) * z / K.fx
    y = (v - K.cy) * z / K.fy
    return np.stack([x, y, z], axis=-1)


def flying_pixel_mask(depth: np.ndarray, threshold: float = 0.15) -> np.ndarray:
    """True on depth discontinuities, where back-projected points would "fly" in mid-air.

    Monocular networks blur object boundaries, so boundary pixels get an in-between depth and
    float between foreground and background once lifted to 3D. We measure the jump of the
    *disparity* d = 1/Z inside a 3x3 window, normalised by the median disparity:

        jump = (max d - min d) / median(d)

    Disparity is affine in (u, v) on any plane, so floors and walls give a small, constant jump
    (even far away on a KITTI road), while true object edges give a large one.
    """
    z = depth.astype(np.float32)
    bad = ~np.isfinite(z) | (z <= 0)
    disp = 1.0 / np.maximum(np.where(bad, np.inf, z), 1e-6)
    kernel = np.ones((3, 3), np.uint8)
    jump = (cv2.dilate(disp, kernel) - cv2.erode(disp, kernel)) / max(
        float(np.median(disp[~bad])) if (~bad).any() else 1.0, 1e-6
    )
    return (jump > threshold) | bad


def grid_faces(valid: np.ndarray) -> np.ndarray:
    """Triangulate the pixel grid; keep a triangle only if its three vertices are valid.

    Winding (a, c, b) / (b, c, d) makes the faces point toward the camera.
    """
    h, w = valid.shape
    idx = np.arange(h * w, dtype=np.int64).reshape(h, w)
    a, b = idx[:-1, :-1], idx[:-1, 1:]
    c, d = idx[1:, :-1], idx[1:, 1:]
    va, vb = valid[:-1, :-1], valid[:-1, 1:]
    vc, vd = valid[1:, :-1], valid[1:, 1:]
    t1 = np.stack([a, c, b], axis=-1)[va & vc & vb]
    t2 = np.stack([b, c, d], axis=-1)[vb & vc & vd]
    return np.concatenate([t1, t2], axis=0).reshape(-1, 3)


def to_viewer_coords(points: np.ndarray) -> np.ndarray:
    """OpenCV camera coords -> glTF (Y up, camera looking down -Z)."""
    out = points.astype(np.float32).copy()
    out[..., 1] *= -1.0
    out[..., 2] *= -1.0
    return out


@dataclass
class SceneGeometry:
    points: np.ndarray  # (H, W, 3) camera coordinates, metres
    colors: np.ndarray  # (H, W, 3) uint8
    valid: np.ndarray  # (H, W) bool, False on flying pixels
    K: Intrinsics

    @property
    def n_valid(self) -> int:
        return int(self.valid.sum())


def build_scene(
    rgb: np.ndarray,
    depth: np.ndarray,
    K: Intrinsics,
    target_points: int = 80_000,
    edge_threshold: float = 0.15,
    exclude: np.ndarray | None = None,
) -> SceneGeometry:
    """Downsample RGB-D to about `target_points` pixels, back-project and flag flying pixels.

    A pixel budget (instead of a max side) keeps wide KITTI frames as dense as 4:3 NYU ones.

    `exclude` (full-resolution bool mask, e.g. sky) marks extra pixels to drop.
    """
    h, w = depth.shape
    scale = min(1.0, float(np.sqrt(target_points / (h * w))))
    nw, nh = max(2, round(w * scale)), max(2, round(h * scale))
    depth_s = cv2.resize(depth.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
    rgb_s = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    Ks = K.scaled(nw, nh)
    pts = backproject(depth_s, Ks)
    valid = ~flying_pixel_mask(depth_s, edge_threshold)
    if exclude is not None:
        ex = cv2.resize(exclude.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
        valid &= ex == 0
    return SceneGeometry(points=pts, colors=rgb_s, valid=valid, K=Ks)


def export_mesh_glb(scene: SceneGeometry, path: str | Path, center: bool = True) -> Path:
    """Write a vertex-coloured triangle mesh (.glb) that any glTF viewer can orbit."""
    import trimesh

    verts = to_viewer_coords(scene.points.reshape(-1, 3))
    if center:
        verts = verts - verts[scene.valid.ravel()].mean(axis=0)
    faces = grid_faces(scene.valid)
    rgba = np.concatenate(
        [scene.colors.reshape(-1, 3), np.full((verts.shape[0], 1), 255, np.uint8)], axis=1
    )
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=rgba, process=False)
    mesh.remove_unreferenced_vertices()
    path = Path(path)
    mesh.export(path)
    return path


def export_pointcloud_ply(scene: SceneGeometry, path: str | Path) -> Path:
    """Write the filtered, coloured point cloud (.ply, camera coordinates in metres)."""
    import trimesh

    m = scene.valid.ravel()
    cloud = trimesh.PointCloud(
        vertices=scene.points.reshape(-1, 3)[m], colors=scene.colors.reshape(-1, 3)[m]
    )
    path = Path(path)
    cloud.export(path)
    return path
