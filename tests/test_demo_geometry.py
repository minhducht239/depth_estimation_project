"""Unit tests for the demo's pinhole geometry and parallax warping (numpy + OpenCV only)."""

import numpy as np
import pytest

from demo.geometry import Intrinsics, backproject, flying_pixel_mask, grid_faces
from demo.parallax import camera_path, displacement_map, warp_view


def test_backproject_then_project_is_identity():
    K = Intrinsics.from_fov(64, 48, 60.0)
    depth = np.random.default_rng(0).uniform(1.0, 5.0, (48, 64)).astype(np.float32)
    pts = backproject(depth, K)
    u = K.fx * pts[..., 0] / pts[..., 2] + K.cx
    v = K.fy * pts[..., 1] / pts[..., 2] + K.cy
    uu, vv = np.meshgrid(np.arange(64), np.arange(48))
    np.testing.assert_allclose(u, uu, atol=1e-3)
    np.testing.assert_allclose(v, vv, atol=1e-3)
    np.testing.assert_allclose(pts[..., 2], depth)


def test_intrinsics_fov_roundtrip_and_scaling():
    K = Intrinsics.from_fov(640, 480, 70.0)
    assert K.hfov_deg == pytest.approx(70.0)
    K2 = K.scaled(320, 240)
    assert K2.fx == pytest.approx(K.fx / 2)
    assert K2.hfov_deg == pytest.approx(70.0)
    Kc = K.cropped(10, 20, 600, 440)
    assert (Kc.cx, Kc.cy) == pytest.approx((K.cx - 10, K.cy - 20))


def test_flying_pixel_mask_flags_edges_not_planes():
    # Slanted plane: disparity affine in v -> no flags. Plus a box in front -> edges flagged.
    v = np.arange(60, dtype=np.float32)[:, None]
    depth = np.repeat(1.0 / (0.1 + 0.004 * v), 80, axis=1)
    assert not flying_pixel_mask(depth, 0.15).any()
    depth[20:40, 30:50] = 1.0
    mask = flying_pixel_mask(depth, 0.15)
    assert mask[19:21, 30:50].all() and mask[20:40, 29:31].all()
    assert not mask[25:35, 35:45].any()  # interior of the box stays valid


def test_grid_faces_skip_invalid_vertices():
    valid = np.ones((3, 3), bool)
    assert grid_faces(valid).shape == (8, 3)
    valid[1, 1] = False  # the centre vertex (index 4) touches every cell
    faces = grid_faces(valid)
    assert 4 not in faces


def test_warp_identity_and_parallax_ordering():
    rng = np.random.default_rng(1)
    rgb = rng.integers(0, 255, (40, 60, 3), dtype=np.uint8)
    depth = np.full((40, 60), 4.0, np.float32)
    K = Intrinsics.from_fov(60, 40, 60.0)
    same = warp_view(rgb, depth, K, (0.0, 0.0, 0.0))
    assert not same.holes.any()
    np.testing.assert_array_equal(same.image, rgb)

    depth[:, 20:30] = 1.0  # near strip
    disp = displacement_map(depth, K, 0.1)
    assert disp[0, 25] == pytest.approx(4 * disp[0, 5])  # 4x nearer -> 4x larger shift
    moved = warp_view(rgb, depth, K, (0.1, 0.0, 0.0))
    assert moved.holes.any()  # disocclusion appears next to the near strip


def test_camera_paths_are_periodic():
    for kind in ("circle", "swing", "dolly"):
        path = camera_path(kind, 24, 0.1)
        assert len(path) == 24
        assert max(abs(c) for t in path for c in t) <= 0.15 + 1e-9
    with pytest.raises(ValueError):
        camera_path("zigzag", 10, 0.1)
