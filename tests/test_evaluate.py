"""Unit tests for unified evaluation script (eval/evaluate.py)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from eval.evaluate import (
    align_prediction,
    compute_metrics_vector,
    evaluate_model_dir,
    fit_scale_shift,
)


def test_fit_scale_shift_positive_and_degenerate() -> None:
    x = np.linspace(1.0, 5.0, 100)
    y = 2.5 * x + 1.0
    s, t = fit_scale_shift(x, y)
    assert abs(s - 2.5) < 1e-6 and abs(t - 1.0) < 1e-6

    # Inverted negative correlation must still enforce s > 0
    s_neg, _ = fit_scale_shift(x, -2.0 * x + 10.0)
    assert s_neg > 0.0

    # Constant prediction (zero variance) must not divide by zero
    s_const, t_const = fit_scale_shift(np.ones(50), y[:50])
    assert s_const > 0.0 and np.isfinite(t_const)


def test_alignment_all_output_spaces() -> None:
    gt = np.linspace(1.0, 9.0, 1000, dtype=np.float32).reshape(25, 40)
    mask = np.ones_like(gt, dtype=bool)

    # 1. Affine-invariant depth
    p_depth = 3.5 * gt - 2.0
    rec_depth = align_prediction(p_depth, gt, mask, "depth", "aligned", 0.001, 10.0)
    assert compute_metrics_vector(rec_depth, gt[mask])["abs_rel"] < 1e-5

    # 2. Affine-invariant disparity (1/d)
    p_disp = 2.0 * (1.0 / gt) + 0.5
    rec_disp = align_prediction(p_disp, gt, mask, "disparity", "aligned", 0.001, 10.0)
    assert compute_metrics_vector(rec_disp, gt[mask])["abs_rel"] < 1e-5

    # 3. Metric depth direct & aligned
    rec_direct = align_prediction(gt, gt, mask, "metric_depth", "direct", 0.001, 10.0)
    m = compute_metrics_vector(rec_direct, gt[mask])
    assert m["abs_rel"] < 1e-6 and m["delta1"] == 1.0


def test_evaluate_model_dir_nyu_and_kitti(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    (data_root / "nyu_v2" / "test").mkdir(parents=True)
    (data_root / "kitti_eigen_test" / "depth").mkdir(parents=True)
    (data_root / "splits").mkdir(parents=True)

    # Synthetic NYU 480x640 GT
    nyu_gt = np.full((480, 640), 3.0, dtype=np.float32)
    np.save(data_root / "nyu_v2" / "test" / "00001.npy", nyu_gt)
    (data_root / "splits" / "nyu_test.txt").write_text("00001\n", encoding="utf-8")

    # Synthetic KITTI 375x1242 uint16 GT (sparse 0 sky, 20.0m lower region)
    kitti_gt_u16 = np.zeros((375, 1242), dtype=np.uint16)
    kitti_gt_u16[200:, 100:1100] = int(20.0 * 256)
    cv2.imwrite(str(data_root / "kitti_eigen_test" / "depth" / "frame01.png"), kitti_gt_u16)
    (data_root / "splits" / "kitti_test.txt").write_text("frame01\n", encoding="utf-8")

    pred_dir = tmp_path / "preds" / "pix2pix_test"
    (pred_dir / "nyu_test").mkdir(parents=True)
    (pred_dir / "kitti_test").mkdir(parents=True)
    (pred_dir / "perf.json").write_text(
        json.dumps(
            {
                "model_name": "pix2pix",
                "config_tag": "pix2pix_test",
                "output_space": "metric_depth",
                "latency_mean_sec": 0.02,
                "peak_vram_mb": 512.0,
                "gpu_name": "TestGPU",
            }
        ),
        encoding="utf-8",
    )
    np.save(pred_dir / "nyu_test" / "00001.npy", nyu_gt * 1.1)
    np.save(pred_dir / "kitti_test" / "frame01.npy", np.full((375, 1242), 20.0, dtype=np.float32))

    nyu_rows = evaluate_model_dir(pred_dir, split="nyu_test", data_root=data_root)
    assert len(nyu_rows) == 2  # direct + aligned for metric_depth
    direct_row = next(r for r in nyu_rows if r["eval_mode"] == "direct")
    assert abs(direct_row["abs_rel"] - 0.1) < 1e-4

    kitti_rows = evaluate_model_dir(pred_dir, split="kitti_test", data_root=data_root)
    assert len(kitti_rows) == 2
    kitti_direct = next(r for r in kitti_rows if r["eval_mode"] == "direct")
    assert kitti_direct["abs_rel"] < 1e-4 and kitti_direct["delta1"] == 1.0
