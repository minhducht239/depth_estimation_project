"""Unit tests for Data Distribution Shift & Prediction Drift Monitor (Module 7)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from monitoring.drift_monitor import (
    ImageFeatureRecord,
    collect_records,
    compute_drift_report,
    save_drift_plot,
)


def test_pydantic_feature_schema_validation() -> None:
    with pytest.raises(ValidationError):
        ImageFeatureRecord(
            image_id="bad",
            mean_r=1.5,  # invalid > 1.0
            mean_g=0.5,
            mean_b=0.5,
            brightness_mean=0.5,
            contrast_std=0.2,
            saturation_mean=0.2,
            edge_density=0.1,
            aspect_ratio=1.33,
        )


def test_drift_monitor_no_drift_vs_covariate_shift(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    ref_dir = tmp_path / "ref"
    same_dir = tmp_path / "same"
    shifted_dir = tmp_path / "shifted"
    for d in (ref_dir, same_dir, shifted_dir):
        d.mkdir(parents=True)

    for i in range(15):
        # Indoor-like 120x160 dim warm images
        img_ref = rng.integers(50, 120, size=(120, 160, 3), dtype=np.uint8)
        img_same = rng.integers(50, 120, size=(120, 160, 3), dtype=np.uint8)
        # Outdoor-like wide 90x300 bright images -> strong covariate shift
        img_shift = rng.integers(160, 245, size=(90, 300, 3), dtype=np.uint8)

        Image.fromarray(img_ref).save(ref_dir / f"{i:03d}.png")
        Image.fromarray(img_same).save(same_dir / f"{i:03d}.png")
        Image.fromarray(img_shift).save(shifted_dir / f"{i:03d}.png")

    ref_recs = collect_records(ref_dir)
    same_recs = collect_records(same_dir)
    shift_recs = collect_records(shifted_dir)

    rep_same = compute_drift_report(ref_recs, same_recs, "ref", "same")
    assert rep_same.overall_drift_detected is False

    rep_shift = compute_drift_report(ref_recs, shift_recs, "nyu_like", "kitti_like")
    assert rep_shift.overall_drift_detected is True
    assert rep_shift.drifted_feature_count >= 4

    plot_path = tmp_path / "drift.png"
    save_drift_plot(ref_recs, shift_recs, rep_shift, plot_path)
    assert plot_path.exists()
