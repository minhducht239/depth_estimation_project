"""Covariate Shift & Prediction Drift Monitor (Module 7: Monitoring & Observability).

Implements key techniques from Lecture 7 (`7_monitoring.pdf`):
- Feature schema validation via Pydantic (`ImageFeatureRecord`)
- Two-sample Kolmogorov-Smirnov (KS) test (`scipy.stats.ks_2samp`) comparing a
  reference dataset (e.g., NYU Depth v2 indoor train) against a current/target domain
  (e.g., KITTI outdoor test or `real_photos/`)
- Optional Prediction Drift monitoring when depth `.npy` prediction dirs are provided
- Exports structured JSON report (consumed by CML GitHub Actions) + visual distribution
  comparison plot (.png) for the final report/slides
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field
from scipy.stats import ks_2samp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class ImageFeatureRecord(BaseModel):
    """Pydantic schema enforcing valid ranges for extracted RGB (+ optional depth) features."""

    image_id: str
    mean_r: float = Field(..., ge=0.0, le=1.0)
    mean_g: float = Field(..., ge=0.0, le=1.0)
    mean_b: float = Field(..., ge=0.0, le=1.0)
    brightness_mean: float = Field(..., ge=0.0, le=1.0)
    contrast_std: float = Field(..., ge=0.0, le=1.0)
    saturation_mean: float = Field(..., ge=0.0, le=1.0)
    edge_density: float = Field(..., ge=0.0, le=1.0)
    aspect_ratio: float = Field(..., gt=0.0)
    pred_depth_mean: float | None = Field(default=None, ge=0.0)
    pred_depth_std: float | None = Field(default=None, ge=0.0)
    pred_depth_p95: float | None = Field(default=None, ge=0.0)


class FeatureDriftResult(BaseModel):
    feature: str
    ref_mean: float
    ref_std: float
    cur_mean: float
    cur_std: float
    ks_statistic: float
    p_value: float
    drift_detected: bool


class DriftReport(BaseModel):
    reference_name: str
    current_name: str
    n_reference: int
    n_current: int
    alpha: float
    ks_threshold: float
    total_features: int
    drifted_feature_count: int
    overall_drift_detected: bool
    features: list[FeatureDriftResult]


def extract_image_features(
    image_path: Path, pred_npy_path: Path | None = None
) -> ImageFeatureRecord:
    """Extract validated RGB appearance & geometry features (+ optional depth stats)."""
    rgb_pil = Image.open(image_path).convert("RGB")
    w, h = rgb_pil.size
    # Downsample slightly for fast consistent edge/color statistics
    small = rgb_pil.resize((320, max(1, int(round(320 * h / max(w, 1))))), Image.BILINEAR)
    arr = np.asarray(small, dtype=np.float32) / 255.0

    hsv = cv2.cvtColor((arr * 255.0).astype(np.uint8), cv2.COLOR_RGB2HSV)
    gray_u8 = cv2.cvtColor((arr * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray_u8, 80, 160)

    gray = gray_u8.astype(np.float32) / 255.0
    payload: dict = {
        "image_id": image_path.stem,
        "mean_r": float(arr[:, :, 0].mean()),
        "mean_g": float(arr[:, :, 1].mean()),
        "mean_b": float(arr[:, :, 2].mean()),
        "brightness_mean": float(gray.mean()),
        "contrast_std": float(gray.std()),
        "saturation_mean": float(hsv[:, :, 1].mean() / 255.0),
        "edge_density": float((edges > 0).mean()),
        "aspect_ratio": float(w / max(h, 1)),
    }

    if pred_npy_path is not None and pred_npy_path.exists():
        d = np.load(pred_npy_path).astype(np.float32)
        d = d[np.isfinite(d)]
        if d.size > 0:
            d = np.maximum(d, 0.0)
            payload["pred_depth_mean"] = float(d.mean())
            payload["pred_depth_std"] = float(d.std())
            payload["pred_depth_p95"] = float(np.percentile(d, 95))

    return ImageFeatureRecord(**payload)


def collect_records(
    image_dir: Path,
    pred_dir: Path | None = None,
    max_images: int = 200,
) -> list[ImageFeatureRecord]:
    paths = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not paths:
        raise FileNotFoundError(f"No images found in {image_dir}")
    if max_images > 0 and len(paths) > max_images:
        indices = np.linspace(0, len(paths) - 1, max_images).round().astype(int)
        paths = [paths[i] for i in indices]

    records: list[ImageFeatureRecord] = []
    for p in paths:
        pred_path = (pred_dir / f"{p.stem}.npy") if pred_dir is not None else None
        records.append(extract_image_features(p, pred_npy_path=pred_path))
    return records


def compute_drift_report(
    ref_records: list[ImageFeatureRecord],
    cur_records: list[ImageFeatureRecord],
    reference_name: str,
    current_name: str,
    alpha: float = 0.05,
    ks_threshold: float = 0.15,
) -> DriftReport:
    """Run two-sample KS test on every shared feature between reference and current sets."""
    base_features = [
        "mean_r",
        "mean_g",
        "mean_b",
        "brightness_mean",
        "contrast_std",
        "saturation_mean",
        "edge_density",
        "aspect_ratio",
    ]
    pred_features = ["pred_depth_mean", "pred_depth_std", "pred_depth_p95"]

    feature_names = list(base_features)
    if all(r.pred_depth_mean is not None for r in ref_records) and all(
        r.pred_depth_mean is not None for r in cur_records
    ):
        feature_names.extend(pred_features)

    results: list[FeatureDriftResult] = []
    for fname in feature_names:
        ref_vals = np.array([getattr(r, fname) for r in ref_records], dtype=np.float64)
        cur_vals = np.array([getattr(r, fname) for r in cur_records], dtype=np.float64)
        ks = ks_2samp(ref_vals, cur_vals)
        ks_stat = float(ks.statistic)
        p_val = float(ks.pvalue)
        # Significant AND meaningful effect size (Lecture 7: "Not all shifts are equal")
        drifted = bool(p_val < alpha and ks_stat >= ks_threshold)
        results.append(
            FeatureDriftResult(
                feature=fname,
                ref_mean=round(float(ref_vals.mean()), 5),
                ref_std=round(float(ref_vals.std()), 5),
                cur_mean=round(float(cur_vals.mean()), 5),
                cur_std=round(float(cur_vals.std()), 5),
                ks_statistic=round(ks_stat, 5),
                p_value=p_val,
                drift_detected=drifted,
            )
        )

    n_drifted = sum(1 for r in results if r.drift_detected)
    return DriftReport(
        reference_name=reference_name,
        current_name=current_name,
        n_reference=len(ref_records),
        n_current=len(cur_records),
        alpha=alpha,
        ks_threshold=ks_threshold,
        total_features=len(results),
        drifted_feature_count=n_drifted,
        overall_drift_detected=n_drifted > 0,
        features=results,
    )


def save_drift_plot(
    ref_records: list[ImageFeatureRecord],
    cur_records: list[ImageFeatureRecord],
    report: DriftReport,
    save_path: Path,
) -> None:
    """Plot side-by-side KDE/histogram distributions for top monitored features."""
    n = len(report.features)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.2 * rows))
    axes_flat = np.atleast_1d(axes).flatten()

    for idx, feat in enumerate(report.features):
        ax = axes_flat[idx]
        ref_vals = [getattr(r, feat.feature) for r in ref_records]
        cur_vals = [getattr(r, feat.feature) for r in cur_records]
        ax.hist(ref_vals, bins=20, alpha=0.55, density=True, label=report.reference_name)
        ax.hist(cur_vals, bins=20, alpha=0.55, density=True, label=report.current_name)
        tag = "DRIFT" if feat.drift_detected else "OK"
        color = "crimson" if feat.drift_detected else "forestgreen"
        ax.set_title(
            f"{feat.feature}\nKS={feat.ks_statistic:.2f}, p={feat.p_value:.1e} [{tag}]",
            fontsize=9,
            color=color,
        )
        if idx == 0:
            ax.legend(fontsize=8)

    for j in range(n, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle(
        f"Data Distribution Shift: {report.reference_name} vs {report.current_name} "
        f"({report.drifted_feature_count}/{report.total_features} features drifted)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run KS-test Covariate & Prediction Drift Monitor")
    parser.add_argument("--ref-dir", type=Path, required=True, help="Reference RGB directory")
    parser.add_argument("--cur-dir", type=Path, required=True, help="Current/Target RGB directory")
    parser.add_argument("--ref-pred-dir", type=Path, default=None)
    parser.add_argument("--cur-pred-dir", type=Path, default=None)
    parser.add_argument("--ref-name", type=str, default="nyu_train")
    parser.add_argument("--cur-name", type=str, default="kitti_test")
    parser.add_argument("--max-images", type=int, default=200)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--ks-threshold", type=float, default=0.15)
    parser.add_argument(
        "--out-dir", type=Path, default=PROJECT_ROOT / "monitoring" / "reports"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ref_recs = collect_records(args.ref_dir, pred_dir=args.ref_pred_dir, max_images=args.max_images)
    cur_recs = collect_records(args.cur_dir, pred_dir=args.cur_pred_dir, max_images=args.max_images)

    report = compute_drift_report(
        ref_recs,
        cur_recs,
        reference_name=args.ref_name,
        current_name=args.cur_name,
        alpha=args.alpha,
        ks_threshold=args.ks_threshold,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"drift_{args.ref_name}_vs_{args.cur_name}"
    json_path = args.out_dir / f"{stem}.json"
    png_path = args.out_dir / f"{stem}.png"

    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    save_drift_plot(ref_recs, cur_recs, report, png_path)

    print(
        f"[Drift Monitor] {report.reference_name} (n={report.n_reference}) vs "
        f"{report.current_name} (n={report.n_current}) -> "
        f"Drifted: {report.drifted_feature_count}/{report.total_features}"
    )
    for f in report.features:
        flag = "DRIFT" if f.drift_detected else "ok"
        print(
            f"  {f.feature:<18} | ref={f.ref_mean:.3f}±{f.ref_std:.3f} | "
            f"cur={f.cur_mean:.3f}±{f.cur_std:.3f} | KS={f.ks_statistic:.3f} "
            f"p={f.p_value:.2e} [{flag}]"
        )
    print(f"Saved report -> {json_path}\nSaved plot   -> {png_path}")


if __name__ == "__main__":
    main()
