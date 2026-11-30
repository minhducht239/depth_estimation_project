"""Unified Depth Estimation Evaluation Script (Group 2 Data Contract).

Implements Sections 1.2, 2.1, 2.2, 2.3, 3.1, and 6.1 of the implementation plan:
- Reads preds/<model_config>/perf.json and <split>/<image_id>.npy
- NYU Depth v2: Eigen crop [45:471, 41:601], valid mask 0.001 < d_gt <= 10.0 m
- KITTI Eigen Test: uint16 PNG / 256.0, Garg crop [0.4081H:0.9919H, 0.0359W:0.9641W],
  valid mask 0.001 < d_gt < 80.0 m (automatically skips 0 sparse LiDAR pixels)
- Supports all 3 output_space modes:
  * "depth": affine least-squares alignment s*y + t ~ d (s > 0)
  * "disparity": affine least-squares alignment s*y + t ~ 1/d, then invert
  * "metric_depth": evaluates BOTH "direct" (no alignment) and "aligned" (scale/shift)
- Metrics: AbsRel, RMSE, delta1, delta2, delta3
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def fit_scale_shift(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Least-squares fit minimizing sum((s * pred + t - target)^2) with s > 0."""
    pred = pred.astype(np.float64)
    target = target.astype(np.float64)
    a00 = float(np.sum(pred * pred))
    a01 = float(np.sum(pred))
    a11 = float(pred.size)
    b0 = float(np.sum(pred * target))
    b1 = float(np.sum(target))

    det = a00 * a11 - a01 * a01
    if det > 1e-12:
        s = (a11 * b0 - a01 * b1) / det
        t = (-a01 * b0 + a00 * b1) / det
    else:
        s = 0.0
        t = float(np.mean(target))

    # Enforce s > 0 per Section 2.3
    if s <= 0.0:
        s = 1e-6
        t = float(np.mean(target) - s * np.mean(pred))
    return s, t


def align_prediction(
    pred: np.ndarray,
    gt: np.ndarray,
    valid_mask: np.ndarray,
    output_space: str,
    mode: str,
    d_min: float,
    d_max: float,
) -> np.ndarray:
    """Align prediction to ground-truth depth in meters according to output_space."""
    p_valid = pred[valid_mask].astype(np.float64)
    g_valid = gt[valid_mask].astype(np.float64)

    if output_space == "metric_depth" and mode == "direct":
        return np.clip(p_valid, d_min, d_max)

    if output_space in ("depth", "metric_depth"):
        s, t = fit_scale_shift(p_valid, g_valid)
        aligned = s * p_valid + t
        return np.clip(aligned, d_min, d_max)

    if output_space == "disparity":
        target_disp = 1.0 / np.maximum(g_valid, d_min)
        s, t = fit_scale_shift(p_valid, target_disp)
        aligned_disp = np.maximum(s * p_valid + t, 1e-6)
        return np.clip(1.0 / aligned_disp, d_min, d_max)

    raise ValueError(f"Unsupported output_space: {output_space}")


def compute_metrics_vector(pred_valid: np.ndarray, gt_valid: np.ndarray) -> dict[str, float]:
    abs_rel = float(np.mean(np.abs(gt_valid - pred_valid) / gt_valid))
    rmse = float(np.sqrt(np.mean((gt_valid - pred_valid) ** 2)))
    ratio = np.maximum(pred_valid / gt_valid, gt_valid / pred_valid)
    d1 = float(np.mean(ratio < 1.25))
    d2 = float(np.mean(ratio < 1.25**2))
    d3 = float(np.mean(ratio < 1.25**3))
    return {"abs_rel": abs_rel, "rmse": rmse, "delta1": d1, "delta2": d2, "delta3": d3}


def load_gt_and_mask(
    dataset: str, img_id: str, data_root: Path
) -> tuple[np.ndarray, np.ndarray, float, float]:
    if dataset == "nyu":
        gt = np.load(data_root / "nyu_v2" / "test" / f"{img_id}.npy").astype(np.float32)
        h, w = gt.shape
        crop_mask = np.zeros((h, w), dtype=bool)
        crop_mask[45:471, 41:601] = True
        valid = crop_mask & (gt > 0.001) & (gt <= 10.0) & np.isfinite(gt)
        return gt, valid, 0.001, 10.0

    if dataset == "kitti":
        gt_path = data_root / "kitti_eigen_test" / "depth" / f"{img_id}.png"
        gt_raw = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED)
        if gt_raw is None:
            raise FileNotFoundError(f"Missing KITTI GT depth: {gt_path}")
        gt = gt_raw.astype(np.float32) / 256.0
        h, w = gt.shape
        crop_mask = np.zeros((h, w), dtype=bool)
        y0, y1 = int(0.4081 * h), int(0.9919 * h)
        x0, x1 = int(0.0359 * w), int(0.9641 * w)
        crop_mask[y0:y1, x0:x1] = True
        valid = crop_mask & (gt > 0.001) & (gt < 80.0) & np.isfinite(gt)
        return gt, valid, 0.001, 80.0

    raise ValueError(f"Unknown dataset: {dataset}")


def resolve_eval_split(split: str, data_root: Path) -> tuple[str, Path, str]:
    splits_dir = data_root / "splits"
    if split == "nyu_test":
        return "nyu", splits_dir / "nyu_test.txt", "nyu_test"
    if split == "nyu_ablation_100":
        return "nyu", splits_dir / "nyu_ablation_100.txt", "nyu_test"
    if split == "nyu_sample_5":
        return "nyu", splits_dir / "nyu_sample_5.txt", "nyu_test"
    if split == "kitti_test":
        return "kitti", splits_dir / "kitti_test.txt", "kitti_test"
    raise ValueError(f"Unsupported split: {split}")


def evaluate_model_dir(
    pred_dir: Path, split: str, data_root: Path
) -> list[dict]:
    perf_path = pred_dir / "perf.json"
    if not perf_path.exists():
        raise FileNotFoundError(f"Missing perf.json in {pred_dir}")
    perf = json.loads(perf_path.read_text(encoding="utf-8"))
    output_space = perf["output_space"]
    if output_space not in ("depth", "disparity", "metric_depth"):
        raise ValueError(f"Invalid output_space='{output_space}' in {perf_path}")

    dataset, split_file, pred_subdir = resolve_eval_split(split, data_root)
    ids = [
        line.strip()
        for line in split_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    pred_folder = pred_dir / pred_subdir
    if not pred_folder.exists():
        return []

    modes = ["direct", "aligned"] if output_space == "metric_depth" else ["aligned"]
    accum = {
        m: {"abs_rel": 0.0, "rmse": 0.0, "delta1": 0.0, "delta2": 0.0, "delta3": 0.0, "n": 0}
        for m in modes
    }

    missing = 0
    for img_id in ids:
        pred_path = pred_folder / f"{img_id}.npy"
        if not pred_path.exists():
            missing += 1
            continue
        pred = np.load(pred_path).astype(np.float32)
        gt, valid_mask, d_min, d_max = load_gt_and_mask(dataset, img_id, data_root)

        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)

        if not np.any(valid_mask):
            continue

        gt_valid = gt[valid_mask].astype(np.float64)
        for m in modes:
            aligned = align_prediction(
                pred, gt, valid_mask, output_space=output_space, mode=m, d_min=d_min, d_max=d_max
            )
            res = compute_metrics_vector(aligned, gt_valid)
            for k in ("abs_rel", "rmse", "delta1", "delta2", "delta3"):
                accum[m][k] += res[k]
            accum[m]["n"] += 1

    if missing > 0:
        print(f"[Warn] {pred_dir.name} ({split}): missing {missing}/{len(ids)} predictions.")

    rows = []
    for m in modes:
        n = accum[m]["n"]
        if n == 0:
            continue
        rows.append(
            {
                "config_tag": perf.get("config_tag", pred_dir.name),
                "model_name": perf.get("model_name", pred_dir.name),
                "split": split,
                "output_space": output_space,
                "eval_mode": m,
                "n_eval": n,
                "abs_rel": round(accum[m]["abs_rel"] / n, 5),
                "rmse": round(accum[m]["rmse"] / n, 5),
                "delta1": round(accum[m]["delta1"] / n, 5),
                "delta2": round(accum[m]["delta2"] / n, 5),
                "delta3": round(accum[m]["delta3"] / n, 5),
                "latency_sec": perf.get("latency_mean_sec", ""),
                "peak_vram_mb": perf.get("peak_vram_mb", ""),
                "gpu_name": perf.get("gpu_name", ""),
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate depth predictions (Group 2 standard)")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--pred-dir", type=Path, default=None, help="Single model dir under preds/")
    parser.add_argument("--preds-root", type=Path, default=PROJECT_ROOT / "preds")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["nyu_test"],
        help="Splits to evaluate: nyu_test nyu_ablation_100 nyu_sample_5 kitti_test",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=PROJECT_ROOT / "eval" / "results" / "summary.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.pred_dir is not None:
        model_dirs = [args.pred_dir]
    else:
        model_dirs = sorted(
            p for p in args.preds_root.iterdir() if p.is_dir() and (p / "perf.json").exists()
        )

    if not model_dirs:
        print("No model prediction directories with perf.json found.")
        return

    all_rows: list[dict] = []
    for mdir in model_dirs:
        for split in args.splits:
            rows = evaluate_model_dir(mdir, split=split, data_root=args.data_root)
            all_rows.extend(rows)

    if not all_rows:
        print("No matching predictions evaluated.")
        return

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(all_rows[0].keys())
    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    # Pretty console table
    header = (
        f"{'Config':<24} {'Split':<16} {'Mode':<8} {'N':>4} | "
        f"{'AbsRel':>7} {'RMSE':>7} {'d1':>7} {'d2':>7} {'d3':>7} | {'Lat(s)':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in all_rows:
        lat = f"{float(r['latency_sec']):.4f}" if r["latency_sec"] != "" else "-"
        print(
            f"{r['config_tag']:<24} {r['split']:<16} {r['eval_mode']:<8} {r['n_eval']:>4} | "
            f"{r['abs_rel']:>7.4f} {r['rmse']:>7.4f} {r['delta1']:>7.4f} "
            f"{r['delta2']:>7.4f} {r['delta3']:>7.4f} | {lat:>7}"
        )
    print(f"\nSaved results to {args.out_csv}")


if __name__ == "__main__":
    main()
