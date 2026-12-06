"""Generate verified statistics and publication-grade figures for the Pix2Pix report."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.evaluate import align_prediction, compute_metrics_vector, load_gt_and_mask  # noqa: E402
from models.pix2pix.infer import predict_single_image  # noqa: E402
from models.pix2pix.networks import PatchGANDiscriminator, UNetGenerator  # noqa: E402


def print_model_and_history_stats() -> dict[str, list[dict]]:
    for sz in (256, 512):
        g = UNetGenerator(image_size=sz)
        n_g = sum(p.numel() for p in g.parameters())
        print(f"UNetGenerator({sz}): {n_g:,} params ({n_g / 1e6:.2f}M)")
    d = PatchGANDiscriminator()
    n_d = sum(p.numel() for p in d.parameters())
    print(f"PatchGANDiscriminator(70x70): {n_d:,} params ({n_d / 1e6:.2f}M)")

    histories: dict[str, list[dict]] = {}
    for name in ["pix2pix_nyu_256", "pix2pix_nyu_256_l1only", "pix2pix_nyu_512"]:
        hp = PROJECT_ROOT / "checkpoints" / name / "history.csv"
        rows = list(csv.DictReader(hp.open(encoding="utf-8")))
        histories[name] = rows
        total_sec = sum(float(r["epoch_sec"]) for r in rows)
        val_rows = [r for r in rows if r["val_abs_rel"]]
        best = min(val_rows, key=lambda r: float(r["val_abs_rel"]))
        first, last = rows[0], rows[-1]
        print(f"\n=== {name} ===")
        print(
            f"  Epochs: {len(rows)} | Total train time: {total_sec / 60:.2f} min "
            f"({total_sec / len(rows):.2f} s/epoch)"
        )
        print(
            f"  Epoch 1:   G={first['loss_g']}, L1={first['loss_g_l1']}, D={first['loss_d']}, "
            f"val_AbsRel={first['val_abs_rel']}, val_d1={first['val_delta1']}"
        )
        print(
            f"  Epoch {last['epoch']}: G={last['loss_g']}, L1={last['loss_g_l1']}, D={last['loss_d']}, "
            f"val_AbsRel={last['val_abs_rel']}, val_d1={last['val_delta1']}"
        )
        print(
            f"  Best val:  epoch {best['epoch']} -> AbsRel={best['val_abs_rel']}, "
            f"RMSE={best['val_rmse']}, d1={best['val_delta1']}, d2={best['val_delta2']}, d3={best['val_delta3']}"
        )
    return histories


def plot_training_curves(histories: dict[str, list[dict]], out_path: Path) -> None:
    styles = {
        "pix2pix_nyu_256": ("Pix2Pix 256 (cGAN + L1)", "#d62728", "-"),
        "pix2pix_nyu_256_l1only": ("Pix2Pix 256 (L1-only)", "#1f77b4", "--"),
        "pix2pix_nyu_512": ("Pix2Pix 512 (cGAN + L1)", "#2ca02c", "-."),
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    for name, (label, color, ls) in styles.items():
        rows = histories[name]
        ep = [int(r["epoch"]) for r in rows]
        l1 = [float(r["loss_g_l1"]) for r in rows]
        val_ep = [int(r["epoch"]) for r in rows if r["val_abs_rel"]]
        val_rel = [float(r["val_abs_rel"]) for r in rows if r["val_abs_rel"]]
        val_d1 = [float(r["val_delta1"]) for r in rows if r["val_delta1"]]

        axes[0].plot(ep, l1, label=label, color=color, linestyle=ls, linewidth=1.8)
        axes[1].plot(
            val_ep,
            val_rel,
            label=label,
            color=color,
            linestyle=ls,
            marker="o",
            markersize=2.5,
            linewidth=1.8,
        )
        axes[2].plot(
            val_ep,
            val_d1,
            label=label,
            color=color,
            linestyle=ls,
            marker="o",
            markersize=2.5,
            linewidth=1.8,
        )

    axes[0].set_title("Train L1 Loss (Normalized Depth)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("L1 Loss ↓")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Internal Validation (80 NYU) — AbsRel")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("AbsRel ↓")
    axes[1].grid(alpha=0.3)

    axes[2].set_title(r"Internal Validation (80 NYU) — $\delta_1$ (< 1.25)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel(r"$\delta_1$ ↑")
    axes[2].grid(alpha=0.3)

    fig.suptitle(
        "Pix2Pix Training Convergence & Ablation Curves (NVIDIA L4, NYU Depth v2)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def _load_net_g(ckpt_path: Path) -> tuple[UNetGenerator, int]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sz = int(ckpt.get("image_size", 256))
    net = UNetGenerator(
        image_size=sz,
        ngf=int(ckpt.get("ngf", 64)),
        norm_type=str(ckpt.get("norm", "batch")),
    )
    net.load_state_dict(ckpt["net_g"])
    net.eval()
    return net, sz


def plot_qualitative_nyu(out_path: Path) -> None:
    models_cfg = [
        ("cGAN + L1 (256)", PROJECT_ROOT / "checkpoints" / "pix2pix_nyu_256" / "best.pt"),
        ("L1-only (256)", PROJECT_ROOT / "checkpoints" / "pix2pix_nyu_256_l1only" / "best.pt"),
        ("cGAN + L1 (512)", PROJECT_ROOT / "checkpoints" / "pix2pix_nyu_512" / "best.pt"),
    ]
    loaded = [(label, *_load_net_g(p)) for label, p in models_cfg]

    test_ids = [
        line.strip()
        for line in (PROJECT_ROOT / "data" / "splits" / "nyu_test.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    # 4 diverse indoor test scenes spanning bedroom, office, kitchen, hallway
    chosen_ids = [test_ids[5], test_ids[80], test_ids[220], test_ids[410]]
    data_root = PROJECT_ROOT / "data"

    fig, axes = plt.subplots(len(chosen_ids), 5, figsize=(17, 3.0 * len(chosen_ids)))
    for row_idx, img_id in enumerate(chosen_ids):
        rgb_pil = Image.open(data_root / "nyu_v2" / "test" / f"{img_id}.png").convert("RGB")
        gt, valid, d_min, d_max = load_gt_and_mask("nyu", img_id, data_root)
        vmin, vmax = np.percentile(gt[valid], [2, 98])

        axes[row_idx, 0].imshow(rgb_pil)
        axes[row_idx, 0].set_title(
            f"RGB (NYU #{img_id})" if row_idx == 0 else f"NYU #{img_id}", fontsize=9.5
        )
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(gt, cmap="inferno_r", vmin=vmin, vmax=vmax)
        axes[row_idx, 1].set_title(
            "Ground Truth (m)" if row_idx == 0 else f"[{gt.min():.1f}–{gt.max():.1f}m]",
            fontsize=9.5,
        )
        axes[row_idx, 1].axis("off")

        for col_offset, (label, net_g, sz) in enumerate(loaded):
            pred_m = predict_single_image(
                net_g, rgb_pil, sz, torch.device("cpu"), use_amp=False, wide_mode="resize"
            )
            aligned = align_prediction(pred_m, gt, valid, "metric_depth", "aligned", d_min, d_max)
            m_dir = compute_metrics_vector(np.clip(pred_m[valid], d_min, d_max), gt[valid])
            m_aln = compute_metrics_vector(aligned, gt[valid])
            ax = axes[row_idx, 2 + col_offset]
            ax.imshow(pred_m, cmap="inferno_r", vmin=vmin, vmax=vmax)
            title_prefix = f"{label}\n" if row_idx == 0 else ""
            ax.set_title(
                f"{title_prefix}dir={m_dir['abs_rel']:.2f} | aln={m_aln['abs_rel']:.2f}",
                fontsize=9,
            )
            ax.axis("off")

    fig.suptitle(
        "So sánh định tính Pix2Pix trên NYU Depth v2 Test (thang màu Inferno đảo: gần sáng/ấm, xa tối/lạnh; chuẩn hóa bách phân vị 2–98%)",
        fontsize=11.5,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=105, pil_kwargs={"optimize": True, "compress_level": 9})
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def plot_qualitative_kitti(out_path: Path) -> None:
    data_root = PROJECT_ROOT / "data"
    kitti_ids = [
        line.strip()
        for line in (data_root / "splits" / "kitti_test.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    chosen = [kitti_ids[0], kitti_ids[200]]

    fig, axes = plt.subplots(len(chosen), 3, figsize=(16, 2.7 * len(chosen)))
    for row_idx, img_id in enumerate(chosen):
        rgb = np.asarray(
            Image.open(data_root / "kitti_eigen_test" / "rgb" / f"{img_id}.png").convert("RGB")
        )
        gt, valid, d_min, d_max = load_gt_and_mask("kitti", img_id, data_root)
        pred = np.load(PROJECT_ROOT / "preds" / "pix2pix_nyu_256" / "kitti_test" / f"{img_id}.npy")
        aligned = align_prediction(pred, gt, valid, "metric_depth", "aligned", d_min, d_max)
        m_aln = compute_metrics_vector(aligned, gt[valid])

        axes[row_idx, 0].imshow(rgb)
        axes[row_idx, 0].set_title(
            f"KITTI RGB ({rgb.shape[0]}x{rgb.shape[1]})" if row_idx == 0 else img_id[-17:],
            fontsize=9,
        )
        axes[row_idx, 0].axis("off")

        gt_masked = np.ma.masked_where(gt <= 0, gt)
        axes[row_idx, 1].imshow(gt_masked, cmap="inferno_r", vmin=2.0, vmax=60.0)
        axes[row_idx, 1].set_title("KITTI Sparse LiDAR GT (m)" if row_idx == 0 else "", fontsize=9)
        axes[row_idx, 1].axis("off")

        vmin, vmax = np.percentile(pred, [2, 98])
        axes[row_idx, 2].imshow(pred, cmap="inferno_r", vmin=vmin, vmax=vmax)
        axes[row_idx, 2].set_title(
            f"Pix2Pix 256 Sliding-Window (range [{pred.min():.1f}–{pred.max():.1f}m], aligned AbsRel={m_aln['abs_rel']:.2f})",
            fontsize=8.8,
        )
        axes[row_idx, 2].axis("off")

    fig.suptitle(
        "Đánh giá Cross-Domain (NYU Indoor -> KITTI Outdoor): Ảnh hưởng của Covariate Shift lên Pix2Pix",
        fontsize=11.5,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=105, pil_kwargs={"optimize": True, "compress_level": 9})
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


if __name__ == "__main__":
    histories = print_model_and_history_stats()
    res_dir = PROJECT_ROOT / "eval" / "results"
    plot_training_curves(histories, res_dir / "pix2pix_training_curves.png")
    plot_qualitative_nyu(res_dir / "pix2pix_qualitative_comparison.png")
    plot_qualitative_kitti(res_dir / "pix2pix_kitti_cross_domain.png")
