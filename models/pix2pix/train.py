"""Train Pix2Pix (Conditional GAN) for Monocular Depth Estimation on NYU Depth v2.

Implements Section 3.1 of the implementation plan:
- Generator: U-Net (3ch RGB -> 1ch Depth, Tanh)
- Discriminator: 70x70 PatchGAN (4ch RGB+Depth)
- Loss: L_G = lambda_gan * L_cGAN(G, D) + lambda_l1 * L_L1(G)  (default lambda_l1=100)
- Ablation: set --lambda-gan 0.0 for L1-only training, or --image-size 512 for 512x512.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.pix2pix.dataset import (
    DEPTH_MAX_METERS,
    NYUPix2PixDataset,
    denormalize_depth,
)
from models.pix2pix.networks import (
    GANLoss,
    PatchGANDiscriminator,
    UNetGenerator,
    init_weights,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_nyu_metrics(pred_m: np.ndarray, gt_m: np.ndarray) -> dict[str, float]:
    """Compute AbsRel, RMSE, delta1-3 on NYU Depth v2 with Eigen crop & valid mask."""
    h, w = gt_m.shape
    if pred_m.shape != gt_m.shape:
        pred_m = cv2.resize(pred_m, (w, h), interpolation=cv2.INTER_LINEAR)

    # Eigen crop [45:471, 41:601] on 480x640
    crop_mask = np.zeros((h, w), dtype=bool)
    crop_mask[45:471, 41:601] = True
    valid_mask = crop_mask & (gt_m > 0.001) & (gt_m <= 10.0) & np.isfinite(gt_m)

    gt = gt_m[valid_mask].astype(np.float64)
    pred = np.clip(pred_m[valid_mask].astype(np.float64), 0.001, 10.0)

    abs_rel = float(np.mean(np.abs(gt - pred) / gt))
    rmse = float(np.sqrt(np.mean((gt - pred) ** 2)))
    thresh = np.maximum(pred / gt, gt / pred)
    d1 = float(np.mean(thresh < 1.25))
    d2 = float(np.mean(thresh < 1.25**2))
    d3 = float(np.mean(thresh < 1.25**3))
    return {"abs_rel": abs_rel, "rmse": rmse, "delta1": d1, "delta2": d2, "delta3": d3}


def save_sample_grid(
    rgb_batch: torch.Tensor,
    gt_batch: torch.Tensor,
    pred_batch: torch.Tensor,
    save_path: Path,
    max_samples: int = 4,
) -> None:
    """Save RGB | GT Depth | Predicted Depth visual comparison grid."""
    n = min(max_samples, rgb_batch.size(0))
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.2 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for i in range(n):
        rgb = ((rgb_batch[i].cpu().numpy().transpose(1, 2, 0) + 1.0) * 0.5).clip(0, 1)
        gt = denormalize_depth(gt_batch[i, 0].cpu().numpy())
        pred = denormalize_depth(pred_batch[i, 0].cpu().numpy())

        vmin, vmax = np.percentile(gt, [2, 98])
        if vmax <= vmin:
            vmin, vmax = 0.0, DEPTH_MAX_METERS

        axes[i, 0].imshow(rgb)
        axes[i, 0].set_title("RGB" if i == 0 else "")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(gt, cmap="inferno_r", vmin=vmin, vmax=vmax)
        axes[i, 1].set_title("GT Depth (m)" if i == 0 else "")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(pred, cmap="inferno_r", vmin=vmin, vmax=vmax)
        axes[i, 2].set_title("Pix2Pix Pred (m)" if i == 0 else "")
        axes[i, 2].axis("off")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


@torch.no_grad()
def evaluate_validation(
    net_g: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    sample_save_path: Path | None = None,
) -> dict[str, float]:
    net_g.eval()
    totals = {"abs_rel": 0.0, "rmse": 0.0, "delta1": 0.0, "delta2": 0.0, "delta3": 0.0}
    count = 0
    saved_grid = False

    for batch in val_loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            fake_depth = net_g(rgb)

        if sample_save_path is not None and not saved_grid:
            save_sample_grid(rgb, batch["depth"], fake_depth, sample_save_path)
            saved_grid = True

        fake_np = fake_depth.float().cpu().numpy()[:, 0]  # (B, S, S)
        gt_orig = batch["depth_gt_orig"].numpy()  # (B, H, W)
        for i in range(fake_np.shape[0]):
            pred_m = denormalize_depth(fake_np[i])
            m = compute_nyu_metrics(pred_m, gt_orig[i])
            for k in totals:
                totals[k] += m[k]
            count += 1

    return {k: v / max(count, 1) for k, v in totals.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Pix2Pix on NYU Depth v2")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "nyu_v2")
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "checkpoints" / "pix2pix_nyu_256"
    )
    parser.add_argument("--image-size", type=int, default=256, choices=[128, 256, 512])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--lr-decay-start", type=int, default=100)
    parser.add_argument("--lambda-l1", type=float, default=100.0)
    parser.add_argument(
        "--lambda-gan",
        type=float,
        default=1.0,
        help="Set to 0.0 for L1-only ablation (disables Discriminator)",
    )
    parser.add_argument("--gan-mode", type=str, default="vanilla", choices=["vanilla", "lsgan"])
    parser.add_argument("--norm", type=str, default="batch", choices=["batch", "instance"])
    parser.add_argument("--ngf", type=int, default=64)
    parser.add_argument("--ndf", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA mixed precision")
    parser.add_argument("--resume", type=Path, default=None, help="Path to checkpoint .pt")
    parser.add_argument(
        "--val-split-file",
        type=Path,
        default=None,
        help="Optional split file to validate on subset (e.g. data/splits/nyu_ablation_100.txt)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Optional cap on training steps per epoch (for fast smoke tests)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)
    use_gan = args.lambda_gan > 0.0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = args.output_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    # Save config for reproducibility
    cfg_dict = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    cfg_dict["device"] = str(device)
    cfg_dict["amp_enabled"] = use_amp
    (args.output_dir / "train_config.json").write_text(
        json.dumps(cfg_dict, indent=2), encoding="utf-8"
    )

    val_ids = None
    if args.val_split_file is not None and args.val_split_file.exists():
        val_ids = [
            line.strip()
            for line in args.val_split_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    train_dataset = NYUPix2PixDataset(
        split_dir=args.data_dir / "train",
        image_size=args.image_size,
        augment=True,
    )
    val_dataset = NYUPix2PixDataset(
        split_dir=args.data_dir / "test",
        image_size=args.image_size,
        augment=False,
        image_ids=val_ids,
    )

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        drop_last=len(train_dataset) >= args.batch_size,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
    )

    net_g = UNetGenerator(
        in_channels=3,
        out_channels=1,
        image_size=args.image_size,
        ngf=args.ngf,
        norm_type=args.norm,
    ).to(device)
    init_weights(net_g)

    net_d = PatchGANDiscriminator(
        in_channels=4, ndf=args.ndf, norm_type=args.norm
    ).to(device)
    init_weights(net_d)

    criterion_gan = GANLoss(args.gan_mode).to(device)
    criterion_l1 = nn.L1Loss()

    opt_g = torch.optim.Adam(net_g.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))
    opt_d = torch.optim.Adam(net_d.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))

    def _lr_lambda(epoch: int) -> float:
        if epoch < args.lr_decay_start or args.epochs <= args.lr_decay_start:
            return 1.0
        decay_epochs = max(args.epochs - args.lr_decay_start, 1)
        return max(0.0, 1.0 - float(epoch - args.lr_decay_start) / float(decay_epochs + 1))

    sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, lr_lambda=_lr_lambda)
    sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, lr_lambda=_lr_lambda)

    scaler_g = torch.amp.GradScaler(device.type, enabled=use_amp)
    scaler_d = torch.amp.GradScaler(device.type, enabled=use_amp)

    start_epoch = 1
    best_abs_rel = float("inf")

    if args.resume is not None and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        net_g.load_state_dict(ckpt["net_g"])
        if "net_d" in ckpt:
            net_d.load_state_dict(ckpt["net_d"])
        opt_g.load_state_dict(ckpt["opt_g"])
        if "opt_d" in ckpt:
            opt_d.load_state_dict(ckpt["opt_d"])
        if "sched_g" in ckpt:
            sched_g.load_state_dict(ckpt["sched_g"])
        if "sched_d" in ckpt:
            sched_d.load_state_dict(ckpt["sched_d"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_abs_rel = float(ckpt.get("best_abs_rel", float("inf")))
        print(f"[Resume] Loaded {args.resume} (starting at epoch {start_epoch})")

    history_path = args.output_dir / "history.csv"
    write_header = not history_path.exists()
    fieldnames = [
        "epoch",
        "lr",
        "loss_g",
        "loss_g_gan",
        "loss_g_l1",
        "loss_d",
        "val_abs_rel",
        "val_rmse",
        "val_delta1",
        "val_delta2",
        "val_delta3",
        "epoch_sec",
    ]
    if write_header:
        with history_path.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    print(
        f"[Pix2Pix] Device={device} | AMP={use_amp} | Size={args.image_size} | "
        f"Train={len(train_dataset)} | Val={len(val_dataset)} | "
        f"Mode={'cGAN+L1' if use_gan else 'L1-only'} (lambda_gan={args.lambda_gan}, lambda_l1={args.lambda_l1})"
    )

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        net_g.train()
        net_d.train()

        sum_g = sum_g_gan = sum_g_l1 = sum_d = 0.0
        steps = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for batch in pbar:
            rgb = batch["rgb"].to(device, non_blocking=True)
            real_depth = batch["depth"].to(device, non_blocking=True)

            # 1) Forward Generator
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                fake_depth = net_g(rgb)

            # 2) Update Discriminator (only if lambda_gan > 0)
            loss_d_val = 0.0
            if use_gan:
                for p in net_d.parameters():
                    p.requires_grad_(True)
                opt_d.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    pred_fake = net_d(rgb, fake_depth.detach())
                    loss_d_fake = criterion_gan(pred_fake, False)
                    pred_real = net_d(rgb, real_depth)
                    loss_d_real = criterion_gan(pred_real, True)
                    loss_d = 0.5 * (loss_d_fake + loss_d_real)
                scaler_d.scale(loss_d).backward()
                scaler_d.step(opt_d)
                scaler_d.update()
                loss_d_val = float(loss_d.item())

            # 3) Update Generator
            for p in net_d.parameters():
                p.requires_grad_(False)
            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                loss_g_l1 = criterion_l1(fake_depth, real_depth)
                if use_gan:
                    pred_fake_for_g = net_d(rgb, fake_depth)
                    loss_g_gan = criterion_gan(pred_fake_for_g, True)
                    loss_g = args.lambda_gan * loss_g_gan + args.lambda_l1 * loss_g_l1
                else:
                    loss_g_gan = torch.zeros((), device=device)
                    loss_g = args.lambda_l1 * loss_g_l1
            scaler_g.scale(loss_g).backward()
            scaler_g.step(opt_g)
            scaler_g.update()

            sum_g += float(loss_g.item())
            sum_g_gan += float(loss_g_gan.item())
            sum_g_l1 += float(loss_g_l1.item())
            sum_d += loss_d_val
            steps += 1
            pbar.set_postfix(
                G=f"{sum_g/steps:.3f}",
                L1=f"{sum_g_l1/steps:.4f}",
                D=f"{sum_d/steps:.3f}",
            )
            if args.max_steps > 0 and steps >= args.max_steps:
                break

        cur_lr = opt_g.param_groups[0]["lr"]
        sched_g.step()
        if use_gan:
            sched_d.step()

        avg_g = sum_g / max(steps, 1)
        avg_g_gan = sum_g_gan / max(steps, 1)
        avg_g_l1 = sum_g_l1 / max(steps, 1)
        avg_d = sum_d / max(steps, 1)

        val_metrics = {
            "abs_rel": float("nan"),
            "rmse": float("nan"),
            "delta1": float("nan"),
            "delta2": float("nan"),
            "delta3": float("nan"),
        }
        should_val = (epoch == 1) or (epoch % args.val_every == 0) or (epoch == args.epochs)
        if should_val:
            val_metrics = evaluate_validation(
                net_g,
                val_loader,
                device=device,
                use_amp=use_amp,
                sample_save_path=samples_dir / f"epoch_{epoch:03d}.png",
            )

        elapsed = time.perf_counter() - t0
        row = {
            "epoch": epoch,
            "lr": f"{cur_lr:.6g}",
            "loss_g": f"{avg_g:.5f}",
            "loss_g_gan": f"{avg_g_gan:.5f}",
            "loss_g_l1": f"{avg_g_l1:.5f}",
            "loss_d": f"{avg_d:.5f}",
            "val_abs_rel": f"{val_metrics['abs_rel']:.5f}" if should_val else "",
            "val_rmse": f"{val_metrics['rmse']:.5f}" if should_val else "",
            "val_delta1": f"{val_metrics['delta1']:.5f}" if should_val else "",
            "val_delta2": f"{val_metrics['delta2']:.5f}" if should_val else "",
            "val_delta3": f"{val_metrics['delta3']:.5f}" if should_val else "",
            "epoch_sec": f"{elapsed:.2f}",
        }
        with history_path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow(row)

        ckpt_payload = {
            "epoch": epoch,
            "image_size": args.image_size,
            "ngf": args.ngf,
            "ndf": args.ndf,
            "norm": args.norm,
            "lambda_l1": args.lambda_l1,
            "lambda_gan": args.lambda_gan,
            "max_depth": DEPTH_MAX_METERS,
            "best_abs_rel": best_abs_rel,
            "net_g": net_g.state_dict(),
            "net_d": net_d.state_dict(),
            "opt_g": opt_g.state_dict(),
            "opt_d": opt_d.state_dict(),
            "sched_g": sched_g.state_dict(),
            "sched_d": sched_d.state_dict(),
        }

        if should_val and val_metrics["abs_rel"] < best_abs_rel:
            best_abs_rel = val_metrics["abs_rel"]
            ckpt_payload["best_abs_rel"] = best_abs_rel
            torch.save(ckpt_payload, args.output_dir / "best.pt")

        torch.save(ckpt_payload, args.output_dir / "latest.pt")
        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save(ckpt_payload, args.output_dir / f"epoch_{epoch:03d}.pt")

        msg = (
            f"Epoch {epoch:03d}/{args.epochs} ({elapsed:.1f}s) | "
            f"G={avg_g:.4f} (GAN={avg_g_gan:.4f}, L1={avg_g_l1:.4f}) | D={avg_d:.4f}"
        )
        if should_val:
            msg += (
                f" | Val AbsRel={val_metrics['abs_rel']:.4f}, "
                f"RMSE={val_metrics['rmse']:.4f}, d1={val_metrics['delta1']:.4f} "
                f"(best={best_abs_rel:.4f})"
            )
        print(msg)


if __name__ == "__main__":
    main()
