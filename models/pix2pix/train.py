"""Train Pix2Pix (Conditional GAN) with Hydra configs, W&B + TensorBoard, and PyTorch Profiler.

MLOps capabilities integrated from course modules:
- Module 2.3: Hydra + OmegaConf hierarchical YAML configuration & experiment presets
- Module 2.1: Full determinism (seed + internal 715/80 train/val split keeping 654 test untouched)
- Module 3.1: Structured Python logging, Weights & Biases (with TensorBoard fallback),
  and PyTorch Profiler trace export (`profiler.enabled=true`)

Examples:
    # Default cGAN + L1 (256x256, 200 epochs)
    python models/pix2pix/train.py

    # Ablation: L1-only
    python models/pix2pix/train.py experiment=l1_only

    # Ablation: 512x512 resolution
    python models/pix2pix/train.py experiment=cgan_l1_512

    # Profile DataLoader + GPU bottlenecks for 10 steps
    python models/pix2pix/train.py profiler.enabled=true training.epochs=1 training.max_steps=10
"""

from __future__ import annotations

import csv
import logging
import os
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import cv2
import hydra
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.pix2pix.dataset import (  # noqa: E402
    DEPTH_MAX_METERS,
    NYUPix2PixDataset,
    denormalize_depth,
)
from models.pix2pix.networks import (  # noqa: E402
    GANLoss,
    PatchGANDiscriminator,
    UNetGenerator,
    init_weights,
)

logger = logging.getLogger("pix2pix.train")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_path(path_str: str | Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def read_split_ids(split_file: str | Path | None) -> list[str] | None:
    if not split_file:
        return None
    path = resolve_path(split_file)
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def compute_nyu_metrics(pred_m: np.ndarray, gt_m: np.ndarray) -> dict[str, float]:
    """Compute AbsRel, RMSE, delta1-3 on NYU Depth v2 with Eigen crop & valid mask."""
    h, w = gt_m.shape
    if pred_m.shape != gt_m.shape:
        pred_m = cv2.resize(pred_m, (w, h), interpolation=cv2.INTER_LINEAR)

    crop_mask = np.zeros((h, w), dtype=bool)
    crop_mask[45:471, 41:601] = True
    valid_mask = crop_mask & (gt_m > 0.001) & (gt_m <= 10.0) & np.isfinite(gt_m)

    gt = gt_m[valid_mask].astype(np.float64)
    pred = np.clip(pred_m[valid_mask].astype(np.float64), 0.001, 10.0)

    abs_rel = float(np.mean(np.abs(gt - pred) / gt))
    rmse = float(np.sqrt(np.mean((gt - pred) ** 2)))
    thresh = np.maximum(pred / gt, gt / pred)
    return {
        "abs_rel": abs_rel,
        "rmse": rmse,
        "delta1": float(np.mean(thresh < 1.25)),
        "delta2": float(np.mean(thresh < 1.25**2)),
        "delta3": float(np.mean(thresh < 1.25**3)),
    }


def save_sample_grid(
    rgb_batch: torch.Tensor,
    gt_batch: torch.Tensor,
    pred_batch: torch.Tensor,
    save_path: Path,
    max_samples: int = 4,
) -> Path:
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
    return save_path


class ExperimentTracker:
    """Unified Weights & Biases + TensorBoard tracker with graceful offline fallback."""

    def __init__(self, cfg: DictConfig) -> None:
        self.wb_run = None
        self.tb_writer = None

        if cfg.tracking.tensorboard.enabled:
            try:
                from torch.utils.tensorboard import SummaryWriter

                tb_dir = resolve_path(cfg.tracking.tensorboard.log_dir)
                tb_dir.mkdir(parents=True, exist_ok=True)
                self.tb_writer = SummaryWriter(log_dir=str(tb_dir))
                logger.info("TensorBoard logging enabled -> %s", tb_dir)
            except Exception as exc:
                logger.warning("TensorBoard unavailable (%s); continuing without it.", exc)

        if cfg.tracking.wandb.enabled and cfg.tracking.wandb.mode != "disabled":
            try:
                import wandb

                mode = str(cfg.tracking.wandb.mode)
                if mode == "online" and not os.environ.get("WANDB_API_KEY"):
                    # Check if user already logged in via ~/.netrc; else avoid interactive hang
                    netrc_path = Path.home() / ("_netrc" if os.name == "nt" else ".netrc")
                    has_netrc = netrc_path.exists() and "api.wandb.ai" in netrc_path.read_text(
                        encoding="utf-8", errors="ignore"
                    )
                    if not has_netrc:
                        logger.warning(
                            "WANDB_API_KEY not found -> falling back to W&B offline mode "
                            "(run `wandb login` or set WANDB_API_KEY to sync online)."
                        )
                        mode = "offline"

                self.wb_run = wandb.init(
                    project=cfg.tracking.wandb.project,
                    entity=cfg.tracking.wandb.entity,
                    name=cfg.run_name,
                    tags=list(cfg.tracking.wandb.tags),
                    mode=mode,
                    config=OmegaConf.to_container(cfg, resolve=True),
                    reinit="finish_previous",
                )
                logger.info(
                    "W&B initialized (mode=%s, project=%s)", mode, cfg.tracking.wandb.project
                )
            except Exception as exc:
                logger.warning("W&B init failed (%s); continuing with TensorBoard/CSV.", exc)

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        clean = {k: float(v) for k, v in metrics.items() if np.isfinite(v)}
        if self.tb_writer is not None:
            for k, v in clean.items():
                self.tb_writer.add_scalar(k, v, global_step=step)
        if self.wb_run is not None:
            self.wb_run.log(clean, step=step)

    def log_image(self, tag: str, image_path: Path, step: int) -> None:
        if not image_path.exists():
            return
        if self.tb_writer is not None:
            img = plt.imread(str(image_path))[:, :, :3]
            self.tb_writer.add_image(tag, img.transpose(2, 0, 1), global_step=step)
        if self.wb_run is not None:
            import wandb

            self.wb_run.log({tag: wandb.Image(str(image_path))}, step=step)

    def close(self) -> None:
        if self.tb_writer is not None:
            self.tb_writer.flush()
            self.tb_writer.close()
        if self.wb_run is not None:
            self.wb_run.finish()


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

        fake_np = fake_depth.float().cpu().numpy()[:, 0]
        gt_orig = batch["depth_gt_orig"].numpy()
        for i in range(fake_np.shape[0]):
            pred_m = denormalize_depth(fake_np[i])
            m = compute_nyu_metrics(pred_m, gt_orig[i])
            for k in totals:
                totals[k] += m[k]
            count += 1

    return {k: v / max(count, 1) for k, v in totals.items()}


def run_training(cfg: DictConfig) -> Path:
    """Core training entry point (callable from Hydra CLI or tests)."""
    set_seed(int(cfg.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and bool(cfg.training.amp)
    lambda_gan = float(cfg.experiment.lambda_gan)
    lambda_l1 = float(cfg.experiment.lambda_l1)
    use_gan = lambda_gan > 0.0

    output_dir = resolve_path(cfg.output_dir)
    samples_dir = output_dir / "samples"
    output_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    # Save exact resolved Hydra YAML config for full reproducibility
    (output_dir / "train_config.yaml").write_text(
        OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8"
    )

    data_dir = resolve_path(cfg.data.data_dir)
    train_ids = read_split_ids(cfg.data.train_split_file)
    val_ids = read_split_ids(cfg.data.val_split_file)
    val_subdir = "train" if bool(cfg.data.val_in_train_dir) else "test"

    if train_ids and val_ids and bool(cfg.data.val_in_train_dir):
        overlap = set(train_ids) & set(val_ids)
        assert not overlap, f"Train/Val leakage detected ({len(overlap)} overlapping IDs)!"

    train_dataset = NYUPix2PixDataset(
        split_dir=data_dir / "train",
        image_size=int(cfg.model.image_size),
        augment=True,
        image_ids=train_ids,
        max_depth=float(cfg.data.max_depth),
        brightness_jitter=float(cfg.data.brightness_jitter),
        contrast_jitter=float(cfg.data.contrast_jitter),
    )
    val_dataset = NYUPix2PixDataset(
        split_dir=data_dir / val_subdir,
        image_size=int(cfg.model.image_size),
        augment=False,
        image_ids=val_ids,
        max_depth=float(cfg.data.max_depth),
    )

    pin_mem = device.type == "cuda"
    batch_size = int(cfg.training.batch_size)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(cfg.training.num_workers),
        pin_memory=pin_mem,
        drop_last=len(train_dataset) >= batch_size,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(cfg.training.num_workers),
        pin_memory=pin_mem,
    )

    net_g = UNetGenerator(
        in_channels=int(cfg.model.in_channels),
        out_channels=int(cfg.model.out_channels),
        image_size=int(cfg.model.image_size),
        ngf=int(cfg.model.ngf),
        norm_type=str(cfg.model.norm),
    ).to(device)
    init_weights(net_g)

    net_d = PatchGANDiscriminator(
        in_channels=int(cfg.model.in_channels) + int(cfg.model.out_channels),
        ndf=int(cfg.model.ndf),
        norm_type=str(cfg.model.norm),
    ).to(device)
    init_weights(net_d)

    criterion_gan = GANLoss(str(cfg.model.gan_mode)).to(device)
    criterion_l1 = nn.L1Loss()

    lr = float(cfg.training.lr)
    betas = (float(cfg.training.beta1), float(cfg.training.beta2))
    opt_g = torch.optim.Adam(net_g.parameters(), lr=lr, betas=betas)
    opt_d = torch.optim.Adam(net_d.parameters(), lr=lr, betas=betas)

    epochs = int(cfg.training.epochs)
    lr_decay_start = int(cfg.training.lr_decay_start)

    def _lr_lambda(epoch: int) -> float:
        if epoch < lr_decay_start or epochs <= lr_decay_start:
            return 1.0
        decay_epochs = max(epochs - lr_decay_start, 1)
        return max(0.0, 1.0 - float(epoch - lr_decay_start) / float(decay_epochs + 1))

    sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, lr_lambda=_lr_lambda)
    sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, lr_lambda=_lr_lambda)

    scaler_g = torch.amp.GradScaler(device.type, enabled=use_amp)
    scaler_d = torch.amp.GradScaler(device.type, enabled=use_amp)

    start_epoch = 1
    best_abs_rel = float("inf")

    if cfg.resume:
        resume_path = resolve_path(cfg.resume)
        if resume_path.exists():
            ckpt = torch.load(resume_path, map_location=device, weights_only=False)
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
            logger.info("Resumed from %s (starting epoch %d)", resume_path, start_epoch)

    history_path = output_dir / "history.csv"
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
    if not history_path.exists():
        with history_path.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    tracker = ExperimentTracker(cfg)

    logger.info(
        "[Pix2Pix] Run=%s | Device=%s | AMP=%s | Size=%d | Train=%d | Val=%d (%s) | "
        "Mode=%s (lambda_gan=%.1f, lambda_l1=%.1f)",
        cfg.run_name,
        device,
        use_amp,
        int(cfg.model.image_size),
        len(train_dataset),
        len(val_dataset),
        val_subdir,
        "cGAN+L1" if use_gan else "L1-only",
        lambda_gan,
        lambda_l1,
    )

    profiler_enabled = bool(cfg.profiler.enabled)
    profiler_ctx = nullcontext()
    if profiler_enabled:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        prof_dir = resolve_path(cfg.profiler.log_dir)
        prof_dir.mkdir(parents=True, exist_ok=True)
        profiler_ctx = torch.profiler.profile(
            activities=activities,
            schedule=torch.profiler.schedule(
                wait=int(cfg.profiler.wait_steps),
                warmup=int(cfg.profiler.warmup_steps),
                active=int(cfg.profiler.active_steps),
                repeat=1,
            ),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(str(prof_dir)),
            record_shapes=True,
            profile_memory=True,
        )
        logger.info("PyTorch Profiler enabled -> %s", prof_dir)

    try:
        with profiler_ctx as prof:
            for epoch in range(start_epoch, epochs + 1):
                t0 = time.perf_counter()
                net_g.train()
                net_d.train()

                sum_g = sum_g_gan = sum_g_l1 = sum_d = 0.0
                steps = 0

                pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
                for batch in pbar:
                    rgb = batch["rgb"].to(device, non_blocking=True)
                    real_depth = batch["depth"].to(device, non_blocking=True)

                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        fake_depth = net_g(rgb)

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

                    for p in net_d.parameters():
                        p.requires_grad_(False)
                    opt_g.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        loss_g_l1 = criterion_l1(fake_depth, real_depth)
                        if use_gan:
                            pred_fake_for_g = net_d(rgb, fake_depth)
                            loss_g_gan = criterion_gan(pred_fake_for_g, True)
                            loss_g = lambda_gan * loss_g_gan + lambda_l1 * loss_g_l1
                        else:
                            loss_g_gan = torch.zeros((), device=device)
                            loss_g = lambda_l1 * loss_g_l1
                    scaler_g.scale(loss_g).backward()
                    scaler_g.step(opt_g)
                    scaler_g.update()

                    if prof is not None:
                        prof.step()

                    sum_g += float(loss_g.item())
                    sum_g_gan += float(loss_g_gan.item())
                    sum_g_l1 += float(loss_g_l1.item())
                    sum_d += loss_d_val
                    steps += 1
                    pbar.set_postfix(
                        G=f"{sum_g / steps:.3f}",
                        L1=f"{sum_g_l1 / steps:.4f}",
                        D=f"{sum_d / steps:.3f}",
                    )
                    if int(cfg.training.max_steps) > 0 and steps >= int(cfg.training.max_steps):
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
                val_every = int(cfg.training.val_every)
                should_val = (epoch == 1) or (epoch % val_every == 0) or (epoch == epochs)
                sample_path = samples_dir / f"epoch_{epoch:03d}.png"
                if should_val:
                    val_metrics = evaluate_validation(
                        net_g,
                        val_loader,
                        device=device,
                        use_amp=use_amp,
                        sample_save_path=sample_path,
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

                log_payload = {
                    "train/loss_g": avg_g,
                    "train/loss_g_gan": avg_g_gan,
                    "train/loss_g_l1": avg_g_l1,
                    "train/loss_d": avg_d,
                    "train/lr": cur_lr,
                    "perf/epoch_sec": elapsed,
                }
                if should_val:
                    log_payload.update(
                        {
                            "val/abs_rel": val_metrics["abs_rel"],
                            "val/rmse": val_metrics["rmse"],
                            "val/delta1": val_metrics["delta1"],
                            "val/delta2": val_metrics["delta2"],
                            "val/delta3": val_metrics["delta3"],
                        }
                    )
                    tracker.log_image("val/samples", sample_path, step=epoch)
                tracker.log_metrics(log_payload, step=epoch)

                ckpt_payload = {
                    "epoch": epoch,
                    "image_size": int(cfg.model.image_size),
                    "ngf": int(cfg.model.ngf),
                    "ndf": int(cfg.model.ndf),
                    "norm": str(cfg.model.norm),
                    "lambda_l1": lambda_l1,
                    "lambda_gan": lambda_gan,
                    "max_depth": float(cfg.data.max_depth),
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
                    torch.save(ckpt_payload, output_dir / "best.pt")

                torch.save(ckpt_payload, output_dir / "latest.pt")
                if epoch % int(cfg.training.save_every) == 0 or epoch == epochs:
                    torch.save(ckpt_payload, output_dir / f"epoch_{epoch:03d}.pt")

                msg = (
                    f"Epoch {epoch:03d}/{epochs} ({elapsed:.1f}s) | "
                    f"G={avg_g:.4f} (GAN={avg_g_gan:.4f}, L1={avg_g_l1:.4f}) | D={avg_d:.4f}"
                )
                if should_val:
                    msg += (
                        f" | Val({val_subdir}) AbsRel={val_metrics['abs_rel']:.4f}, "
                        f"RMSE={val_metrics['rmse']:.4f}, d1={val_metrics['delta1']:.4f} "
                        f"(best={best_abs_rel:.4f})"
                    )
                logger.info(msg)

            if prof is not None:
                sort_key = "cuda_time_total" if device.type == "cuda" else "cpu_time_total"
                logger.info(
                    "PyTorch Profiler Top-10 Ops (%s):\n%s",
                    sort_key,
                    prof.key_averages().table(sort_by=sort_key, row_limit=10),
                )
    finally:
        tracker.close()

    return output_dir / "best.pt"


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    run_training(cfg)


if __name__ == "__main__":
    main()
