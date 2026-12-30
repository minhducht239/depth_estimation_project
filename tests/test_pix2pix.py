"""Unit tests for Pix2Pix networks, dataset, inference, and Hydra training loop."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from PIL import Image

from models.pix2pix.dataset import (
    NYUPix2PixDataset,
    denormalize_depth,
    normalize_depth,
)
from models.pix2pix.infer import predict_single_image
from models.pix2pix.networks import (
    GANLoss,
    PatchGANDiscriminator,
    UNetGenerator,
    init_weights,
)
from models.pix2pix.train import run_training


@pytest.mark.parametrize("image_size,patch_dim", [(128, 14), (256, 30), (512, 62)])
def test_unet_and_patchgan_shapes(image_size: int, patch_dim: int) -> None:
    net_g = UNetGenerator(image_size=image_size)
    net_d = PatchGANDiscriminator()
    init_weights(net_g)
    init_weights(net_d)

    x = torch.randn(2, 3, image_size, image_size)
    y = net_g(x)
    assert y.shape == (2, 1, image_size, image_size)
    assert float(y.min()) >= -1.0 and float(y.max()) <= 1.0

    logits = net_d(x, y)
    assert logits.shape == (2, 1, patch_dim, patch_dim)


def test_unet_invalid_size_raises() -> None:
    with pytest.raises(ValueError):
        UNetGenerator(image_size=300)


@pytest.mark.parametrize("gan_mode", ["vanilla", "lsgan"])
def test_gan_loss_modes(gan_mode: str) -> None:
    loss_fn = GANLoss(gan_mode)
    pred = torch.randn(2, 1, 8, 8)
    loss_real = loss_fn(pred, True)
    loss_fake = loss_fn(pred, False)
    assert torch.isfinite(loss_real) and torch.isfinite(loss_fake)


def test_depth_normalization_roundtrip_and_clipping() -> None:
    arr = np.array([-2.0, 0.0, 2.5, 5.0, 10.0, 15.0], dtype=np.float32)
    norm = normalize_depth(arr, max_depth=10.0)
    assert float(norm.min()) >= -1.0 and float(norm.max()) <= 1.0
    recovered = denormalize_depth(norm, max_depth=10.0)
    expected = np.array([0.0, 0.0, 2.5, 5.0, 10.0, 10.0], dtype=np.float32)
    assert np.allclose(recovered, expected, atol=1e-5)


def _create_synthetic_nyu(root: Path, n_samples: int = 4) -> Path:
    train_dir = root / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for i in range(n_samples):
        img = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
        depth = rng.uniform(1.0, 8.0, size=(480, 640)).astype(np.float32)
        Image.fromarray(img).save(train_dir / f"{i:05d}.png")
        np.save(train_dir / f"{i:05d}.npy", depth)
    return root


def test_nyu_dataset_and_augmentation(tmp_path: Path) -> None:
    nyu_root = _create_synthetic_nyu(tmp_path / "nyu_v2", n_samples=2)
    ds = NYUPix2PixDataset(nyu_root / "train", image_size=128, augment=True)
    assert len(ds) == 2
    sample = ds[0]
    assert sample["rgb"].shape == (3, 128, 128)
    assert sample["depth"].shape == (1, 128, 128)
    assert sample["depth_gt_orig"].shape == (480, 640)


def test_predict_single_image_standard_and_wide_sliding() -> None:
    net_g = UNetGenerator(image_size=128).eval()
    device = torch.device("cpu")

    # Standard 480x640 indoor image
    indoor = Image.fromarray(np.zeros((480, 640, 3), dtype=np.uint8))
    pred_in = predict_single_image(net_g, indoor, 128, device, use_amp=False, wide_mode="sliding")
    assert pred_in.shape == (480, 640) and pred_in.dtype == np.float32

    # Wide KITTI-like 375x1242 image triggers sliding window without squashing
    wide = Image.fromarray(np.zeros((375, 1242, 3), dtype=np.uint8))
    pred_wide = predict_single_image(net_g, wide, 128, device, use_amp=False, wide_mode="sliding")
    assert pred_wide.shape == (375, 1242) and pred_wide.dtype == np.float32
    assert np.all(np.isfinite(pred_wide))


def test_hydra_training_smoke_cgan_and_l1only(tmp_path: Path) -> None:
    nyu_root = _create_synthetic_nyu(tmp_path / "nyu_v2", n_samples=4)
    train_split = tmp_path / "train.txt"
    val_split = tmp_path / "val.txt"
    train_split.write_text("00000\n00001\n", encoding="utf-8")
    val_split.write_text("00002\n00003\n", encoding="utf-8")

    for mode_name, lambda_gan in [("cgan", 1.0), ("l1only", 0.0)]:
        out_dir = tmp_path / f"ckpt_{mode_name}"
        cfg = OmegaConf.create(
            {
                "seed": 42,
                "run_name": f"smoke_{mode_name}",
                "output_dir": str(out_dir),
                "resume": None,
                "data": {
                    "data_dir": str(nyu_root),
                    "train_split_file": str(train_split),
                    "val_split_file": str(val_split),
                    "val_in_train_dir": True,
                    "max_depth": 10.0,
                    "brightness_jitter": 0.1,
                    "contrast_jitter": 0.1,
                },
                "model": {
                    "image_size": 128,
                    "in_channels": 3,
                    "out_channels": 1,
                    "ngf": 16,
                    "ndf": 16,
                    "norm": "batch",
                    "gan_mode": "vanilla",
                },
                "training": {
                    "epochs": 1,
                    "batch_size": 2,
                    "num_workers": 0,
                    "lr": 2e-4,
                    "beta1": 0.5,
                    "beta2": 0.999,
                    "lr_decay_start": 10,
                    "val_every": 1,
                    "save_every": 1,
                    "amp": False,
                    "max_steps": 1,
                },
                "experiment": {
                    "name": f"smoke_{mode_name}",
                    "lambda_gan": lambda_gan,
                    "lambda_l1": 100.0,
                },
                "tracking": {
                    "wandb": {
                        "enabled": False,
                        "project": "test",
                        "entity": None,
                        "mode": "disabled",
                        "tags": [],
                    },
                    "tensorboard": {"enabled": False, "log_dir": str(tmp_path / "tb")},
                },
                "profiler": {
                    "enabled": False,
                    "wait_steps": 0,
                    "warmup_steps": 0,
                    "active_steps": 1,
                    "log_dir": str(tmp_path / "prof"),
                },
            }
        )
        best_ckpt = run_training(cfg)
        assert best_ckpt.exists()
        assert (out_dir / "history.csv").exists()
        assert (out_dir / "train_config.yaml").exists()
        assert (out_dir / "samples" / "epoch_001.png").exists()
