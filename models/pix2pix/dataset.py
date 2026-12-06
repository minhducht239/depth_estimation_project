"""Dataset and preprocessing utilities for Pix2Pix depth estimation.

Follows Section 3.1 of the implementation plan:
- RGB normalized to [-1, 1]
- Depth linearly normalized on fixed Kinect range [0, 10.0m] -> [-1, 1]:
    d_norm = 2 * clip(d, 0, 10) / 10 - 1
- Augmentation (train only):
    * Random horizontal flip applied identically to RGB and Depth
    * Mild brightness/contrast jitter applied ONLY to RGB
    * No perspective-distorting crops or rotations
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

DEPTH_MAX_METERS: float = 10.0
IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def normalize_depth(depth_m: np.ndarray, max_depth: float = DEPTH_MAX_METERS) -> np.ndarray:
    """Map depth in meters [0, max_depth] -> [-1, 1]."""
    clipped = np.clip(depth_m.astype(np.float32), 0.0, max_depth)
    return (2.0 * clipped / max_depth) - 1.0


def denormalize_depth(depth_norm: np.ndarray, max_depth: float = DEPTH_MAX_METERS) -> np.ndarray:
    """Map normalized depth [-1, 1] -> meters [0, max_depth]."""
    return np.clip((depth_norm.astype(np.float32) + 1.0) * 0.5 * max_depth, 0.0, max_depth)


def rgb_pil_to_tensor(img: Image.Image, image_size: int) -> torch.Tensor:
    """Resize RGB PIL image to (image_size, image_size) and normalize to [-1, 1]."""
    if img.size != (image_size, image_size):
        img = img.resize((image_size, image_size), resample=Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0  # (H, W, 3) in [-1, 1]
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


class NYUPix2PixDataset(Dataset):
    """Paired RGB (.png) + Depth (.npy, float32 meters) dataset for NYU Depth v2."""

    def __init__(
        self,
        split_dir: str | Path,
        image_size: int = 256,
        augment: bool = False,
        image_ids: Sequence[str] | None = None,
        max_depth: float = DEPTH_MAX_METERS,
        brightness_jitter: float = 0.15,
        contrast_jitter: float = 0.15,
    ) -> None:
        super().__init__()
        self.split_dir = Path(split_dir)
        self.image_size = image_size
        self.augment = augment
        self.max_depth = max_depth
        self.brightness_jitter = brightness_jitter
        self.contrast_jitter = contrast_jitter

        if image_ids is not None:
            self.ids = [str(i).strip() for i in image_ids if str(i).strip()]
        else:
            self.ids = sorted(p.stem for p in self.split_dir.glob("*.png"))

        if not self.ids:
            raise FileNotFoundError(f"No .png images found in {self.split_dir}")

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> dict:
        img_id = self.ids[index]
        rgb_path = self.split_dir / f"{img_id}.png"
        depth_path = self.split_dir / f"{img_id}.npy"

        rgb = Image.open(rgb_path).convert("RGB")
        depth = np.load(depth_path).astype(np.float32)  # (H, W), meters
        orig_h, orig_w = depth.shape[:2]

        # Synchronized horizontal flip for both RGB and Depth
        if self.augment and random.random() < 0.5:
            rgb = rgb.transpose(Image.FLIP_LEFT_RIGHT)
            depth = np.ascontiguousarray(depth[:, ::-1])

        # Photometric jitter ONLY on RGB
        if self.augment:
            if self.brightness_jitter > 0:
                b_factor = random.uniform(
                    1.0 - self.brightness_jitter, 1.0 + self.brightness_jitter
                )
                rgb = ImageEnhance.Brightness(rgb).enhance(b_factor)
            if self.contrast_jitter > 0:
                c_factor = random.uniform(
                    1.0 - self.contrast_jitter, 1.0 + self.contrast_jitter
                )
                rgb = ImageEnhance.Contrast(rgb).enhance(c_factor)

        rgb_tensor = rgb_pil_to_tensor(rgb, self.image_size)

        depth_resized = cv2.resize(
            depth,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_LINEAR,
        )
        depth_norm = normalize_depth(depth_resized, self.max_depth)
        depth_tensor = torch.from_numpy(depth_norm[None, :, :].copy())  # (1, H, W)

        return {
            "id": img_id,
            "rgb": rgb_tensor,
            "depth": depth_tensor,
            "depth_gt_orig": torch.from_numpy(depth.copy()),
            "orig_h": orig_h,
            "orig_w": orig_w,
        }


class InferenceImageDataset(Dataset):
    """Loads RGB images from NYU, KITTI, or real_photos for standardized inference."""

    def __init__(
        self,
        image_dir: str | Path,
        split_file: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.image_dir = Path(image_dir)
        self.samples: list[tuple[str, Path]] = []

        if split_file is not None:
            ids = [
                line.strip()
                for line in Path(split_file).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for img_id in ids:
                found = self._find_image(img_id)
                if found is None:
                    raise FileNotFoundError(
                        f"Image id '{img_id}' not found in {self.image_dir}"
                    )
                self.samples.append((img_id, found))
        else:
            for p in sorted(self.image_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS:
                    self.samples.append((p.stem, p))

        if not self.samples:
            raise FileNotFoundError(f"No images found in {self.image_dir}")

    def _find_image(self, img_id: str) -> Path | None:
        for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"):
            candidate = self.image_dir / f"{img_id}{ext}"
            if candidate.exists():
                return candidate
        return None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[str, Image.Image]:
        img_id, path = self.samples[index]
        return img_id, Image.open(path).convert("RGB")
