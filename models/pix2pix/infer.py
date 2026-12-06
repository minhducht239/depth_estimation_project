"""Standardized Pix2Pix inference adhering to the Group 2 Data Contract (Section 1.2).

Exports:
- preds/<config_tag>/<split>/<image_id>.npy  (np.float32, resized to exact original HxW, meters)
- preds/<config_tag>/perf.json               (latency, peak VRAM, metadata, output_space="metric_depth")

Supports aspect-ratio-preserving horizontal sliding-window inference for wide images
such as KITTI (1242x375) so wide scenes are NOT squashed into squares (Section 2.2.4).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.pix2pix.dataset import (  # noqa: E402
    DEPTH_MAX_METERS,
    InferenceImageDataset,
    denormalize_depth,
    rgb_pil_to_tensor,
)
from models.pix2pix.networks import UNetGenerator  # noqa: E402


def _make_horizontal_blend_weight(width: int) -> np.ndarray:
    """Smooth raised-cosine horizontal weight to blend overlapping sliding windows."""
    x = np.linspace(0.0, np.pi, width, dtype=np.float32)
    w = 0.5 - 0.5 * np.cos(2.0 * x)  # 0 at borders -> 1 at center -> 0 at borders
    return np.maximum(w, 0.05)


@torch.no_grad()
def predict_single_image(
    net_g: torch.nn.Module,
    rgb_pil: Image.Image,
    image_size: int,
    device: torch.device,
    use_amp: bool,
    max_depth: float = DEPTH_MAX_METERS,
    wide_mode: str = "sliding",
    wide_aspect_threshold: float = 1.8,
) -> np.ndarray:
    """Predict metric depth (float32, exact original HxW) for one RGB PIL image."""
    orig_w, orig_h = rgb_pil.size
    aspect = orig_w / max(orig_h, 1)

    if wide_mode == "sliding" and aspect > wide_aspect_threshold:
        # Preserve aspect ratio: slide square HxH crops horizontally across W
        crop_size = orig_h
        n_windows = max(2, int(np.ceil(orig_w / (crop_size * 0.5))))
        starts = np.linspace(0, orig_w - crop_size, n_windows).round().astype(int)
        starts = np.unique(starts)

        acc_depth = np.zeros((orig_h, orig_w), dtype=np.float32)
        acc_weight = np.zeros((orig_h, orig_w), dtype=np.float32)
        blend_1d = _make_horizontal_blend_weight(crop_size)[None, :]  # (1, H)

        crops = []
        for x0 in starts:
            crop = rgb_pil.crop((int(x0), 0, int(x0 + crop_size), orig_h))
            crops.append(rgb_pil_to_tensor(crop, image_size))
        batch = torch.stack(crops, dim=0).to(device)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            preds = net_g(batch)
        preds_np = preds.float().cpu().numpy()[:, 0]  # (K, S, S)

        for idx, x0 in enumerate(starts):
            patch_m = denormalize_depth(preds_np[idx], max_depth=max_depth)
            patch_resized = cv2.resize(
                patch_m, (crop_size, orig_h), interpolation=cv2.INTER_LINEAR
            )
            acc_depth[:, x0 : x0 + crop_size] += patch_resized * blend_1d
            acc_weight[:, x0 : x0 + crop_size] += blend_1d

        return (acc_depth / np.maximum(acc_weight, 1e-6)).astype(np.float32)

    # Standard square resize -> infer -> resize back to exact (H, W)
    tensor = rgb_pil_to_tensor(rgb_pil, image_size).unsqueeze(0).to(device)
    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
        pred = net_g(tensor)
    pred_m = denormalize_depth(pred[0, 0].float().cpu().numpy(), max_depth=max_depth)
    if pred_m.shape != (orig_h, orig_w):
        pred_m = cv2.resize(pred_m, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return pred_m.astype(np.float32)


def resolve_split_source(data_root: Path, split_name: str) -> tuple[Path, Path | None, str]:
    """Map split alias to (image_dir, optional_split_file, output_subdir)."""
    splits_dir = data_root / "splits"
    if split_name == "nyu_test":
        return data_root / "nyu_v2" / "test", splits_dir / "nyu_test.txt", "nyu_test"
    if split_name == "nyu_ablation_100":
        return data_root / "nyu_v2" / "test", splits_dir / "nyu_ablation_100.txt", "nyu_test"
    if split_name == "nyu_sample_5":
        return data_root / "nyu_v2" / "test", splits_dir / "nyu_sample_5.txt", "nyu_test"
    if split_name == "kitti_test":
        return data_root / "kitti_eigen_test" / "rgb", splits_dir / "kitti_test.txt", "kitti_test"
    if split_name == "real_photos":
        return data_root / "real_photos", None, "real_photos"
    raise ValueError(
        f"Unknown split '{split_name}'. Choose from: nyu_test, nyu_ablation_100, nyu_sample_5, kitti_test, real_photos"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Pix2Pix standardized inference")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to best.pt / latest.pt")
    parser.add_argument("--config-tag", type=str, default="pix2pix_nyu_256")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--preds-root", type=Path, default=PROJECT_ROOT / "preds")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["nyu_test"],
        help="Splits to run: nyu_test nyu_ablation_100 nyu_sample_5 kitti_test real_photos",
    )
    parser.add_argument(
        "--wide-mode",
        type=str,
        default="sliding",
        choices=["sliding", "resize"],
        help="How to handle wide aspect-ratio images like KITTI (1242x375)",
    )
    parser.add_argument("--fp16", action="store_true", help="Use fp16 autocast on CUDA")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0, help="Optional max images per split")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and args.fp16
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    image_size = int(ckpt.get("image_size", 256))
    ngf = int(ckpt.get("ngf", 64))
    norm = str(ckpt.get("norm", "batch"))
    max_depth = float(ckpt.get("max_depth", DEPTH_MAX_METERS))

    net_g = UNetGenerator(
        in_channels=3,
        out_channels=1,
        image_size=image_size,
        ngf=ngf,
        norm_type=norm,
    ).to(device)
    net_g.load_state_dict(ckpt["net_g"])
    net_g.eval()

    out_root = args.preds_root / args.config_tag
    out_root.mkdir(parents=True, exist_ok=True)

    # Warmup for accurate latency & VRAM measurement
    dummy = torch.zeros(1, 3, image_size, image_size, device=device)
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
        _ = net_g(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    latencies: list[float] = []
    split_counts: dict[str, int] = {}

    for split_name in args.splits:
        image_dir, split_file, out_subdir = resolve_split_source(args.data_root, split_name)
        if not image_dir.exists():
            print(f"[Skip] Directory not found for {split_name}: {image_dir}")
            continue
        try:
            ds = InferenceImageDataset(image_dir=image_dir, split_file=split_file)
        except FileNotFoundError as exc:
            print(f"[Skip] {split_name}: {exc}")
            continue

        save_dir = out_root / out_subdir
        save_dir.mkdir(parents=True, exist_ok=True)

        total = len(ds) if args.limit <= 0 else min(len(ds), args.limit)
        for idx in tqdm(range(total), desc=f"Infer {split_name}"):
            img_id, rgb_pil = ds[idx]
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred_m = predict_single_image(
                net_g=net_g,
                rgb_pil=rgb_pil,
                image_size=image_size,
                device=device,
                use_amp=use_amp,
                max_depth=max_depth,
                wide_mode=args.wide_mode,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies.append(time.perf_counter() - t0)
            np.save(save_dir / f"{img_id}.npy", pred_m)

        split_counts[split_name] = total

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024**2)) if device.type == "cuda" else 0.0
    )
    perf = {
        "model_name": "pix2pix",
        "config_tag": args.config_tag,
        "output_space": "metric_depth",
        "gpu_name": gpu_name,
        "precision": "fp16" if use_amp else "fp32",
        "steps": 1,
        "ensemble": 1,
        "seed": args.seed,
        "image_size": image_size,
        "wide_mode": args.wide_mode,
        "checkpoint": str(args.checkpoint),
        "epoch": int(ckpt.get("epoch", -1)),
        "lambda_gan": float(ckpt.get("lambda_gan", 1.0)),
        "lambda_l1": float(ckpt.get("lambda_l1", 100.0)),
        "latency_mean_sec": round(float(np.mean(latencies)) if latencies else 0.0, 5),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "num_images": split_counts,
    }
    perf_path = out_root / "perf.json"
    perf_path.write_text(json.dumps(perf, indent=2), encoding="utf-8")
    print(f"[Done] Saved predictions & {perf_path}")
    print(json.dumps(perf, indent=2))


if __name__ == "__main__":
    main()
