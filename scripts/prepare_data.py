"""Reproducible Dataset Preparation Pipeline for Group 2 Depth Estimation Project.

Prepares:
1. NYU Depth v2 (Eigen Split):
   - Source: nyu_depth_v2_labeled.mat (~2.8 GB) + splits.mat
   - Drops unused fields; keeps only 'images' (RGB) and 'depths' (dense depth, meters)
   - Fixes h5py axis transposition: images (C, W, H) -> (H, W, C), depths (W, H) -> (H, W)
   - Splits into 795 train (data/nyu_v2/train) & 654 test (data/nyu_v2/test)
   - Saves <id>.png (RGB) and <id>.npy (float32, meters)
   - Creates data/splits/nyu_train.txt, nyu_test.txt, nyu_ablation_100.txt (seed=42),
     and nyu_sample_5.txt

2. KITTI Eigen Test Split (652 images):
   - Source: kitti_eigen_split_test.tar (ETH Zurich / Marigold evaluation benchmark)
   - Extracts all 652 matched RGB + uint16 GT Depth pairs:
     data/kitti_eigen_test/rgb/<id>.png & data/kitti_eigen_test/depth/<id>.png
   - Preserves original 16-bit PNG depth without modifying pixel values (d_m = uint16 / 256.0)
   - Creates data/splits/kitti_test.txt

3. Verification & visual sanity check:
   - Verifies exact file counts, shapes, dtypes, no NaNs, zero train/test leakage
   - Generates eval/results/data_sanity_check.png for visual orientation verification
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tarfile
from pathlib import Path, PurePosixPath

import cv2
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.io import loadmat
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]

URLS = {
    "nyu_mat": "http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat",
    "nyu_splits": "http://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat",
    "kitti_tar": "https://share.phys.ethz.ch/~pf/bingkedata/marigold/evaluation_dataset/kitti/kitti_eigen_split_test.tar",
}


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[Download] Using existing {dest} ({dest.stat().st_size / (1024**2):.1f} MB)")
        return
    print(f"[Download] Fetching {url} -> {dest}")
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if curl:
        subprocess.run(
            [curl, "-L", "-C", "-", "--retry", "5", "--retry-delay", "5", "-o", str(dest), url],
            check=True,
        )
    else:
        import urllib.request

        urllib.request.urlretrieve(url, dest)


def prepare_nyu(data_root: Path, download: bool = False, ablation_seed: int = 42) -> None:
    raw_dir = data_root / "raw"
    mat_path = raw_dir / "nyu_depth_v2_labeled.mat"
    splits_path = raw_dir / "splits.mat"

    if download:
        download_file(URLS["nyu_splits"], splits_path)
        download_file(URLS["nyu_mat"], mat_path)

    if not mat_path.exists() or not splits_path.exists():
        raise FileNotFoundError(
            f"Missing NYU raw files. Expected:\n  {mat_path}\n  {splits_path}\n"
            f"Run with --download to fetch them automatically."
        )

    splits = loadmat(str(splits_path))
    # splits.mat uses 1-based MATLAB indices -> convert to 0-based Python indices
    train_indices = sorted((splits["trainNdxs"].flatten() - 1).astype(int).tolist())
    test_indices = sorted((splits["testNdxs"].flatten() - 1).astype(int).tolist())

    assert len(train_indices) == 795, f"Expected 795 train indices, got {len(train_indices)}"
    assert len(test_indices) == 654, f"Expected 654 test indices, got {len(test_indices)}"
    assert len(set(train_indices) & set(test_indices)) == 0, "Train/test leakage detected!"

    train_dir = data_root / "nyu_v2" / "train"
    test_dir = data_root / "nyu_v2" / "test"
    splits_dir = data_root / "splits"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    print(f"[NYU] Reading {mat_path} ...")
    with h5py.File(str(mat_path), "r") as f:
        images_ds = f["images"]  # (1449, 3, 640, 480) uint8
        depths_ds = f["depths"]  # (1449, 640, 480) float32

        for split_name, indices, out_dir in [
            ("train", train_indices, train_dir),
            ("test", test_indices, test_dir),
        ]:
            for idx in tqdm(indices, desc=f"Extracting NYU {split_name}"):
                img_id = f"{idx:05d}"
                rgb_out = out_dir / f"{img_id}.png"
                depth_out = out_dir / f"{img_id}.npy"

                if rgb_out.exists() and depth_out.exists():
                    continue

                # Mandatory axis transpose to fix h5py/MATLAB column-major layout:
                # images: (C, W, H) -> (H, W, C) = (480, 640, 3)
                # depths: (W, H)    -> (H, W)    = (480, 640)
                img = np.transpose(images_ds[idx], (2, 1, 0))
                depth = np.transpose(depths_ds[idx], (1, 0)).astype(np.float32)

                Image.fromarray(img).save(rgb_out)
                np.save(depth_out, depth)

    train_ids = [f"{i:05d}" for i in train_indices]
    test_ids = [f"{i:05d}" for i in test_indices]

    rng = np.random.default_rng(ablation_seed)
    ablation_100_ids = sorted(rng.choice(test_ids, size=100, replace=False).tolist())
    sample_5_ids = test_ids[:5]

    # Internal 715 train / 80 val split (from 795 Eigen train) to keep 654 test 100% untouched
    val_rng = np.random.default_rng(ablation_seed)
    val_80_ids = sorted(val_rng.choice(train_ids, size=80, replace=False).tolist())
    val_set = set(val_80_ids)
    train_715_ids = [i for i in train_ids if i not in val_set]
    assert len(train_715_ids) == 715 and len(val_80_ids) == 80

    (splits_dir / "nyu_train.txt").write_text("\n".join(train_ids) + "\n", encoding="utf-8")
    (splits_dir / "nyu_train_715.txt").write_text("\n".join(train_715_ids) + "\n", encoding="utf-8")
    (splits_dir / "nyu_val_80.txt").write_text("\n".join(val_80_ids) + "\n", encoding="utf-8")
    (splits_dir / "nyu_test.txt").write_text("\n".join(test_ids) + "\n", encoding="utf-8")
    (splits_dir / "nyu_ablation_100.txt").write_text(
        "\n".join(ablation_100_ids) + "\n", encoding="utf-8"
    )
    (splits_dir / "nyu_sample_5.txt").write_text("\n".join(sample_5_ids) + "\n", encoding="utf-8")
    print(
        f"[NYU] Done: 795 train (715 train / 80 internal val), 654 test, "
        f"100 ablation (seed={ablation_seed}), 5 sample IDs."
    )


def prepare_kitti(data_root: Path, download: bool = False) -> None:
    raw_dir = data_root / "raw"
    tar_path = raw_dir / "kitti_eigen_split_test.tar"

    if download:
        download_file(URLS["kitti_tar"], tar_path)

    if not tar_path.exists():
        raise FileNotFoundError(
            f"Missing KITTI archive: {tar_path}\nRun with --download to fetch it."
        )

    rgb_dir = data_root / "kitti_eigen_test" / "rgb"
    depth_dir = data_root / "kitti_eigen_test" / "depth"
    splits_dir = data_root / "splits"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    print(f"[KITTI] Indexing {tar_path} ...")
    with tarfile.open(str(tar_path), "r") as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".png")]
        rgb_map: dict[str, tarfile.TarInfo] = {}
        depth_map: dict[str, tarfile.TarInfo] = {}

        for m in members:
            p = PurePosixPath(m.name)
            parts = p.parts[1:] if p.parts[0] == "." else p.parts
            if "/proj_depth/" in m.name:
                # <drive>/proj_depth/groundtruth/<cam>/<frame>.png
                drive, cam, frame = parts[0], parts[3], p.stem
                depth_map[f"{drive}_{cam}_{frame}"] = m
            else:
                # <date>/<drive>/<cam>/data/<frame>.png
                drive, cam, frame = parts[1], parts[2], p.stem
                rgb_map[f"{drive}_{cam}_{frame}"] = m

        common_ids = sorted(set(rgb_map) & set(depth_map))
        assert len(common_ids) == 652, f"Expected 652 KITTI pairs, got {len(common_ids)}"

        for img_id in tqdm(common_ids, desc="Extracting KITTI Eigen test"):
            rgb_out = rgb_dir / f"{img_id}.png"
            depth_out = depth_dir / f"{img_id}.png"
            if not rgb_out.exists():
                src = tf.extractfile(rgb_map[img_id])
                assert src is not None
                rgb_out.write_bytes(src.read())
            if not depth_out.exists():
                src = tf.extractfile(depth_map[img_id])
                assert src is not None
                depth_out.write_bytes(src.read())

    (splits_dir / "kitti_test.txt").write_text("\n".join(common_ids) + "\n", encoding="utf-8")
    print("[KITTI] Done: 652 matched RGB + uint16 Depth pairs.")


def verify_datasets(data_root: Path, results_dir: Path) -> None:
    print("\n=== Dataset Integrity Verification ===")
    splits_dir = data_root / "splits"

    # 1. Verify NYU
    nyu_train_dir = data_root / "nyu_v2" / "train"
    nyu_test_dir = data_root / "nyu_v2" / "test"
    nyu_ok = nyu_train_dir.exists() and (splits_dir / "nyu_test.txt").exists()
    if nyu_ok:
        train_pngs = sorted(p.stem for p in nyu_train_dir.glob("*.png"))
        train_npys = sorted(p.stem for p in nyu_train_dir.glob("*.npy"))
        test_pngs = sorted(p.stem for p in nyu_test_dir.glob("*.png"))
        test_npys = sorted(p.stem for p in nyu_test_dir.glob("*.npy"))
        ablation_ids = [
            line.strip()
            for line in (splits_dir / "nyu_ablation_100.txt")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]

        assert len(train_pngs) == 795 and train_pngs == train_npys, "NYU train mismatch!"
        assert len(test_pngs) == 654 and test_pngs == test_npys, "NYU test mismatch!"
        assert len(set(train_pngs) & set(test_pngs)) == 0, "NYU train/test overlap!"
        assert len(ablation_ids) == 100 and set(ablation_ids).issubset(set(test_pngs)), (
            "NYU ablation invalid!"
        )

        sample_rgb = np.asarray(Image.open(nyu_test_dir / f"{test_pngs[0]}.png"))
        sample_d = np.load(nyu_test_dir / f"{test_pngs[0]}.npy")
        assert sample_rgb.shape == (480, 640, 3) and sample_rgb.dtype == np.uint8
        assert sample_d.shape == (480, 640) and sample_d.dtype == np.float32
        assert np.all(np.isfinite(sample_d))
        print(
            f"[OK] NYU v2: train=795, test=654, ablation=100, overlap=0 | "
            f"RGB={sample_rgb.shape} {sample_rgb.dtype}, Depth={sample_d.shape} {sample_d.dtype} "
            f"range=[{sample_d.min():.2f}m, {sample_d.max():.2f}m]"
        )
    else:
        print("[Skip] NYU v2 not yet extracted.")

    # 2. Verify KITTI
    kitti_rgb_dir = data_root / "kitti_eigen_test" / "rgb"
    kitti_depth_dir = data_root / "kitti_eigen_test" / "depth"
    kitti_ok = kitti_rgb_dir.exists() and (splits_dir / "kitti_test.txt").exists()
    if kitti_ok:
        kitti_ids = [
            line.strip()
            for line in (splits_dir / "kitti_test.txt").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(kitti_ids) == 652, f"Expected 652 KITTI IDs, got {len(kitti_ids)}"
        rgb0 = np.asarray(Image.open(kitti_rgb_dir / f"{kitti_ids[0]}.png"))
        d0_raw = cv2.imread(str(kitti_depth_dir / f"{kitti_ids[0]}.png"), cv2.IMREAD_UNCHANGED)
        assert d0_raw is not None and d0_raw.dtype == np.uint16, (
            f"Expected uint16 KITTI depth, got {d0_raw.dtype}"
        )
        d0_m = d0_raw.astype(np.float32) / 256.0
        valid = d0_m > 0
        sparsity = 100.0 * (1.0 - valid.mean())
        print(
            f"[OK] KITTI Eigen Test: count=652 | RGB={rgb0.shape} {rgb0.dtype}, "
            f"Depth={d0_raw.shape} {d0_raw.dtype}, valid range=[{d0_m[valid].min():.2f}m, {d0_m[valid].max():.2f}m], "
            f"missing(0)={sparsity:.1f}%"
        )
    else:
        print("[Skip] KITTI Eigen Test not yet extracted.")

    # 3. Generate visual sanity-check preview
    if nyu_ok and kitti_ok:
        results_dir.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(4, 2, figsize=(11, 13))
        nyu_samples = [
            (
                "NYU Train",
                nyu_train_dir / f"{train_pngs[0]}.png",
                nyu_train_dir / f"{train_pngs[0]}.npy",
            ),
            (
                "NYU Test #1",
                nyu_test_dir / f"{test_pngs[0]}.png",
                nyu_test_dir / f"{test_pngs[0]}.npy",
            ),
            (
                "NYU Test #2",
                nyu_test_dir / f"{test_pngs[10]}.png",
                nyu_test_dir / f"{test_pngs[10]}.npy",
            ),
        ]
        for row, (label, r_p, d_p) in enumerate(nyu_samples):
            rgb = np.asarray(Image.open(r_p))
            d = np.load(d_p)
            vmin, vmax = np.percentile(d, [2, 98])
            axes[row, 0].imshow(rgb)
            axes[row, 0].set_title(f"{label} RGB ({rgb.shape[0]}x{rgb.shape[1]})")
            axes[row, 0].axis("off")
            axes[row, 1].imshow(d, cmap="inferno_r", vmin=vmin, vmax=vmax)
            axes[row, 1].set_title(f"{label} Depth [{d.min():.2f}m - {d.max():.2f}m]")
            axes[row, 1].axis("off")

        k_rgb = np.asarray(Image.open(kitti_rgb_dir / f"{kitti_ids[0]}.png"))
        k_d = (
            cv2.imread(str(kitti_depth_dir / f"{kitti_ids[0]}.png"), cv2.IMREAD_UNCHANGED).astype(
                np.float32
            )
            / 256.0
        )
        axes[3, 0].imshow(k_rgb)
        axes[3, 0].set_title(f"KITTI Test RGB ({k_rgb.shape[0]}x{k_rgb.shape[1]})")
        axes[3, 0].axis("off")
        k_vis = np.ma.masked_where(k_d <= 0, k_d)
        axes[3, 1].imshow(k_vis, cmap="inferno_r", vmin=1.0, vmax=60.0)
        axes[3, 1].set_title("KITTI Sparse LiDAR Depth (meters, 0=masked)")
        axes[3, 1].axis("off")

        plt.tight_layout()
        out_img = results_dir / "data_sanity_check.png"
        fig.savefig(out_img, dpi=120)
        plt.close(fig)
        print(f"[OK] Saved visual sanity check to {out_img}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare NYU Depth v2 & KITTI Eigen Test datasets")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--download", action="store_true", help="Download missing raw archives")
    parser.add_argument("--nyu", action="store_true", help="Prepare only NYU Depth v2")
    parser.add_argument("--kitti", action="store_true", help="Prepare only KITTI Eigen Test")
    parser.add_argument("--verify-only", action="store_true", help="Only run verification checks")
    parser.add_argument("--ablation-seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_all = not (args.nyu or args.kitti or args.verify_only)

    if not args.verify_only:
        if run_all or args.nyu:
            prepare_nyu(args.data_root, download=args.download, ablation_seed=args.ablation_seed)
        if run_all or args.kitti:
            prepare_kitti(args.data_root, download=args.download)

    verify_datasets(args.data_root, PROJECT_ROOT / "eval" / "results")


if __name__ == "__main__":
    main()
