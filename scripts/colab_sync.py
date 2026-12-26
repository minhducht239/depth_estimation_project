"""Colab Pro Automation CLI for Group 2 Depth Estimation Project (Hydra + W&B enabled).

Wraps `google-colab-cli` (installed in `.venv`) to:
- Provision Colab Pro GPU sessions (T4, L4, A100, H100, --high-mem)
- Auto-push clean local source code + Hydra configs (< 50 KB bundle)
- Prepare NYU v2 & KITTI datasets fast on Colab Pro's network (or link from Google Drive)
- Run Pix2Pix Hydra experiments (`cgan_l1`, `l1_only`, `cgan_l1_512`) with live W&B logging
- Run inference, evaluation, ONNX export, and drift monitoring remotely
- Pull checkpoints, predictions, and evaluation artifacts back to local disk
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REMOTE_PROJECT_DIR = "/content/depth_estimation_project"

EXCLUDE_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "checkpoints",
    "preds",
    "raw",
    "nyu_v2",
    "kitti_eigen_test",
    "results",
    "outputs",
    "multirun",
    "wandb",
    "runs",
    "profiler_logs",
    "New folder",
}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".pyd", ".pt", ".pth", ".onnx", ".tar", ".mat", ".pdf"}


def find_colab_bin() -> str:
    candidates = [
        PROJECT_ROOT / ".venv" / "Scripts" / "colab.exe",
        PROJECT_ROOT / ".venv" / "bin" / "colab",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    found = shutil.which("colab")
    if found:
        return found
    raise FileNotFoundError(
        "Could not find `colab` CLI. Install it in `.venv` via: pip install google-colab-cli"
    )


def run_cmd(
    cmd: list[str], input_text: str | None = None, check: bool = True
) -> subprocess.CompletedProcess:
    print(f"$ {' '.join(cmd)}")
    return subprocess.run(
        cmd,
        input=input_text,
        text=True if input_text is not None else False,
        check=check,
    )


def colab_exec_py(
    colab_bin: str,
    session: str,
    code: str,
    timeout: float = 0.0,
    env_vars: dict[str, str] | None = None,
) -> None:
    cmd = [colab_bin, "exec", "-s", session, "--timeout", str(timeout)]
    if env_vars:
        for k, v in env_vars.items():
            cmd += ["--env", f"{k}={v}"]
    run_cmd(cmd, input_text=code, check=True)


def collect_source_files(include_real_photos: bool = True) -> list[Path]:
    files: list[Path] = []
    for root, dirs, filenames in os.walk(PROJECT_ROOT):
        rel_root = Path(root).relative_to(PROJECT_ROOT)
        dirs[:] = [
            d
            for d in sorted(dirs)
            if d not in EXCLUDE_DIRS
            and not (not include_real_photos and rel_root == Path("data") and d == "real_photos")
        ]
        for fname in sorted(filenames):
            p = Path(root) / fname
            if p.suffix.lower() in EXCLUDE_SUFFIXES:
                continue
            files.append(p)
    return files


def build_source_archive(archive_path: Path, include_real_photos: bool = True) -> tuple[int, int]:
    files = collect_source_files(include_real_photos=include_real_photos)
    with tarfile.open(archive_path, "w:gz") as tf:
        for f in files:
            tf.add(f, arcname=f.relative_to(PROJECT_ROOT).as_posix())
    return len(files), archive_path.stat().st_size


def cmd_start(args: argparse.Namespace) -> None:
    colab_bin = find_colab_bin()
    new_cmd = [colab_bin, "new", "-s", args.session]
    if args.gpu and args.gpu.upper() != "CPU":
        new_cmd += ["--gpu", args.gpu.upper()]
    if args.high_mem:
        new_cmd.append("--high-mem")
    run_cmd(new_cmd)

    setup_code = """
import subprocess, sys, torch
print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], check=False)
pkgs = [
    "h5py", "opencv-python-headless", "tqdm", "scipy", "matplotlib",
    "hydra-core", "omegaconf", "wandb", "tensorboard", "pydantic",
    "onnx", "onnxruntime",
]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
print("[OK] Colab Pro MLOps runtime ready.")
"""
    colab_exec_py(colab_bin, args.session, setup_code, timeout=300)
    if args.push:
        cmd_push(args)


def cmd_push(args: argparse.Namespace) -> None:
    if getattr(args, "git_push", False):
        print("[Git] Pushing local branch to origin...")
        run_cmd(["git", "push"], check=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tar_path = Path(tmpdir) / "source_bundle.tar.gz"
        n_files, size_bytes = build_source_archive(
            tar_path, include_real_photos=not getattr(args, "no_real_photos", False)
        )
        print(f"[Bundle] Packed {n_files} files ({size_bytes / 1024:.1f} KB)")

        if getattr(args, "dry_run", False):
            for f in collect_source_files(
                include_real_photos=not getattr(args, "no_real_photos", False)
            ):
                print("  ", f.relative_to(PROJECT_ROOT).as_posix())
            print("[Dry-run] Skipping remote upload.")
            return

        colab_bin = find_colab_bin()
        remote_tar = "/content/_source_bundle.tar.gz"
        run_cmd([colab_bin, "upload", "-s", args.session, str(tar_path), remote_tar])

        extract_code = f"""
import os, tarfile
dest = {REMOTE_PROJECT_DIR!r}
os.makedirs(dest, exist_ok=True)
with tarfile.open({remote_tar!r}, "r:gz") as tf:
    tf.extractall(dest)
os.remove({remote_tar!r})
print("[OK] Synced {n_files} source files ->", dest)
"""
        colab_exec_py(colab_bin, args.session, extract_code, timeout=120)


def cmd_prep_data(args: argparse.Namespace) -> None:
    colab_bin = find_colab_bin()
    if args.drive_data_dir:
        drive_dir = args.drive_data_dir
        mode = args.drive_mode
        code = f"""
import os, shutil, subprocess
proj = {REMOTE_PROJECT_DIR!r}
src = {drive_dir!r}
dst = os.path.join(proj, "data")
assert os.path.exists(src), f"Drive path not found: {{src}}"
os.makedirs(dst, exist_ok=True)
for sub in ("nyu_v2", "kitti_eigen_test"):
    s = os.path.join(src, sub)
    d = os.path.join(dst, sub)
    if not os.path.exists(s):
        continue
    if os.path.islink(d) or os.path.exists(d):
        print("[Exists]", d)
        continue
    if {mode!r} == "symlink":
        os.symlink(s, d)
    else:
        shutil.copytree(s, d)
subprocess.run(["python3", os.path.join(proj, "scripts/prepare_data.py"), "--verify-only"], check=True)
"""
    else:
        flags = ["--download"]
        if args.nyu_only:
            flags.append("--nyu")
        code = f"""
import os, subprocess
os.chdir({REMOTE_PROJECT_DIR!r})
subprocess.run(["python3", "scripts/prepare_data.py"] + {flags!r}, check=True)
"""
    colab_exec_py(colab_bin, args.session, code, timeout=0)


def cmd_train(args: argparse.Namespace) -> None:
    if not args.no_push:
        cmd_push(args)

    colab_bin = find_colab_bin()
    hydra_args = [
        f"experiment={args.experiment}",
        f"training.num_workers={args.num_workers}",
    ]
    if args.epochs is not None:
        hydra_args.append(f"training.epochs={args.epochs}")
    if args.batch_size is not None:
        hydra_args.append(f"training.batch_size={args.batch_size}")
    if args.profile:
        hydra_args.append("profiler.enabled=true")
    if args.overrides:
        hydra_args.extend(args.overrides)

    env_vars: dict[str, str] = {}
    wandb_key = args.wandb_api_key or os.environ.get("WANDB_API_KEY", "")
    if wandb_key:
        env_vars["WANDB_API_KEY"] = wandb_key

    train_argv = ["python3", "models/pix2pix/train.py", *hydra_args]
    code = f"""
import os, subprocess
os.chdir({REMOTE_PROJECT_DIR!r})
cmd = {train_argv!r}
print("Running:", " ".join(cmd))
subprocess.run(cmd, check=True)
"""
    colab_exec_py(colab_bin, args.session, code, timeout=0, env_vars=env_vars or None)


def cmd_infer(args: argparse.Namespace) -> None:
    if not args.no_push:
        cmd_push(args)

    colab_bin = find_colab_bin()
    tag = args.config_tag or args.output_name
    ckpt_path = f"{REMOTE_PROJECT_DIR}/checkpoints/{args.output_name}/{args.ckpt_name}"
    infer_argv = [
        "python3",
        "models/pix2pix/infer.py",
        "--checkpoint",
        ckpt_path,
        "--config-tag",
        tag,
        "--splits",
        *args.splits,
        "--wide-mode",
        args.wide_mode,
        "--fp16",
    ]
    eval_splits = [s for s in args.splits if s != "real_photos"]
    eval_argv = [
        "python3",
        "eval/evaluate.py",
        "--pred-dir",
        f"preds/{tag}",
        "--splits",
        *eval_splits,
        "--out-csv",
        f"eval/results/{tag}_eval.csv",
    ]
    code = f"""
import os, subprocess
os.chdir({REMOTE_PROJECT_DIR!r})
subprocess.run({infer_argv!r}, check=True)
if {bool(eval_splits)!r}:
    subprocess.run({eval_argv!r}, check=True)
"""
    colab_exec_py(colab_bin, args.session, code, timeout=0)


def cmd_pull(args: argparse.Namespace) -> None:
    colab_bin = find_colab_bin()
    tag = args.output_name
    remote_bundle = f"/content/_{tag}_artifacts.tar.gz"
    pack_code = f"""
import os, tarfile
proj = {REMOTE_PROJECT_DIR!r}
tag = {tag!r}
targets = [
    os.path.join("checkpoints", tag, "best.pt"),
    os.path.join("checkpoints", tag, "history.csv"),
    os.path.join("checkpoints", tag, "train_config.yaml"),
    os.path.join("checkpoints", tag, "samples"),
    os.path.join("eval", "results"),
    os.path.join("profiler_logs", tag),
]
if {args.include_preds!r}:
    targets.append(os.path.join("preds", tag))
else:
    targets.append(os.path.join("preds", tag, "perf.json"))

added = 0
with tarfile.open({remote_bundle!r}, "w:gz") as tf:
    for rel in targets:
        full = os.path.join(proj, rel)
        if os.path.exists(full):
            tf.add(full, arcname=rel)
            added += 1
            print("  + packed", rel)
assert added > 0, "No matching artifacts found on Colab VM."
print("[OK] Bundle size: %.2f MB" % (os.path.getsize({remote_bundle!r}) / (1024**2)))
"""
    colab_exec_py(colab_bin, args.session, pack_code, timeout=300)

    with tempfile.TemporaryDirectory() as tmpdir:
        local_tar = Path(tmpdir) / f"{tag}_artifacts.tar.gz"
        run_cmd([colab_bin, "download", "-s", args.session, remote_bundle, str(local_tar)])
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(PROJECT_ROOT)
        print(f"[OK] Extracted artifacts into {PROJECT_ROOT}")

    colab_exec_py(
        colab_bin,
        args.session,
        f"import os; os.remove({remote_bundle!r}) if os.path.exists({remote_bundle!r}) else None",
        timeout=30,
    )


def cmd_passthrough(subcmd: str, args: argparse.Namespace) -> None:
    colab_bin = find_colab_bin()
    cmd = [colab_bin, subcmd]
    if subcmd in ("status", "stop", "url") and getattr(args, "session", None):
        cmd += ["-s", args.session]
    if subcmd == "url" and getattr(args, "open", False):
        cmd.append("--open")
    run_cmd(cmd)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Automate source push & MLOps Pix2Pix runs on Google Colab Pro"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_start = sub.add_parser(
        "start", help="Allocate a Colab Pro GPU session and install MLOps deps"
    )
    p_start.add_argument("-s", "--session", default="pix2pix")
    p_start.add_argument("--gpu", default="L4", help="T4, L4, A100, H100, or CPU (default: L4)")
    p_start.add_argument("--high-mem", action="store_true")
    p_start.add_argument("--push", action="store_true")

    p_push = sub.add_parser("push", help="Auto-pack and push local source + configs to Colab VM")
    p_push.add_argument("-s", "--session", default="pix2pix")
    p_push.add_argument("--git-push", action="store_true")
    p_push.add_argument("--no-real-photos", action="store_true")
    p_push.add_argument("--dry-run", action="store_true")

    p_data = sub.add_parser("prep-data", help="Prepare NYU v2 + KITTI on Colab VM")
    p_data.add_argument("-s", "--session", default="pix2pix")
    p_data.add_argument("--nyu-only", action="store_true")
    p_data.add_argument("--drive-data-dir", default="")
    p_data.add_argument("--drive-mode", default="copy", choices=["copy", "symlink"])

    p_train = sub.add_parser("train", help="Push source and train Pix2Pix via Hydra on Colab Pro")
    p_train.add_argument("-s", "--session", default="pix2pix")
    p_train.add_argument(
        "--experiment",
        default="cgan_l1",
        choices=["cgan_l1", "l1_only", "cgan_l1_512"],
        help="Hydra experiment preset under configs/experiment/",
    )
    p_train.add_argument("--epochs", type=int, default=None)
    p_train.add_argument("--batch-size", type=int, default=None)
    p_train.add_argument("--num-workers", type=int, default=4)
    p_train.add_argument("--profile", action="store_true", help="Enable PyTorch Profiler")
    p_train.add_argument("--wandb-api-key", default="", help="Optional W&B key (defaults to env)")
    p_train.add_argument("--no-push", action="store_true")
    p_train.add_argument(
        "--overrides",
        nargs="*",
        default=[],
        help="Additional Hydra overrides, e.g. training.lr=0.0001 tracking.wandb.mode=offline",
    )

    p_infer = sub.add_parser("infer", help="Run standardized inference + evaluate.py on Colab Pro")
    p_infer.add_argument("-s", "--session", default="pix2pix")
    p_infer.add_argument("--output-name", default="pix2pix_nyu_256")
    p_infer.add_argument("--config-tag", default="")
    p_infer.add_argument("--ckpt-name", default="best.pt")
    p_infer.add_argument("--splits", nargs="+", default=["nyu_test", "kitti_test"])
    p_infer.add_argument("--wide-mode", default="sliding", choices=["sliding", "resize"])
    p_infer.add_argument("--no-push", action="store_true")

    p_pull = sub.add_parser("pull", help="Download checkpoints, logs, samples, and eval CSV")
    p_pull.add_argument("-s", "--session", default="pix2pix")
    p_pull.add_argument("--output-name", default="pix2pix_nyu_256")
    p_pull.add_argument("--include-preds", action="store_true")

    for name, help_text in [
        ("status", "Check Colab session status"),
        ("stop", "Stop and release Colab VM"),
        ("usage", "Show Colab Pro compute-unit balance & rate"),
        ("sessions", "List active Colab sessions"),
    ]:
        p = sub.add_parser(name, help=help_text)
        if name in ("status", "stop"):
            p.add_argument("-s", "--session", default="pix2pix")

    p_url = sub.add_parser("url", help="Get browser URL attached to this CLI session")
    p_url.add_argument("-s", "--session", default="pix2pix")
    p_url.add_argument("--open", action="store_true")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "start":
        cmd_start(args)
    elif args.command == "push":
        cmd_push(args)
    elif args.command == "prep-data":
        cmd_prep_data(args)
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "infer":
        cmd_infer(args)
    elif args.command == "pull":
        cmd_pull(args)
    else:
        cmd_passthrough(args.command, args)


if __name__ == "__main__":
    main()
