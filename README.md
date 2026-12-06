# Monocular RGB-to-Depth Estimation with Generative Models & MLOps

**Đơn vị:** Nhóm 2 — Đại học Bách khoa Hà Nội (HUST)  
**Mô hình:** Pix2Pix (cGAN), Marigold (Multi-step Diffusion), DepthFM (Flow Matching), Lotus-G/D (1-step Diffusion) & Baseline Depth Anything V2.

---

## 1. Kiến trúc MLOps Tích hợp

| Trụ cột MLOps | Công cụ | Tệp cấu hình / Mã nguồn |
| :--- | :--- | :--- |
| **Quản lý cấu hình & Tái lập** | Hydra + OmegaConf, seed cố định, split 715/80 nội bộ | [configs/config.yaml](configs/config.yaml), `configs/experiment/` |
| **Quản lý dữ liệu & Pipeline** | DVC DAG (`prepare_data` → `train` → `infer` → `evaluate` → `monitor_drift`) | [dvc.yaml](dvc.yaml), [scripts/prepare_data.py](scripts/prepare_data.py) |
| **Theo dõi & Gỡ lỗi mô hình** | Weights & Biases (`wandb`) + TensorBoard fallback + PyTorch Profiler | [models/pix2pix/train.py](models/pix2pix/train.py) |
| **CI/CD & Kiểm thử tự động** | Pytest + Coverage, Ruff, Pre-commit, GitHub Actions CI & CML | [pyproject.toml](pyproject.toml), [.pre-commit-config.yaml](.pre-commit-config.yaml), `.github/workflows/` |
| **Triển khai & Tối ưu hóa** | FastAPI + Pydantic, Docker, ONNX Export & INT8 Quantization Benchmark | [api/app.py](api/app.py), [Dockerfile](Dockerfile), [models/pix2pix/export_onnx.py](models/pix2pix/export_onnx.py) |
| **Giám sát Dịch chuyển Dữ liệu** | Two-sample KS-Test + Pydantic Schema (NYU indoor vs KITTI outdoor) | [monitoring/drift_monitor.py](monitoring/drift_monitor.py) |
| **Cloud GPU (Colab Pro)** | `google-colab-cli` (`.venv`) + CLI tự động đóng gói & đẩy source | [scripts/colab_sync.py](scripts/colab_sync.py) |

---

## 2. Khởi chạy nhanh (Local `.venv` + Colab Pro)

### Kích hoạt môi trường ảo
```powershell
.\.venv\Scripts\Activate.ps1
```

### Chạy kiểm thử & Lint
```powershell
ruff check models/ eval/ api/ monitoring/ scripts/ tests/
pytest --cov --cov-report=term-missing
```

### Chạy Pix2Pix trên Colab Pro (Hydra + W&B)
```powershell
# 1. Đăng nhập Colab Pro (1 lần)
colab sessions

# 2. Tạo GPU L4 & tự động đẩy source (< 60 KB)
python scripts/colab_sync.py start -s pix2pix --gpu L4 --push

# 3. Chuẩn bị dữ liệu trực tiếp trên Colab Pro
python scripts/colab_sync.py prep-data -s pix2pix

# 4. Huấn luyện (mặc định tách nội bộ 715 train / 80 val, giữ 654 test sạch)
python scripts/colab_sync.py train -s pix2pix --experiment cgan_l1
python scripts/colab_sync.py train -s pix2pix --experiment l1_only
python scripts/colab_sync.py train -s pix2pix --experiment cgan_l1_512

# 5. Suy luận chuẩn Data Contract + chấm điểm + kéo kết quả về máy
python scripts/colab_sync.py infer -s pix2pix --output-name pix2pix_nyu_256 --splits nyu_test kitti_test
python scripts/colab_sync.py pull -s pix2pix --output-name pix2pix_nyu_256

# 6. Tắt VM để tiết kiệm Compute Units
python scripts/colab_sync.py stop -s pix2pix
```

### Chạy Online Serving API & ONNX Benchmark
```powershell
# Export ONNX & so sánh độ trễ PyTorch vs ONNX Runtime
python models/pix2pix/export_onnx.py --checkpoint checkpoints/pix2pix_nyu_256/best.pt --quantize

# Khởi động FastAPI (hỗ trợ cả .pt và .onnx)
$env:PIX2PIX_CHECKPOINT="checkpoints/pix2pix_nyu_256/best.pt"
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

### Giám sát Covariate Shift (NYU vs KITTI)
```powershell
python monitoring/drift_monitor.py `
  --ref-dir data/nyu_v2/train `
  --cur-dir data/kitti_eigen_test/rgb `
  --ref-name nyu_train --cur-name kitti_test
```
