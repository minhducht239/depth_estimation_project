# Pix2Pix (Conditional GAN) — Monocular Depth Estimation

Triển khai Phương án 1 theo kế hoạch Nhóm 2 (`h_ng_d_n_tri_n_khai_1_tu_n_c_l_ng_s_u_rgb_nh_m_2.md`).

## 1. Cấu trúc tệp
- `networks.py`: U-Net Generator (3 kênh RGB → 1 kênh Depth `Tanh`, hỗ trợ `256x256` và `512x512`) và PatchGAN $70 \times 70$ Discriminator (4 kênh ghép `(RGB, Depth)`).
- `dataset.py`: Chuẩn hóa RGB về `[-1, 1]`, Depth cố định `[0, 10m]` → `[-1, 1]`, augmentation đồng bộ (lật ngang cả RGB & Depth; đổi sáng/tương phản nhẹ chỉ trên RGB).
- `train.py`: Huấn luyện $\mathcal{L}_G = \lambda_{\text{GAN}} \mathcal{L}_{\text{cGAN}} + \lambda_{L1} \mathcal{L}_{L1}$ ($\lambda_{L1}=100$), đánh giá định kỳ theo Eigen Crop trên NYU test, lưu `best.pt`, `latest.pt`, `history.csv`, và ảnh đối chiếu `samples/epoch_XXX.png`.
- `infer.py`: Suy luận xuất chuẩn `.npy` (`float32`, resize về đúng kích thước gốc $H \times W$) + `perf.json` (`output_space = "metric_depth"`). Tự động dùng cửa sổ trượt ngang (`--wide-mode sliding`) cho ảnh siêu rộng như KITTI ($1242 \times 375$) để không làm méo phối cảnh.

## 2. Chuẩn bị dữ liệu (Local hoặc Colab/Kaggle)
```bash
python scripts/prepare_data.py --download
```
Kiểm tra lại toàn vẹn dữ liệu:
```bash
python scripts/prepare_data.py --verify-only
```

## 3. Huấn luyện Pix2Pix

### 3.1. Mô hình chính (cGAN + L1, 256×256, 200 epochs)
```bash
python models/pix2pix/train.py \
  --data-dir data/nyu_v2 \
  --output-dir checkpoints/pix2pix_nyu_256 \
  --image-size 256 \
  --epochs 200 \
  --batch-size 16 \
  --lr 2e-4 \
  --lambda-gan 1.0 \
  --lambda-l1 100.0 \
  --val-every 5
```

### 3.2. Ablation 1: Chỉ dùng L1 Loss (`--lambda-gan 0.0`)
```bash
python models/pix2pix/train.py \
  --data-dir data/nyu_v2 \
  --output-dir checkpoints/pix2pix_nyu_256_l1only \
  --image-size 256 \
  --epochs 200 \
  --batch-size 16 \
  --lambda-gan 0.0 \
  --lambda-l1 100.0
```

### 3.3. Ablation 2: Độ phân giải 512×512
```bash
python models/pix2pix/train.py \
  --data-dir data/nyu_v2 \
  --output-dir checkpoints/pix2pix_nyu_512 \
  --image-size 512 \
  --epochs 150 \
  --batch-size 8 \
  --lambda-gan 1.0 \
  --lambda-l1 100.0
```

## 4. Suy luận & Xuất chuẩn `preds/`
```bash
# Chạy thử 5 ảnh mẫu (Checkpoint Ngày 1)
python models/pix2pix/infer.py \
  --checkpoint checkpoints/pix2pix_nyu_256/best.pt \
  --config-tag pix2pix_nyu_256 \
  --splits nyu_sample_5 \
  --fp16

# Chạy benchmark đầy đủ NYU test (654), KITTI cross-domain (652) và ảnh tự chụp
python models/pix2pix/infer.py \
  --checkpoint checkpoints/pix2pix_nyu_256/best.pt \
  --config-tag pix2pix_nyu_256 \
  --splits nyu_test kitti_test real_photos \
  --wide-mode sliding \
  --fp16
```

## 5. Đánh giá chung (`eval/evaluate.py`)
```bash
python eval/evaluate.py \
  --pred-dir preds/pix2pix_nyu_256 \
  --splits nyu_test nyu_ablation_100 kitti_test \
  --out-csv eval/results/pix2pix_eval.csv
```
Script tự động chấm cả 2 chế độ cho Pix2Pix (`direct` và `aligned` scale/shift) theo mục 3.1.

## 6. Lưu ý GPU Local (RTX 4060)
Nếu máy đang cài `torch` bản CPU (`+cpu`), cài bản CUDA để tận dụng RTX 4060 (nhanh hơn Colab T4):
```bash
pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu124
```
