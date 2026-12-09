# BÁO CÁO CHI TIẾT CÔNG VIỆC CÁ NHÂN ĐÃ THỰC HIỆN

**Đề tài:** Ước lượng ảnh độ sâu từ ảnh màu RGB bằng mô hình tạo sinh
**Nhóm thực hiện:** Nhóm 2 — Đại học Bách khoa Hà Nội (HUST)
**Sinh viên thực hiện:** Hoàng Trần Minh Đức — **MSSV:** `20250792E`
**Kho mã nguồn (GitHub):** https://github.com/minhducht239/depth_estimation_project
**Ngày cập nhật:** 07/12/2026

---

## 1. Tổng quan Phạm vi Phụ trách & Mức độ Hoàn thành

Trong kế hoạch phân công của Nhóm 2, tôi phụ trách **4 nhóm nhiệm vụ chính** (vừa đảm nhiệm hạ tầng dùng chung cho cả 4 thành viên, vừa trực tiếp triển khai mô hình Phương án 1 — **Pix2Pix**, đồng thời nâng cấp toàn bộ dự án theo tiêu chuẩn **MLOps**):

| STT | Hạng mục công việc | Trạng thái | Mức độ | Minh chứng chính trong Repo |
| :---: | :--- | :---: | :---: | :--- |
| **1** | Xây dựng Pipeline tiền xử lý & khóa dữ liệu chung (**NYU v2** & **KITTI Eigen Test**) | ✅ Hoàn thành | **100%** | [scripts/prepare_data.py](../scripts/prepare_data.py), `data/splits/*.txt`, [data_sanity_check.png](../eval/results/data_sanity_check.png) |
| **2** | Thiết lập **Data Contract** & viết Script chấm điểm thống nhất cho cả nhóm | ✅ Hoàn thành | **100%** | [eval/evaluate.py](../eval/evaluate.py), [eval/plot_pix2pix_report.py](../eval/plot_pix2pix_report.py) |
| **3** | Triển khai, huấn luyện, ablation & đánh giá mô hình **Pix2Pix (cGAN)** trên GPU NVIDIA L4 | ✅ Hoàn thành | **100%** | `models/pix2pix/*`, [pix2pix_all_ablation.csv](../eval/results/pix2pix_all_ablation.csv), [bao_cao_pix2pix_tao_sinh_anh.md](bao_cao_pix2pix_tao_sinh_anh.md) |
| **4** | Tích hợp hệ sinh thái **MLOps Production** (Hydra, W&B/TB, Profiler, DVC, Pytest, CI/Docker/CML, FastAPI, ONNX, KS Drift Monitor, Colab Pro CLI) | ✅ Hoàn thành | **100%** | `configs/`, `api/`, `monitoring/`, `tests/`, `.github/workflows/`, [Dockerfile](../Dockerfile), [dvc.yaml](../dvc.yaml), [scripts/colab_sync.py](../scripts/colab_sync.py) |
| **5** | Xây dựng **Demo Gradio + 3D Point Cloud** (`demo/app.py`) & ghép bảng tổng hợp 5 mô hình cuối kỳ | ⏳ Kế tiếp | **0%** | Dự kiến triển khai ở giai đoạn cuối sau khi nhận đủ `preds/` từ 3 thành viên còn lại |

### Lịch sử đóng góp mã nguồn đã đẩy lên GitHub (`main`)
- `ddb421e` — Khởi tạo cấu trúc dự án chuẩn, pipeline dữ liệu NYU/KITTI, code Pix2Pix và `eval/evaluate.py` (`18` files, `+4,463` dòng).
- `b372b7a` — Tích hợp toàn bộ ngăn xếp MLOps: Hydra, W&B/TensorBoard, PyTorch Profiler, DVC, CI/CML, Docker, FastAPI/ONNX, KS Drift Monitor và Colab Pro CLI (`42` files, `+3,633` dòng).
- `6f92a12` — Đẩy kết quả huấn luyện & ablation Pix2Pix trên Colab Pro L4, ONNX benchmark, báo cáo Prediction Drift và nhật ký notebook (`9` files, `+874` dòng).
- `91570f9` — Khắc phục lỗi Docker container serving (bổ sung dependency `tqdm` và vòng lặp kiểm tra `/health`) giúp GitHub Actions Docker Build pass xanh (`2` files).
- `cfeb6d1` — Bổ sung script sinh biểu đồ báo cáo, tối ưu dung lượng ảnh PNG dưới ngưỡng `2 MB` của `pre-commit` và hoàn thiện tài liệu báo cáo (`6` files, `+592` dòng).

---

## 2. Chi tiết Hạng mục 1 — Pipeline Tiền xử lý & Khóa Dữ liệu Chung

### 2.1. Các vấn đề đã giải quyết
- **Tự động hóa tải và kiểm tra toàn vẹn:** Hỗ trợ tải có resume (`curl -C -`) từ nguồn học thuật chính thức (`nyu_depth_v2_labeled.mat` ~2.8 GB, `splits.mat`, và `kitti_eigen_split_test.tar` ~646 MB từ kho đánh giá Marigold/ETH Zurich), chạy tái lập được trên cả máy cục bộ lẫn Colab/Kaggle bằng `python scripts/prepare_data.py --download`.
- **Xử lý NYU Depth v2 (1,449 cặp ảnh indoor):**
  - Loại bỏ toàn bộ trường dư thừa (`labels`, `instances`, `rawDepths` bị thủng lỗ Kinect), chỉ giữ `images` (RGB) và `depths` (bản đồ độ sâu nội suy kín, đơn vị mét).
  - **Sửa lỗi xoay trục HDF5 (`h5py`):** Chuyển vị mảng `images` từ `(C, W, H)` về `(480, 640, 3)` (`uint8`) và `depths` từ `(W, H)` về `(480, 640)` (`float32`).
  - **Chống rò rỉ dữ liệu test (Zero Data Leakage):** Chia đúng chuẩn Eigen Split (`795` train / `654` test), sau đó tách tiếp nội bộ tập `795` train với `seed=42` thành **`715` train** ([nyu_train_715.txt](../data/splits/nyu_train_715.txt)) và **`80` val nội bộ** ([nyu_val_80.txt](../data/splits/nyu_val_80.txt)) để chọn checkpoint `best.pt`, giữ trọn `654` ảnh test sạch 100%.
  - Tạo cố định danh sách `100` ảnh ablation ([nyu_ablation_100.txt](../data/splits/nyu_ablation_100.txt), `seed=42`) và `5` ảnh kiểm thử nhanh ([nyu_sample_5.txt](../data/splits/nyu_sample_5.txt)).
- **Xử lý KITTI Eigen Test Split (652 cặp ảnh outdoor):**
  - Tự động ghép chính xác `652/652` cặp RGB và Depth từ file nén `.tar` (loại bỏ `45` ảnh RGB không có ground-truth LiDAR), bảo toàn nguyên vẹn định dạng PNG **16-bit `uint16`** (`d_meters = uint16 / 256.0`, tỷ lệ pixel khuyết `0` khoảng `78.7%`).
  - Tạo danh sách cố định [kitti_test.txt](../data/splits/kitti_test.txt).
- **Xác minh trực quan & định lượng:** Chế độ `--verify-only` kiểm tra số lượng file, kích thước, kiểu dữ liệu, giá trị NaN/Inf, 0% trùng lặp train/test và tự sinh ảnh đối chiếu [eval/results/data_sanity_check.png](../eval/results/data_sanity_check.png).

---

## 3. Chi tiết Hạng mục 2 — Data Contract & Hệ thống Đánh giá Thống nhất

Trong [eval/evaluate.py](../eval/evaluate.py), tôi xây dựng bộ chấm điểm dùng chung cho cả 5 mô hình của Nhóm 2 nhằm đảm bảo tính công bằng tuyệt đối:
- **Chuẩn giao diện đầu ra (`preds/<model_config>/`):** Nhận mọi file dự đoán `<image_id>.npy` (`float32`, kích thước gốc $H \times W$) kèm tệp siêu dữ liệu hiệu năng `perf.json`.
- **Hỗ trợ đầy đủ 3 không gian đầu ra (`output_space`):**
  1. `"depth"` *(Marigold, DepthFM, Lotus v1)*: Căn chỉnh bình phương tối thiểu $s \cdot \hat{y} + t \approx d$ với ràng buộc $s > 0$.
  2. `"disparity"` *(Depth Anything V2, Lotus v2)*: Căn chỉnh trong không gian nghịch đảo $s \cdot \hat{y} + t \approx 1/d$, sau đó nghịch đảo về mét và cắt biên an toàn.
  3. `"metric_depth"` *(Pix2Pix)*: Tự động chấm **song song cả 2 chế độ** — `direct` (đo trực tiếp sai số độ sâu tuyệt đối theo mét) và `aligned` (căn chỉnh Scale/Shift để so sánh ngang hàng với các mô hình zero-shot).
- **Áp dụng đúng mặt nạ chuẩn học thuật:** Eigen Crop `[45:471, 41:601]` ($0.001 < d \le 10.0\text{ m}$) cho NYU v2 và Garg Crop $[0.4081H:0.9919H, 0.0359W:0.9641W]$ ($0.001 < d < 80.0\text{ m}$, bỏ qua pixel LiDAR `0`) cho KITTI.
- **Tính đủ 5 chỉ số chuẩn & xuất CSV:** `AbsRel`, `RMSE`, $\delta_1, \delta_2, \delta_3$, ghép kèm `latency_sec`, `peak_vram_mb`, `gpu_name`.

---

## 4. Chi tiết Hạng mục 3 — Mô hình Tạo sinh Pix2Pix (Conditional GAN)

### 4.1. Cài đặt kiến trúc & kỹ thuật xử lý chuyên biệt (`models/pix2pix/`)
- **[networks.py](../models/pix2pix/networks.py):**
  - `UNetGenerator`: 3 kênh RGB → 1 kênh Depth (`Tanh`), khởi tạo $\mathcal{N}(0, 0.02^2)$, hỗ trợ linh hoạt `256×256` (8 tầng, **`54.41M`** tham số) và `512×512` (9 tầng, **`66.99M`** tham số).
  - `PatchGANDiscriminator`: PatchGAN $70 \times 70$ nhận đầu vào ghép nối 4 kênh `(RGB, Depth)` (**`2.77M`** tham số), hỗ trợ cả `vanilla` (`BCEWithLogitsLoss` ổn định với FP16) và `lsgan`.
- **[dataset.py](../models/pix2pix/dataset.py):** Chuẩn hóa RGB về `[-1, 1]`, Depth tuyến tính cố định theo dải Kinect `[0, 10 m] → [-1, 1]`; augmentation lật ngang đồng bộ cả RGB + Depth và đổi sáng/tương phản nhẹ ($\pm 15\%$) chỉ trên RGB (không xoay/cắt làm sai lệch hình học độ sâu).
- **[infer.py](../models/pix2pix/infer.py):** Cài đặt cơ chế **cửa sổ trượt ngang có trộn mượt cosine** (`--wide-mode sliding`) tự động kích hoạt khi tỷ lệ khung hình $W/H > 1.8$ (như KITTI $1242 \times 375$) để không ép méo ảnh ngoài trời thành hình vuông; đo chính xác thời gian suy luận (có CUDA warmup + đồng bộ hóa) và `peak_vram_mb` xuất ra `perf.json`.

### 4.2. Thực nghiệm huấn luyện & Ablation đầy đủ trên GPU NVIDIA L4 (Colab Pro)
Tôi đã hoàn tất huấn luyện **3 cấu hình hoàn chỉnh** với tổng chi phí chỉ **`5.63` Compute Units** trên GPU NVIDIA L4 (`AMP FP16`, `seed=42`, chọn `best.pt` trên `80` ảnh val nội bộ):

| Cấu hình | Thời gian train | Best Val Epoch | NYU Test `direct` (`AbsRel` / `RMSE` / `δ₁`) | NYU Test `aligned` (`AbsRel` / `RMSE` / `δ₁`) | NYU Ablation 100 `aligned` (`AbsRel` / `δ₁`) | KITTI `aligned` (`AbsRel` / `δ₁`) | Latency (L4) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pix2pix_nyu_256`** *(cGAN+L1, 200 ep)* | `18.06 phút` | **170** | **`0.2846`** / **`0.9232`** / **`0.5233`** | **`0.2120`** / **`0.6601`** / **`0.6872`** | **`0.2031`** / **`0.6959`** | **`0.4418`** / **`0.3518`** | **`17.0 ms`** (~59 FPS) | `1,044 MB` |
| `pix2pix_nyu_256_l1only` *(L1-only, 200 ep)* | `17.55 phút` | **25** | `0.3033` / `0.9747` / `0.4893` | `0.2140` / `0.6636` / `0.6760` | `0.2091` / `0.6788` | `0.4419` / `0.3477` | `16.9 ms` (~59 FPS) | `1,023 MB` |
| `pix2pix_nyu_512` *(cGAN+L1, 150 ep)* | `41.07 phút` | **105** | `0.2878` / `0.9487` / `0.5021` | `0.2159` / `0.6728` / `0.6819` | `0.2098` / `0.6865` | `0.4682` / `0.3232` | `42.2 ms` (~24 FPS) | `1,490 MB` |

**Kết quả & phân tích rút ra (chi tiết đầy đủ tại [bao_cao_pix2pix_tao_sinh_anh.md](bao_cao_pix2pix_tao_sinh_anh.md)):**
1. **Ablation 1 (`cGAN + L1` vs `L1-only`):** Nhánh PatchGAN vừa làm **sắc nét biên vật thể rõ rệt** vừa đóng vai trò **điều chuẩn cấu trúc** (`L1-only` bão hòa/overfit sớm ngay ở epoch 25, trong khi `cGAN+L1` tiếp tục cải thiện đến epoch 170), giúp giảm `6.2%` `AbsRel` direct và tăng `+3.4%` $\delta_1$ mà không tăng latency khi suy luận.
2. **Ablation 2 (`256×256` vs `512×512`):** Trên dữ liệu có giám sát nhỏ (`715` ảnh train), tăng lên `512×512` làm tăng `2.5×` độ trễ và `+43%` VRAM nhưng tổng quát hóa hơi kém hơn trên tập test → **`256×256` (`cGAN+L1`) là điểm tối ưu Pareto**.
3. **Cross-Domain Shift (`NYU → KITTI`):** Dự đoán `direct` bị kẹt trong `[0, 10 m]` (`AbsRel = 0.8046`), sau căn chỉnh vẫn còn `AbsRel = 0.4418` và nhận nhầm bầu trời sáng thành bề mặt gần — làm rõ ranh giới giữa cGAN supervised từ đầu và các mô hình Diffusion/Flow Matching tiền huấn luyện.
4. **Bộ 3 hình trực quan đã tạo sẵn cho báo cáo/slide:** [pix2pix_training_curves.png](../eval/results/pix2pix_training_curves.png), [pix2pix_qualitative_comparison.png](../eval/results/pix2pix_qualitative_comparison.png), và [pix2pix_kitti_cross_domain.png](../eval/results/pix2pix_kitti_cross_domain.png).

---

## 5. Chi tiết Hạng mục 4 — Tích hợp Hệ sinh thái MLOps Production

Bên cạnh yêu cầu mô hình tạo sinh, tôi đã thiết kế và áp dụng toàn diện quy trình **MLOps** xuyên suốt vòng đời dự án (từ quản lý cấu hình, theo dõi thí nghiệm, CI/CD đến đóng gói triển khai và giám sát dịch chuyển dữ liệu):

| Trụ cột MLOps | Công cụ triển khai | Kết quả đã xác minh thực tế |
| :--- | :--- | :--- |
| **Quản lý cấu hình & Tái lập** | **Hydra + OmegaConf** (`configs/`), [pyproject.toml](../pyproject.toml) | Tách YAML phân cấp (`data/`, `model/`, `training/`, `tracking/`, `experiment/`). Chạy mọi ablation chỉ bằng 1 tham số `experiment=cgan_l1 \| l1_only \| cgan_l1_512`; tự lưu snapshot `train_config.yaml` theo từng checkpoint. |
| **Theo dõi & Gỡ lỗi mô hình** | **Weights & Biases** + **TensorBoard** + **PyTorch Profiler** ([train.py](../models/pix2pix/train.py)) | Log tự động loss, val metrics và lưới ảnh RGB/GT/Pred từng epoch (có cơ chế fallback `offline` an toàn khi không có `WANDB_API_KEY`); xuất trace PyTorch Profiler tại `profiler_logs/pix2pix_nyu_256/`. |
| **Pipeline & Version hóa** | **DVC** ([dvc.yaml](../dvc.yaml)) | Khai báo đầy đủ DAG 5 bước tái lập (`prepare_data` → `train_pix2pix` → `infer_pix2pix` → `evaluate_pix2pix` → `monitor_drift`). |
| **Tự động hóa Cloud GPU** | `google-colab-cli 0.8.1` (`.venv` Python 3.12) + [scripts/colab_sync.py](../scripts/colab_sync.py) | CLI riêng cho phép tự đóng gói source (`~168 KB`), cấp phát GPU L4 Colab Pro, đồng bộ code, chạy Hydra training/inference, kéo checkpoint & CSV về máy, xuất log thành [colab_pro_run_log.ipynb](../models/pix2pix/colab_pro_run_log.ipynb) và tự tắt VM tiết kiệm Compute Units. |
| **Kiểm thử & CI/CD** | **Pytest + Coverage**, **Ruff**, **Pre-commit**, **GitHub Actions (CI + Docker + CML)** | • **17/17 unit tests PASSED** trong `tests/`, tổng độ phủ **74%** (`api/app.py` **93%**, `networks.py` **95%**, `train.py` **79%**, `drift_monitor.py` **73%**).<br>• `ruff check`: **0 lỗi**; hook `.pre-commit-config.yaml` tự chặn file `> 2 MB` và tự định dạng code.<br>• 3 workflow tự động tại `.github/workflows/`: [ci.yml](../.github/workflows/ci.yml) (Python 3.10 & 3.12), [docker.yml](../.github/workflows/docker.yml) (build image & kiểm tra `/health`), [cml_eval.yml](../.github/workflows/cml_eval.yml) (tự tạo bảng Markdown metric & drift trên GitHub Summary). |
| **Triển khai API & Tối ưu ONNX** | **FastAPI + Pydantic** ([api/app.py](../api/app.py)), [Dockerfile](../Dockerfile), [export_onnx.py](../models/pix2pix/export_onnx.py) | • API hỗ trợ `/health`, `/predict` (nạp cả `.pt` & `.onnx`, trả thống kê độ sâu, ảnh colormap base64 và cảnh báo drift trực tuyến), `/metrics` (đo latency p95 & đếm yêu cầu).<br>• **Benchmark ONNX CPU** ([onnx_benchmark.json](../eval/results/onnx_benchmark.json)): PyTorch FP32 `232.9 ms` (`4.29 FPS`) → **ONNX Runtime FP32 `99.6 ms` (`10.04 FPS`, tăng tốc `2.34×`, sai lệch `0.000002 m`)**; **INT8 Quantization `102.9 ms` (`2.26×`, sai số trung bình `2.7 mm`)**. |
| **Giám sát Dịch chuyển Dữ liệu** | **KS-test 2 mẫu + Pydantic** ([monitoring/drift_monitor.py](../monitoring/drift_monitor.py)) | Đo định lượng **Covariate Shift & Prediction Drift** giữa NYU Test (200 ảnh) và KITTI Test (200 ảnh): phát hiện **`11/11` đặc trưng dịch chuyển mạnh ($p < 0.002$)** (`aspect_ratio KS=1.00`, `edge_density KS=0.65`, `pred_depth_mean` kẹt tại `2.58 m ± 0.24 m`) — lưu tại [drift_pix2pix_nyu_test_vs_pix2pix_kitti_test.json](../monitoring/reports/drift_pix2pix_nyu_test_vs_pix2pix_kitti_test.json) & [biểu đồ](../monitoring/reports/drift_pix2pix_nyu_test_vs_pix2pix_kitti_test.png). |

---

## 6. Công việc Còn lại & Kế hoạch Hoàn thiện

1. **Xây dựng ứng dụng Demo trực quan (`demo/app.py`):** Giao diện **Gradio** cho phép tải ảnh thực tế, chọn mô hình ước lượng độ sâu (chạy trực tiếp bằng checkpoint `pix2pix_nyu_256/best.pt` hoặc bản ONNX đã xuất, mở rộng chọn thêm mô hình pretrained), hiển thị bản đồ độ sâu và **tái dựng đám mây điểm 3D (3D Point Cloud)** tương tác bằng `Plotly Scatter3d` theo mô hình camera lỗ kim; quay video dự phòng 30–60 giây.
2. **Tổng hợp bảng định lượng toàn nhóm:** Khi Mạnh (Marigold), Quang (DepthFM) và Hương (Lotus-G/D & Depth Anything V2) đẩy `preds/` lên theo đúng Data Contract, chạy chung `python eval/evaluate.py` để hoàn thiện bảng so sánh 5 mô hình cho báo cáo và slide cuối kỳ.
