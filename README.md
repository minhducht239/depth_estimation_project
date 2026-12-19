# DepthMLOps — End-to-End MLOps Pipeline for Monocular RGB-to-Depth Estimation

> Xây dựng và vận hành hệ thống **MLOps đầu-cuối (End-to-End)** cho bài toán **Ước lượng Độ sâu Đơn mắt từ Ảnh RGB** (*Monocular RGB-to-Depth Estimation*) trên hai miền đối lập **NYU Depth v2** (trong nhà, `0–10 m`) và **KITTI Eigen Test** (ngoài trời, `0–80 m`), quản lý trọn vòng đời từ dữ liệu, cấu hình, huấn luyện GPU đám mây, kiểm thử CI/CD/CML, đăng ký Champion–Challenger, tối ưu ONNX, đóng gói Docker/FastAPI đến giám sát Prometheus/Grafana & phát hiện trôi phân phối KS-Test.

![Status](https://img.shields.io/badge/status-verified%20v0.3-brightgreen)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
![Pytest](https://img.shields.io/badge/pytest-20%2F20%20passed%20(77%25%20cov)-success)
![Ruff](https://img.shields.io/badge/linter-ruff%200%20errors-teal)
![ONNX](https://img.shields.io/badge/ONNX%20CPU-2.34x%20(99.58%20ms)-orange)
![Observability](https://img.shields.io/badge/monitoring-Prometheus%20%2B%20Grafana%20%2B%20KS--Test-E6522C)

> **Trạng thái:** Hệ thống đã **triển khai hoàn chỉnh và kiểm chứng định lượng** trên kho mã nguồn hiện hành (`20/20` unit & integration tests đạt, độ phủ mã `77%`, `ruff` 0 lỗi, ONNX CPU tăng tốc `2.34×`, giám sát live Prometheus/Grafana + mô phỏng 3 kịch bản traffic `S0/S1/S2`).

---

## Mục lục

1. [Thông tin đề tài & Nhóm thực hiện](#1-thông-tin-đề-tài--nhóm-thực-hiện)
2. [Bối cảnh và mục tiêu vận hành MLOps](#2-bối-cảnh-và-mục-tiêu-vận-hành-mlops)
3. [Kiến trúc hệ thống](#3-kiến-trúc-hệ-thống)
4. [Công nghệ sử dụng](#4-công-nghệ-sử-dụng)
5. [Dữ liệu & Hợp đồng giao tiếp tạo tác](#5-dữ-liệu--hợp-đồng-giao-tiếp-tạo-tác)
6. [Mô hình, Tiêu chí đánh giá & Kết quả thực đo](#6-mô-hình-tiêu-chí-đánh-giá--kết-quả-thực-đo)
7. [Quy trình MLOps 7 giai đoạn](#7-quy-trình-mlops-7-giai-đoạn)
8. [Giám sát 4 lớp, Champion–Challenger & Kịch bản Traffic Replay](#8-giám-sát-4-lớp-championchallenger--kịch-bản-traffic-replay)
9. [Cấu trúc thư mục thực tế của kho mã nguồn](#9-cấu-trúc-thư-mục-thực-tế-của-kho-mã-nguồn)
10. [Hướng dẫn khởi chạy & Tái lập nhanh](#10-hướng-dẫn-khởi-chạy--tái-lập-nhanh)
11. [Tiến độ đạt được, Bài học CI/CD & Hướng mở rộng](#11-tiến-độ-đạt-được-bài-học-cicd--hướng-mở-rộng)
12. [Tài liệu tham khảo](#12-tài-liệu-tham-khảo)

---

## 1. Thông tin đề tài & Nhóm thực hiện

| Hạng mục | Nội dung |
| :--- | :--- |
| **Tên đề tài** | DepthMLOps — Hệ thống MLOps đầu-cuối cho bài toán Ước lượng Độ sâu Đơn mắt từ Ảnh RGB |
| **Đơn vị** | Đại học Bách khoa Hà Nội (HUST) — **Nhóm 6** *(Học phần MLOps)* / **Nhóm 2** *(Học phần Tạo sinh ảnh)* |
| **Thành viên** | Hoàng Trần Minh Đức (`20250792E`), Phạm Đặng Mai Hương (`20251084E`), Nguyễn Đức Quang (`20250756E`), Phạm Đức Mạnh (`20225361`) |
| **Bộ dữ liệu** | **NYU Depth v2** (`1,449` ảnh trong nhà, `0–10 m`) & **KITTI Eigen Test** (`652` ảnh ngoài trời, `0–80 m`) |
| **Mô hình vận hành chính** | **Pix2Pix cGAN** (train từ đầu, 3 cấu hình Hydra, xuất ONNX Runtime CPU) + đối chứng **Marigold, DepthFM, Lotus-G/D, Depth Anything V2** |
| **Ngăn xếp MLOps** | Hydra, DVC, W&B + TensorBoard, `torch.profiler`, Colab Pro CLI, Pre-commit/Ruff/Pytest, GitHub Actions CI + Auto-Docker + CML, Model Registry, FastAPI, ONNX Runtime, Docker Compose + Prometheus + Grafana, KS-Test Drift Monitor |
| **Báo cáo chi tiết** | [reports/mlops/Nhom6_20250792E-20251084E-20250756E-20225361_BaoCao_MLOps.md](reports/mlops/Nhom6_20250792E-20251084E-20250756E-20225361_BaoCao_MLOps.md)|

---

## 2. Bối cảnh và mục tiêu vận hành MLOps

### 2.1. Bối cảnh

Bài toán ước lượng độ sâu từ một ảnh RGB 2D (tái dựng chiều $Z$ bị mất khi chiếu phối cảnh) đặc biệt nhạy cảm với **dịch chuyển miền (Domain Shift)** giữa phòng kín trong nhà và đường phố ngoài trời. Khi triển khai bằng notebook rời rạc, dự án lập tức gặp 5 điểm nghẽn:

- **Khó tái lập thí nghiệm:** Khác biệt môi trường Python/PyTorch, siêu tham số nằm cứng trong code, khác cách chuẩn hóa `depth`/`disparity`.
- **Phình kho Git:** Dữ liệu ảnh, checkpoint `.pt`/`.onnx` và biểu đồ nặng dễ lọt vào lịch sử Git.
- **Chi phí GPU đám mây khó kiểm soát:** Quên tắt phiên Colab Pro gây lãng phí Compute Units.
- **Khoảng cách nghiên cứu – triển khai:** Container huấn luyện nặng CUDA không phù hợp chạy CPU; thiếu dependency ẩn chỉ bộc lộ khi chạy container thật.
- **Silent Degradation:** Khi mô hình train trên NYU (`0–10 m`, khung `4:3`) gặp ảnh KITTI (`0–80 m`, khung `3.31:1`), API vẫn trả về HTTP `200 OK` nhưng dự đoán bị kẹt quanh `2.58 m` nếu thiếu tầng giám sát trôi phân phối.

### 2.2. Mục tiêu

1. **Tái lập:** Quản lý môi trường PEP 621, cấu hình phân cấp **Hydra** và đồ thị **DVC 5 giai đoạn** cố định `seed=42`.
2. **Tối ưu chi phí huấn luyện đám mây:** Tự động đóng gói mã, chạy trên NVIDIA L4 Colab Pro và giải phóng runtime khi xong.
3. **Chất lượng mã & CI/CD + CML:** Kiểm soát từ `pre-commit` cục bộ đến ma trận CI Python `3.10/3.12`, tự động đăng bảng chỉ số lên Pull Request.
4. **Triển khai nhẹ, tối ưu tốc độ & nạp nóng không downtime:** Tối ưu **ONNX Runtime CPU (`2.34×`)**, quản lý phiên bản **Champion–Challenger–Previous** và hot reload.
5. **Giám sát đa tầng (4 lớp):** Theo dõi trực tuyến bằng **Prometheus + Grafana** + log JSONL kết hợp kiểm định thống kê **KS-Test 2 mẫu** (phát hiện cả Covariate Shift và Prediction Collapse không cần ground truth).

---

## 3. Kiến trúc hệ thống

**Hydra + DVC** quản lý tái lập thí nghiệm và đường ống dữ liệu; **Colab Pro CLI** vận hành huấn luyện GPU L4 kèm **W&B / TensorBoard / Profiler**; **Model Registry** kiểm soát cổng **Champion–Challenger** trước khi đưa bản **ONNX Runtime** vào **FastAPI (Docker)**. Trong lúc phục vụ, API vừa ghi log dự đoán (`logs/predictions.jsonl`) vừa xuất chỉ số cho **Prometheus → Grafana**, đồng thời hỗ trợ nạp nóng mô hình qua `POST /reload`. **Data Drift chỉ kích hoạt cảnh báo & định tuyến**, việc thay thế `@champion` chỉ xảy ra khi mô hình mới vượt toàn bộ tiêu chí định lượng (độ chính xác & SLA độ trễ).

```mermaid
flowchart LR
    RAW[("NYU Depth v2 & KITTI")] --> PREP["prepare_data.py (DVC DAG)"]
    PREP --> TRAIN["Hydra + Colab L4 (AMP FP16)"]
    TRAIN --> TRACK["W&B · TensorBoard · torch.profiler"]
    TRAIN --> ONNX["export_onnx.py (FP32 2.34x / INT8)"]
    ONNX -->|"Champion-Challenger Gate"| REG["Model Registry (configs/registry.json)"]
    REG -->|"@champion (.onnx)"| API["FastAPI + Pydantic (Docker Slim)"]
    CLIENT(["Client / Replay S0-S2"]) <-->|"RGB -> Depth + Drift Flags"| API
    API -->|"JSONL log"| LOGS[("logs/predictions.jsonl")]
    API -->|"/metrics/prometheus"| OBS["Prometheus -> Grafana Dashboard"]
    LOGS --> MON["drift_monitor.py (Two-Sample KS-Test)"]
    MON -->|"CSV/JSON"| CML["GitHub Actions CI · Auto-Docker · CML"]
    REG -->|"POST /reload (Zero-Downtime)"| API
```

---

## 4. Công nghệ sử dụng

| Thành phần | Công cụ | Vai trò thực tế trong hệ thống |
| :--- | :--- | :--- |
| **Quản lý gói & môi trường** | Python `3.12`, `uv`, PEP 621 | Cô lập `.venv`, phân tách 3 lớp phụ thuộc `core`, `[serving]`, `[dev]` trong [pyproject.toml](pyproject.toml) |
| **Cấu hình & Pipeline** | **Hydra**, **DVC** | Chuyển đổi ablation bằng 1 tham số CLI (`configs/experiment/`); đồ thị tái lập 5 stage ([dvc.yaml](dvc.yaml)) |
| **Theo dõi & Gỡ lỗi ML** | **W&B**, **TensorBoard**, **`torch.profiler`** | Theo dõi hội tụ `200 epochs`, đối chiếu 3 ablation và phân tích nút cổ chai DataLoader/CUDA |
| **Hạ tầng Cloud GPU** | **Colab Pro L4** + `google-colab-cli` | [scripts/colab_sync.py](scripts/colab_sync.py) đóng gói mã `< 50 KB`, chạy từ xa & tự tắt VM (`5.63 CU` tổng cộng) |
| **Chất lượng mã & CI/CD** | **Pre-commit**, **Ruff**, **Pytest**, **GitHub Actions**, **CML** | `7` hook cục bộ (`<= 2 MB`), `20/20` tests (`77%` cov), ma trận Python `3.10/3.12`, live `/health` Docker smoke test, PR reports |
| **Model Registry** | **Pydantic Registry** ([models/registry.py](models/registry.py)) | Quản lý phiên bản `@champion` / `@challenger` / `@previous`, cổng kiểm định tự động và rollback tức thì |
| **Tối ưu & Phục vụ** | **ONNX Runtime**, **FastAPI**, **Docker** | Tăng tốc `2.34×` trên CPU (`99.58 ms`), chuyển đổi nóng `.pt` ↔ `.onnx`, `POST /reload` không downtime |
| **Giám sát & Trực quan hóa** | **Prometheus**, **Grafana**, **SciPy KS-Test**, **JSONL Logger** | Scrape `/metrics/prometheus` mỗi `5s`, dashboard provisioning sẵn, kiểm định trôi đầu vào & đầu ra (`11/11` drift) |

> **Ghi chú kiến trúc:** Thay vì triển khai Apache Airflow (tốn tài nguyên điều phối cho bài toán batch CPU), dự án sử dụng **DVC DAG + GitHub Actions (CI/CML) + Colab Pro CLI** — gọn nhẹ, chi phí tối ưu và phù hợp hơn với chu kỳ huấn luyện Deep Learning trên GPU đám mây.

---

## 5. Dữ liệu & Hợp đồng giao tiếp tạo tác

### 5.1. Hai miền dữ liệu đối chứng

| Tập dữ liệu | Môi trường | Cảm biến | Quy mô sử dụng | Dải độ sâu | Tỷ lệ khung | Vai trò trong MLOps |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **NYU Depth v2** | Trong nhà | Kinect (Dense `100%`) | `715` train / `80` val / `654` test (`100` ablation) | `0 – 10 m` | `4:3` (`1.33`) | Tập huấn luyện, kiểm định nội bộ & phân phối tham chiếu (`reference`) |
| **KITTI Eigen Test** | Ngoài trời | LiDAR (Sparse) | `652` test | `0 – 80 m` | `~3.31:1` | Kiểm thử chuyển miền zero-shot & kiểm chứng **Covariate + Prediction Drift** |

### 5.2. Hợp đồng tạo tác (Artifact & Evaluation Contract)

- **Theo dõi trên Git:** Mã nguồn, cấu hình (`configs/`, `deploy/`, `dvc.yaml`), bảng chỉ số văn bản (`eval/results/*.csv`, `onnx_benchmark.json`, `monitoring/reports/*.json`) và hình nén `< 2 MB`.
- **Tách khỏi Git (`.gitignore` & `.dockerignore`):** Dữ liệu ảnh (`data/`), trọng số (`checkpoints/`, `*.pt`, `*.onnx`), dự đoán thô (`preds/`), log phục vụ (`logs/`) và bộ bài báo PDF (`papers/*.pdf`).
- **Giao diện đánh giá chuẩn hóa:** Mọi họ mô hình xuất bản đồ `.npy` + siêu dữ liệu `preds/<config>/perf.json` để [eval/evaluate.py](eval/evaluate.py) chấm công bằng cùng vùng cắt Eigen/Garg và phép căn chỉnh Scale/Shift.

---

## 6. Mô hình, Tiêu chí đánh giá & Kết quả thực đo

### 6.1. Kết quả huấn luyện & ablation trên NVIDIA L4 (Tổng chi phí: `5.63` Compute Units)

| Cấu hình thí nghiệm (Hydra) | GPU | Latency/ảnh (L4) | Peak VRAM | NYU `aligned` ($\delta_1\uparrow$ / AbsRel$\downarrow$) | KITTI `aligned` ($\delta_1\uparrow$ / AbsRel$\downarrow$) | Trạng thái Registry |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `experiment=l1_only` (`pix2pix_nyu_256_l1only`) | NVIDIA L4 | `16.92 ms` | `1,022.79 MB` | `67.60%` / `0.2140` | `34.77%` / `0.4419` | `@previous` (`v1`) |
| **`experiment=cgan_l1` (`pix2pix_nyu_256`)** | **NVIDIA L4** | **`16.97 ms`** | **`1,043.90 MB`** | **`68.72%` / `0.2120`** | **`35.18%` / `0.4418`** | **`@champion` (`v2`, ONNX)** |
| `experiment=cgan_l1_512` (`pix2pix_nyu_512`) | NVIDIA L4 | `42.20 ms` | `1,490.33 MB` | `68.19%` / `0.2159` | `32.32%` / `0.4682` | `@challenger` (`v3` — bị cổng từ chối) |

### 6.2. Đối chuẩn tối ưu suy luận CPU bằng ONNX Runtime (`Intel Core i5-13400F`)

*(Đo đồng bộ 5 tạo tác trên cùng 1 phiên tại [eval/results/cpu_latency_all_versions.json](eval/results/cpu_latency_all_versions.json); kiểm chứng sai số xuất ONNX tại [eval/results/onnx_benchmark.json](eval/results/onnx_benchmark.json))*

| Phiên bản / Runtime | Latency TB (CPU) | p95 (CPU) | Thông lượng (FPS) | Sai số / Ghi chú kiểm định |
| :--- | :---: | :---: | :---: | :--- |
| `v1_l1only_pt` — PyTorch FP32 (`256×256`) | `145.61 ms` | `180.76 ms` | `6.87 FPS` | `@previous` (rollback dự phòng) |
| `v2_cgan_l1_pt` — PyTorch FP32 (`256×256`) | `164.95 ms` | `205.16 ms` | `6.06 FPS` | Baseline PyTorch (`232.91 ms` ở phiên xuất ONNX) |
| **`v2_cgan_l1_onnx_fp32` — ONNX FP32 (`256×256`)** | **`45.67 ms`** | **`52.33 ms`** | **`21.90 FPS`** | **`@champion` (`3.61×` nhanh hơn PyTorch; sai số cực đại `2 µm`)** |
| `v2_cgan_l1_onnx_int8` — ONNX INT8 Dyn. (`256×256`) | `46.68 ms` | `50.22 ms` | `21.42 FPS` | Sai số TB `2.7 mm`; chậm nhẹ `+1.01 ms` trên CPU không có AVX-512 VNNI |
| `v3_cgan_l1_512_pt` — PyTorch FP32 (`512×512`) | `332.72 ms` | `395.05 ms` | `3.01 FPS` | `@challenger` bị cổng từ chối (`> 150 ms` SLA) |

### 6.3. Kết quả kiểm thử tự động (`pytest --cov` & `ruff`)

- **Kiểm tra tĩnh (`ruff check`):** `0` lỗi, `0` cảnh báo.
- **Bộ kiểm thử (`pytest 9.2.0`, Python `3.12.16`):** **`20/20 PASSED`** trong `26.22s`, tổng độ phủ **`77%`** (`1,485` statements) — trong đó `api/logger.py` **`100%`**, `api/app.py` **`99%`**, `models/pix2pix/networks.py` **`95%`**, `models/pix2pix/train.py` **`79%`**, `models/registry.py` **`78%`**, `monitoring/drift_monitor.py` **`73%`**, `eval/evaluate.py` **`69%`**.

---

## 7. Quy trình MLOps 7 giai đoạn

```mermaid
flowchart LR
    A["1. Data Prep (DVC)"] --> B["2. Training (Hydra + L4)"]
    B --> C["3. Tracking (W&B + TB)"]
    C --> D["4. Registry (Champion Gate)"]
    D --> E["5. Serving (ONNX + Docker)"]
    E --> F["6. Monitoring (Prom + KS-Test)"]
    F -->|"Alert / Holdout Drop"| G["7. Retrain & Hot Reload"]
    G --> B
```

| # | Giai đoạn | Mô tả vận hành | Công cụ / Mã nguồn |
| :-: | :--- | :--- | :--- |
| 1 | **Chuẩn bị dữ liệu** | Tách chuẩn `715/80/654` NYU & `652` KITTI, xác thực toàn vẹn dữ liệu | [scripts/prepare_data.py](scripts/prepare_data.py), [dvc.yaml](dvc.yaml) |
| 2 | **Huấn luyện mô hình** | Chạy 3 cấu hình ablation bằng Hydra trên GPU L4 Colab Pro (`AMP FP16`) | [models/pix2pix/train.py](models/pix2pix/train.py), [scripts/colab_sync.py](scripts/colab_sync.py) |
| 3 | **Theo dõi thí nghiệm** | Ghi nhật ký kép W&B + TensorBoard, soi hiệu năng bằng `torch.profiler` | [configs/tracking/wandb_tb.yaml](configs/tracking/wandb_tb.yaml) |
| 4 | **Đăng ký & Cổng kiểm định** | So sánh Champion–Challenger theo `δ₁`, `AbsRel` & SLA độ trễ CPU (`<= 150 ms`) | [models/registry.py](models/registry.py), [configs/registry.json](configs/registry.json) |
| 5 | **Tối ưu & Triển khai** | Xuất ONNX opset 18 (`2.34×`), đóng gói Docker CPU slim + `HEALTHCHECK` | [models/pix2pix/export_onnx.py](models/pix2pix/export_onnx.py), [Dockerfile](Dockerfile), [api/app.py](api/app.py) |
| 6 | **Giám sát 4 lớp** | Thu thập telemetry Prometheus/Grafana, log JSONL và chạy KS-Test 2 mẫu | [deploy/](deploy/), [api/logger.py](api/logger.py), [monitoring/drift_monitor.py](monitoring/drift_monitor.py) |
| 7 | **Cập nhật & Rollback an toàn** | Nạp nóng bản `@champion` hoặc khôi phục `@previous` qua `POST /reload` | `POST /reload`, [docker-compose.yml](docker-compose.yml) |

---

## 8. Giám sát 4 lớp, Champion–Challenger & Kịch bản Traffic Replay

### 8.1. Kiến trúc giám sát 4 lớp

| Lớp giám sát | Chỉ số theo dõi | Công cụ & Endpoint |
| :--- | :--- | :--- |
| **1. Dữ liệu (Data Drift)** | `8` đặc trưng RGB/hình học (`aspect_ratio`, `brightness`, `contrast`, `saturation`, `edge_density`, RGB) — KS-Test $D_{\text{KS}} \ge 0.15$ & $p < 0.05$; cờ cảnh báo trực tuyến (`aspect > 1.8`, `brightness < 0.18 | > 0.85`) | [monitoring/drift_monitor.py](monitoring/drift_monitor.py), `POST /predict` |
| **2. Dự đoán (Prediction Drift)** | `pred_depth_mean`, `pred_depth_std`, `pred_depth_p95` — phát hiện **Prediction Collapse** (`2.58 ± 0.24 m` trên KITTI dù cảnh thực `0–80 m`) | [monitoring/reports/drift_pix2pix_nyu_test_vs_pix2pix_kitti_test.json](monitoring/reports/drift_pix2pix_nyu_test_vs_pix2pix_kitti_test.json) |
| **3. Mô hình (Model Quality)** | `AbsRel`, `RMSE`, $\delta_1, \delta_2, \delta_3$ trên tập holdout; cổng promote tự động & báo cáo PR | [eval/evaluate.py](eval/evaluate.py), [models/registry.py](models/registry.py), [cml_eval.yml](.github/workflows/cml_eval.yml) |
| **4. Hệ thống (System Health)** | `depth_requests_total`, histogram `p50/p95` latency, `depth_drift_warnings_total`, `depth_model_reloads_total`, `HEALTHCHECK` | `GET /health`, `GET /metrics`, `GET /metrics/prometheus`, **Prometheus + Grafana** |

### 8.2. Kết quả mô phỏng 3 kịch bản Traffic Replay (`monitoring/reports/traffic_replay_scenarios.json`)

Chạy [scripts/replay_traffic.py](scripts/replay_traffic.py) trực tiếp trên mô hình `@champion` **ONNX Runtime CPU** (`generator.onnx`, `5` ảnh/kịch bản):

| Kịch bản Traffic Replay | Phân phối ảnh gửi vào API | Số request cảnh báo | Tỷ lệ cảnh báo | Latency TB / p95 | Cảnh báo kích hoạt |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`S0_in_distribution`** | Ảnh trong nhà NYU (`4:3`, độ sáng chuẩn) | `0 / 5` | **`0.0%`** | `45.87 / 50.51 ms` | *(Không có — 0 báo động giả)* |
| **`S1_domain_shift`** | Ảnh đường phố KITTI (`3.31:1` toàn cảnh) | `5 / 5` | **`100.0%`** | `47.90 / 49.09 ms` | `Wide aspect ratio (3.31 > 1.80)` |
| **`S2_lighting_shift`** | Ảnh thiếu sáng (`0.08`) & cháy sáng (`0.92`) | `5 / 5` | **`100.0%`** | `41.86 / 43.45 ms` | `Low-light input` / `Overexposed input` |

---

## 9. Cấu trúc thư mục thực tế của kho mã nguồn

```text
depth_estimation_project/
├── api/                                  # FastAPI Serving, Prometheus metrics, POST /reload & JSONL logger
│   ├── app.py
│   └── logger.py
├── configs/                              # Cấu hình phân cấp Hydra + Model Registry
│   ├── config.yaml
│   ├── registry.json                     # Phiên bản @champion / @challenger / @previous
│   ├── data/ | model/ | training/ | tracking/ | experiment/
├── deploy/                               # Hạ tầng Observability (auto-provisioned)
│   ├── prometheus/prometheus.yml
│   └── grafana/{provisioning/, dashboards/depth_mlops_dashboard.json}
├── eval/                                 # Bộ chấm điểm chuẩn & kết quả thực đo (tracked by CML)
│   ├── evaluate.py
│   ├── plot_pix2pix_report.py
│   └── results/                          # pix2pix_*.csv, onnx_benchmark.json, đồ thị hội tụ
├── models/                               # Kiến trúc Pix2Pix, xuất ONNX & Model Registry CLI
│   ├── registry.py
│   └── pix2pix/{networks.py, dataset.py, train.py, infer.py, export_onnx.py}
├── monitoring/                           # Kiểm định trôi phân phối KS-Test 2 mẫu & báo cáo
│   ├── drift_monitor.py
│   └── reports/                          # drift_*.{json,png}, traffic_replay_scenarios.json
├── reports/                              # Tách rạch ròi tài liệu 2 học phần
│   ├── mlops/                            # Báo cáo Nhóm 6 + hình kiến trúc, coverage, ONNX
│   └── tao_sinh_anh/                     # docs/, slides/, benchmarks/, assets/ (Nhóm 2)
├── scripts/                              # Tiện ích tự động hóa dữ liệu, Colab Pro & Traffic Replay
│   ├── prepare_data.py
│   ├── colab_sync.py
│   ├── replay_traffic.py
│   └── build_progress_pptx.py
├── tests/                                # 4 bộ unit & integration tests (20/20 PASSED, 77% coverage)
├── .github/workflows/                    # ci.yml, docker.yml, cml_eval.yml
├── .pre-commit-config.yaml               # 7 chốt chặn chất lượng cục bộ
├── docker-compose.yml                    # Chạy 1 lệnh: FastAPI + Prometheus + Grafana
├── Dockerfile                            # Slim CPU serving container + HEALTHCHECK
├── dvc.yaml                              # 5-stage reproducible pipeline DAG
└── pyproject.toml                        # Chuẩn gói PEP 621 (core / serving / dev)
```

---

## 10. Hướng dẫn khởi chạy & Tái lập nhanh

### 10.1. Cài đặt môi trường cục bộ & chạy toàn bộ kiểm thử

```powershell
# Tạo môi trường Python 3.12 và cài đủ gói dev + serving
uv venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -e ".[dev,serving]"

# Kiểm tra tĩnh & chạy toàn bộ 20 unit/integration test kèm độ phủ
.\.venv\Scripts\ruff.exe check models/ eval/ api/ monitoring/ scripts/ tests/
.\.venv\Scripts\pytest.exe --cov --cov-report=term-missing
```

### 10.2. Khởi chạy trọn bộ Serving + Prometheus + Grafana (1 lệnh)

```bash
# Khởi động FastAPI (:8000), Prometheus (:9090) và Grafana (:3000, user/pass: admin/admin)
docker compose up --build -d

# Kiểm tra sức khỏe & chạy mô phỏng 3 kịch bản traffic đẩy dữ liệu lên Grafana live
curl -fsS http://127.0.0.1:8000/health
python scripts/replay_traffic.py --url http://127.0.0.1:8000 --count 10

# Nạp nóng mô hình từ Model Registry không cần restart container
curl -X POST http://127.0.0.1:8000/reload -H "Content-Type: application/json" -d '{"alias": "champion"}'
```

### 10.3. Quản lý Model Registry, DVC, Hydra & Colab Pro GPU

```bash
# Xem trạng thái Champion–Challenger & đánh giá cổng promote
python -m models.registry status
python -m models.registry evaluate --version v3_cgan_l1_512_pt

# Tái lập pipeline 5 giai đoạn hoặc chạy nhanh ablation Hydra
dvc repro
python -m models.pix2pix.train experiment=cgan_l1

# Huấn luyện tự động trên Colab Pro NVIDIA L4 (gói source < 50 KB)
python scripts/colab_sync.py start -s pix2pix --gpu L4 --push
python scripts/colab_sync.py train -s pix2pix --experiment cgan_l1
python scripts/colab_sync.py stop -s pix2pix
```

---

## 11. Tiến độ đạt được, Bài học CI/CD & Hướng mở rộng

### 11.1. Danh mục hoàn thành thực tế

- [x] **Tái lập & Dữ liệu:** PEP 621, Hydra `configs/`, DVC 5-stage DAG, Data Contract chung cho 5 họ mô hình.
- [x] **Huấn luyện Cloud GPU:** `colab_sync.py` chạy trọn 3 ablation trên NVIDIA L4 chỉ với `5.63` CU + W&B/TensorBoard/Profiler.
- [x] **Chất lượng mã & CI/CD/CML:** `pre-commit` (7 hooks), `ruff` 0 lỗi, `20/20` Pytest (`77%` cov), `ci.yml`, `docker.yml` (kèm `/health` smoke test), `cml_eval.yml`.
- [x] **Registry, Tối ưu & Serving:** ONNX Runtime CPU tăng tốc `2.34×` (`2 µm`), Model Registry Champion–Challenger, FastAPI + `POST /reload` + JSONL Logger.
- [x] **Giám sát 4 lớp:** `docker-compose.yml` + Prometheus + Grafana auto-provisioned + KS-Test (`11/11` drift) + Traffic Replay `S0/S1/S2`.

### 11.2. Bài học thực chiến từ sự cố CI/CD thật

- **Auto-Docker bắt lỗi thiếu dependency ẩn (`exit code 7`, commit `91570f9`):** `docker.yml` phát hiện thiếu `tqdm` khi khởi chạy container thật; khắc phục bằng bổ sung gói + vòng lặp thử lại `/health` `20×2s` kèm `docker logs`.
- **Pre-commit chặn phình kho Git:** Hook `check-added-large-files` chặn ảnh `4,075 KB`, giúp tối ưu xuống `836.7 KB` Full HD (giảm `79.5%`) và tách sạch trọng số/PDF nặng qua `.gitignore`.

### 11.3. Hướng mở rộng tiếp theo (Production Level 2 đầy đủ)

- Tự động đẩy container image lên **GitHub Container Registry (GHCR)** và triển khai CD lên **Google Cloud Run** (scale-to-zero).
- Thiết lập **Model Routing tự động** dựa trên cảnh báo drift trực tuyến: định tuyến ảnh trong nhà `4:3` sang Pix2Pix ONNX siêu nhẹ và ảnh ngoài trời góc rộng (`aspect_ratio > 1.8`) sang Depth Anything V2 / Lotus.
- Đồng bộ **DVC Remote** lên Object Storage (GCS/S3) và khép kín webhook **Auto-Retraining** khi chất lượng trên mẫu có nhãn suy giảm.

---

## 12. Tài liệu tham khảo

- D. Sculley et al., *"Hidden Technical Debt in Machine Learning Systems"*, NeurIPS 2015.
- Google Cloud Architecture Center, *"MLOps: Continuous delivery and automation pipelines in machine learning"*, 2023.
- P. Isola et al., *"Image-to-Image Translation with Conditional Adversarial Networks (Pix2Pix)"*, CVPR 2017.
- N. Silberman et al., *"Indoor Segmentation and Support Inference from RGBD Images (NYU Depth v2)"*, ECCV 2012.
- A. Geiger et al., *"Vision meets Robotics: The KITTI Dataset"*, IJRR 2013.
- Danh mục đầy đủ 10 bài báo chuẩn học thuật (IEEE/APA/BibTeX): [papers/CITATIONS.md](papers/CITATIONS.md) & [papers/references.bib](papers/references.bib).
- Tài liệu công cụ: [Hydra](https://hydra.cc) · [DVC & CML](https://dvc.org) · [FastAPI](https://fastapi.tiangolo.com) · [ONNX Runtime](https://onnxruntime.ai) · [Prometheus](https://prometheus.io) · [Grafana](https://grafana.com)
