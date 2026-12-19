# HƯỚNG DẪN VẬN HÀNH & TÁI LẬP HỆ THỐNG MLOPS (OPERATIONS RUNBOOK)

**Dự án:** Ước lượng Độ sâu Đơn mắt từ Ảnh RGB — Nhóm 6 (HUST)
**Thư mục gốc trên Windows:** `D:\depth_estimation_project`
**Kho mã nguồn:** https://github.com/minhducht239/depth_estimation_project

Tài liệu này tổng hợp **từng bước lệnh copy-paste chạy được ngay trên Windows PowerShell** để bạn (hoặc người chấm) có thể tái lập toàn bộ vòng đời MLOps: từ cài đặt môi trường, kiểm thử, huấn luyện Colab Pro, xuất ONNX, quản lý Model Registry, khởi chạy **Docker Compose (FastAPI + Prometheus + Grafana)** cho đến giám sát trôi dữ liệu KS-Test.

---

## 1. Chuẩn bị Môi trường Cục bộ & Kiểm thử Tự động

Mở **PowerShell** tại thư mục gốc dự án:

```powershell
Set-Location D:\depth_estimation_project

# (Nếu chạy trên máy mới chưa có .venv)
uv venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -e ".[dev,serving]"

# Kích hoạt môi trường ảo
.\.venv\Scripts\Activate.ps1
```

### Kiểm tra tĩnh (Ruff) & chạy toàn bộ 20 ca kiểm thử (`pytest --cov`)

```powershell
.\.venv\Scripts\ruff.exe check models/ eval/ api/ monitoring/ scripts/ tests/
.\.venv\Scripts\pytest.exe --cov --cov-report=term-missing
```

- **Kết quả chuẩn:** `All checks passed!` (`0` lỗi), **`20 passed`**, tổng độ phủ lõi **`77%`**.

---

## 2. Tải & Chuẩn bị Dữ liệu Chuẩn (NYU Depth v2 & KITTI Eigen Test)

*(Bỏ qua nếu máy bạn đã có sẵn `data\nyu_v2\` và `data\kitti_eigen_test\`.)*

```powershell
# Tải tự động từ nguồn học thuật chính thức (~3.42 GB), giải nén, sửa chuyển vị HDF5 & tạo data_sanity_check.png
.\.venv\Scripts\python.exe scripts/prepare_data.py --download
```

---

## 3. Huấn luyện trên Colab Pro GPU (NVIDIA L4) & Cấu hình Hydra

### Chạy cục bộ 1 bước kiểm tra nhanh (Smoke Test + Profiler)
```powershell
.\.venv\Scripts\python.exe -m models.pix2pix.train experiment=cgan_l1 training.epochs=1 training.max_steps=3 tracking.wandb.mode=disabled
```

### Đẩy mã gọn (`< 50 KB`) và huấn luyện từ xa trên Colab Pro L4
```powershell
# Kiểm tra đăng nhập OAuth2 & số Compute Units còn lại
.\.venv\Scripts\colab.exe usage
.\.venv\Scripts\colab.exe sessions

# Khởi tạo GPU L4 + đẩy mã nguồn + chạy 3 cấu hình ablation Hydra
.\.venv\Scripts\python.exe scripts/colab_sync.py start -s pix2pix --gpu L4 --push
.\.venv\Scripts\python.exe scripts/colab_sync.py train -s pix2pix --experiment cgan_l1
.\.venv\Scripts\python.exe scripts/colab_sync.py train -s pix2pix --experiment l1_only
.\.venv\Scripts\python.exe scripts/colab_sync.py train -s pix2pix --experiment cgan_l1_512

# Kéo kết quả nhẹ về máy và TẮT VM ngay để tiết kiệm Compute Units
.\.venv\Scripts\python.exe scripts/colab_sync.py pull -s pix2pix --output-name pix2pix_nyu_256
.\.venv\Scripts\python.exe scripts/colab_sync.py stop -s pix2pix
```

---

## 4. Xuất ONNX, Kiểm sai số & Quản lý Model Registry

### Xuất Generator từ `best.pt` sang ONNX FP32 + INT8 & benchmark CPU
```powershell
.\.venv\Scripts\python.exe -m models.pix2pix.export_onnx `
    --checkpoint checkpoints/pix2pix_nyu_256/best.pt `
    --image-size 256 `
    --output checkpoints/pix2pix_nyu_256/generator.onnx `
    --quantize --runs 15 `
    --report-json eval/results/onnx_benchmark.json
```

### Kiểm tra trạng thái & Cổng kiểm định Champion–Challenger (`configs/registry.json`)
```powershell
# Xem danh sách phiên bản và alias (@champion, @challenger, @previous)
.\.venv\Scripts\python.exe -m models.registry status

# Chạy cổng kiểm định cho ứng viên 512 (sẽ trả promoted: false do chậm hơn SLA 150 ms & giảm delta1)
.\.venv\Scripts\python.exe -m models.registry evaluate --version v3_cgan_l1_512_pt

# Rollback khẩn cấp về @previous (chỉ dùng khi cần quay lui phiên bản)
# .\.venv\Scripts\python.exe -m models.registry rollback
```

---

## 5. Vận hành Sống trọn bộ Docker Compose (`FastAPI` + `Prometheus` + `Grafana`)

**Yêu cầu:** Mở **Docker Desktop** trước và đảm bảo có tệp trọng số tại `checkpoints\pix2pix_nyu_256\generator.onnx` (+ `generator.onnx.data`).

### Bước 5.1 — Khởi chạy 3 container & kiểm tra sức khỏe (`/health`)
```powershell
docker compose up -d --build api prometheus grafana
docker compose ps

# Đợi container API sẵn sàng và xác nhận đã nạp đúng ONNX (@champion)
Invoke-RestMethod http://127.0.0.1:8000/health | Format-List
```
- **Xác nhận bắt buộc:** `status = ok`, `backend = onnx`, `checkpoint_loaded = True`, `image_size = 256`.
- **Các giao diện web mở ngay trên trình duyệt:**
  - **Swagger UI (thử tải ảnh trực tiếp):** `http://127.0.0.1:8000/docs`
  - **Prometheus Targets (xác nhận target `api` = `UP`):** `http://127.0.0.1:9090/targets`
  - **Grafana Dashboard live (không cần đăng nhập ở chế độ Viewer; Admin: `admin`/`admin`):**
    `http://127.0.0.1:3000/d/depth-mlops-overview?orgId=1&from=now-5m&to=now`

### Bước 5.2 — Gửi ảnh thật NYU & KITTI qua API (`POST /predict`)
```powershell
New-Item -ItemType Directory -Force .\logs\demo | Out-Null

# Dự đoán 1 ảnh NYU (trong miền -> 0 cảnh báo)
curl.exe -fsS -F "file=@data\nyu_v2\test\00000.png" "http://127.0.0.1:8000/predict?wide_mode=resize&return_png=false"

# Dự đoán 1 ảnh KITTI (góc rộng 3.31:1 -> bật cờ Wide aspect ratio)
curl.exe -fsS -F "file=@data\kitti_eigen_test\rgb\2011_09_26_drive_0002_sync_image_02_0000000006.png" "http://127.0.0.1:8000/predict?wide_mode=resize&return_png=false"
```

### Bước 5.3 — Bắn Traffic Replay 3 kịch bản (`S0/S1/S2`) & nạp nóng `POST /reload`
```powershell
# Bắn luồng HTTP thật vào container (S0: NYU thật, S1: KITTI thật, S2: thiếu/cháy sáng) -> vẽ biểu đồ live lên Grafana
.\.venv\Scripts\python.exe scripts/replay_traffic.py `
    --url http://127.0.0.1:8000 --count 8 `
    --output logs/demo/traffic_replay_live_http.json

# Nạp nóng mô hình @champion không khởi động lại container (reload_count tăng lên 1)
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/reload `
    -ContentType 'application/json' -Body '{"alias":"champion"}'

# Xem thống kê tổng hợp JSON & 10 dòng cuối của nhật ký dự đoán bền vững
Invoke-RestMethod http://127.0.0.1:8000/metrics | Format-List
Get-Content logs\predictions.jsonl -Tail 10
```

### Bước 5.4 — Dừng hệ thống gọn gàng sau khi demo
```powershell
docker compose down
```
*(Toàn bộ tệp log và kết quả trong `logs\` trên máy host vẫn được giữ nguyên sau khi tắt container.)*

---

## 6. Chạy Kiểm định Trôi Phân phối Ngoại tuyến (KS-Test Drift Monitor)

```powershell
# Kiểm định Covariate Shift + Prediction Drift (NYU Test vs KITTI Test)
.\.venv\Scripts\python.exe -m monitoring.drift_monitor `
    --ref-dir data/nyu_v2/test `
    --cur-dir data/kitti_eigen_test/rgb `
    --ref-preds preds/pix2pix_nyu_256/nyu_test `
    --cur-preds preds/pix2pix_nyu_256/kitti_test `
    --ref-name pix2pix_nyu_test --cur-name pix2pix_kitti_test
```

- Kết quả lưu tại `monitoring/reports/drift_*.json` và biểu đồ phân phối `monitoring/reports/drift_*.png`.

---

## 7. Xử lý nhanh Các Lỗi Thường gặp (Troubleshooting)

| Triệu chứng | Nguyên nhân | Cách xử lý nhanh |
| :--- | :--- | :--- |
| `error during connect: ... dockerDesktopLinuxEngine` | Docker Desktop chưa mở | Mở ứng dụng **Docker Desktop**, đợi biểu tượng xanh rồi chạy lại `docker compose up -d`. |
| `/health` trả `checkpoint_loaded: false` | Thiếu tệp `generator.onnx` hoặc `generator.onnx.data` | Kiểm tra `checkpoints\pix2pix_nyu_256\` phải có **cả 2 tệp** cạnh nhau (opset 18 lưu trọng số ở `.onnx.data`). |
| Cổng `8000`, `9090` hoặc `3000` đang bị chiếm | Container cũ chưa tắt | Chạy `docker compose down` hoặc đổi cổng trái trong `docker-compose.yml` (vd `"8001:8000"`). |
| Grafana báo *No data* trên biểu đồ `p50/p95` | Prometheus vừa khởi động chưa đủ 2 chu kỳ scrape (`5s`) | Gửi thêm 1 đợt `replay_traffic.py`, đợi `10` giây rồi bấm **Refresh** (`Last 5 minutes`). |
| `pre-commit` chặn commit báo `exceeds 2048 KB` | Cố commit tệp ảnh/PDF/ZIP/checkpoint quá `2 MB` | Nén ảnh về `< 2 MB` hoặc thêm đường dẫn tệp nặng vào `.gitignore` (tuyệt đối không dùng `--no-verify`). |
