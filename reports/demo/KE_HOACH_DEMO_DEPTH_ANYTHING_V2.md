# Kế hoạch triển khai Demo — Depth Anything V2

> Mục tiêu: xây dựng một demo tương tác cho mô hình đạt kết quả tốt nhất trong benchmark của nhóm. Người dùng đưa vào một ảnh mới, ảnh đi qua checkpoint mô hình, và kết quả được trình bày bằng nhiều kỹ thuật Computer Vision trực quan, không chỉ là một bản đồ nhiệt (heatmap) đơn giản.

---

## 1. Lựa chọn mô hình

Số liệu lấy từ [`reports/tao_sinh_anh/benchmarks/final_benchmark_summary_2.csv`](../tao_sinh_anh/benchmarks/final_benchmark_summary_2.csv), chế độ `aligned`:

| Mô hình | NYU δ1 ↑ / AbsRel ↓ | KITTI δ1 ↑ / AbsRel ↓ | Thời gian/ảnh (NYU) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: |
| **Depth-Anything-V2-Base (disparity)** | **95.89% / 0.0576** | **93.46%** / 0.0847 | **~69 ms** | 10.7 GB |
| Lotus-G (disparity) | 94.99% / 0.0641 | 92.24% / 0.0851 | ~320 ms | 6.6 GB |
| Lotus-D (depth) | 94.82% / 0.0654 | 92.81% / 0.0933 | ~340 ms | 11.4 GB |

**Kết luận:** chọn **Depth Anything V2 (DAv2)**.
- DAv2 dẫn đầu gần như mọi chỉ số. Lotus-G chỉ nhỉnh hơn rất ít ở AbsRel trên KITTI.
- DAv2 nhanh hơn Lotus khoảng 4–5 lần trên NYU và khoảng 1.7 lần trên KITTI, đủ nhanh cho demo tương tác.
- Phần cứng mục tiêu: NVIDIA RTX 2060 12 GB, suy luận ở FP16.

### Lưu ý quan trọng về độ sâu tương đối và độ sâu mét

- DAv2 gốc chỉ cho **độ sâu tương đối (disparity)**. Các con số trong benchmark có được là nhờ căn chỉnh scale/shift theo ground truth.
- Muốn demo hiển thị **đơn vị mét** (cho point cloud và đo khoảng cách) thì cần thêm 2 checkpoint metric:
  - `depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf`: huấn luyện trên Hypersim, tối đa khoảng 20 m.
  - `depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf`: huấn luyện trên Virtual KITTI, tối đa khoảng 80 m.
- **Giấy phép:** bản Base/Large dùng CC-BY-NC-4.0, dùng cho học thuật thì được. Bản Small dùng Apache-2.0.

---

## 2. Kiến trúc hệ thống

```
Ảnh mới / Webcam / Ảnh mẫu NYU–KITTI
        │
        ▼
[Tiền xử lý]  resize cạnh ngắn 518 (bội số 14), chuẩn hóa ImageNet
        │
        ▼
[Bộ định tuyến miền]  tỉ lệ khung > 2 hoặc người dùng chọn → Outdoor; còn lại → Indoor
        │              (dùng lại ý tưởng drift theo aspect ratio đã có trong api/)
        ▼
[DAv2 checkpoint, FP16, cache model]  →  độ sâu tương đối + độ sâu theo mét
        │
        ▼
[Hậu xử lý CV]  upsample bicubic về kích thước gốc, lọc bilateral bảo toàn biên,
                mặt nạ "flying pixels" (gradient độ sâu lớn ở biên vật thể)
        │
        ▼
[Các bộ trực quan hóa]  →  giao diện Gradio, nhiều tab
```

```mermaid
flowchart LR
    IN(["Ảnh mới / Webcam / Ảnh mẫu"]) --> PRE["Tiền xử lý 518px"]
    PRE --> ROUTE{"Bộ định tuyến miền"}
    ROUTE -->|Indoor| MI["DAv2 Metric-Indoor"]
    ROUTE -->|Outdoor| MO["DAv2 Metric-Outdoor"]
    PRE --> REL["DAv2 Base (relative)"]
    MI & MO & REL --> POST["Hậu xử lý CV"]
    POST --> VIZ["Bộ trực quan hóa (Gradio Tabs)"]
    VIZ --> API["FastAPI + Prometheus + Docker"]
```

### Công nghệ

| Thành phần | Công cụ |
| :--- | :--- |
| Mô hình | `transformers` (`AutoModelForDepthEstimation`), PyTorch CUDA 12.4, FP16 |
| Giao diện | **Gradio** (`ImageSlider`, `Model3D`, `Video`, sự kiện click lên ảnh) |
| Xử lý CV | OpenCV, NumPy, SciPy |
| 3D | `trimesh` (xuất `.glb`/`.ply`) |
| Tích hợp MLOps | Gắn vào FastAPI có sẵn qua `gr.mount_gradio_app`, chỉ số Prometheus, Docker Compose |

### Cấu trúc thư mục dự kiến

```
demo/
├── app.py            # Giao diện Gradio (các tab)
├── depth_engine.py   # Nạp và cache model, suy luận FP16, định tuyến miền
├── viz.py            # Colormap, bokeh, sương mù, tách lớp, parallax
├── geometry.py       # Chiếu ngược 3D, pháp tuyến, đo khoảng cách, lọc flying pixels
└── examples/         # Ảnh mẫu NYU / KITTI / ảnh tự chụp
tests/
└── test_demo_geometry.py
```

---

## 3. Thiết kế giao diện: các tab trực quan

| # | Tab | Kỹ thuật CV | Giá trị trình diễn |
| :-: | :--- | :--- | :--- |
| 1 | **So sánh trước/sau** | Thanh trượt RGB ↔ depth, chọn colormap (Turbo, Inferno, Spectral), colorbar theo mét, histogram độ sâu | Đọc kết quả trực quan, có thang đo |
| 2 | **Point cloud / mesh 3D** | Chiếu ngược pinhole: `X=(u−cx)·Z/fx`, `Y=(v−cy)·Z/fy`, với `fx` ước lượng từ FOV (mặc định khoảng 60°). Lọc flying pixels, xuất `.glb` có màu | **Ấn tượng nhất**: xoay và zoom cảnh 3D được dựng từ 1 ảnh |
| 3 | **Parallax 3D (kiểu Ken Burns)** | Forward-warp theo độ sâu khi camera dịch nhẹ, lấp lỗ che khuất bằng `cv2.inpaint`, xuất MP4/GIF | Tổng hợp góc nhìn mới (novel view synthesis) |
| 4 | **Chế độ chân dung (bokeh)** | Click chọn điểm lấy nét, làm mờ theo `\|Z − Z_focus\|`, chia nhiều lớp độ sâu, thanh trượt khẩu độ | Ứng dụng thực tế kiểu camera điện thoại |
| 5 | **Tách lớp và xóa nền** | Ngưỡng độ sâu để tách tiền cảnh/hậu cảnh, thay nền. Phân cụm K-means theo độ sâu thành 3–5 lớp | Phân đoạn không cần mô hình segmentation |
| 6 | **Hình học bề mặt** | Normal map từ gradient độ sâu, relighting bằng nguồn sáng ảo kéo thả, đường đồng mức độ sâu chồng lên ảnh | Chứng minh độ sâu mượt và nhất quán hình học |
| 7 | **Đo khoảng cách** | Click 2 điểm để tính khoảng cách Euclid 3D (m) và khoảng cách từ camera tới từng điểm (dùng checkpoint metric) | Tương tác trực tiếp, kiểm chứng định lượng |
| 8 | **Sương mù tổng hợp** | Mô hình tán xạ khí quyển: `I = J·e^(−βd) + A·(1 − e^(−βd))` | Ứng dụng tăng cường dữ liệu (data augmentation) |
| 9 | **So sánh mô hình** | DAv2 song song với Pix2Pix champion (ONNX). Với ảnh có ground truth: bản đồ lỗi AbsRel theo pixel, δ1/AbsRel của riêng ảnh đó, bảng benchmark | Gắn trực tiếp với kết quả báo cáo |
| 10 | **Webcam realtime** *(tùy chọn)* | Bản DAv2-Small, hiển thị depth và FPS trực tiếp | Chứng minh tốc độ |

**Khung thông tin chung ở mọi tab:** độ trễ (ms), kích thước ảnh, model và miền đang dùng, độ sâu min/median/max theo mét, cảnh báo drift (dùng lại logic `drift_warnings` trong `api/app.py`).

---

## 4. Lộ trình triển khai

| Bước | Nội dung | Tiêu chí kiểm chứng |
| :-: | :--- | :--- |
| 1 | Hoàn tất môi trường `.venv` (torch cu124, transformers, gradio, trimesh). Viết `depth_engine.py` có cache và FP16 | Chạy ảnh NYU mẫu thành công, đo ms/ảnh trên RTX 2060 |
| 2 | Tab 1 và Tab 9: so sánh trước/sau, colorbar, so sánh với ground truth | δ1/AbsRel trên ảnh mẫu gần với số liệu benchmark |
| 3 | Tab 2 và Tab 7: point cloud 3D và đo khoảng cách | Đo một vật có kích thước biết trước, sai số chấp nhận được |
| 4 | Tab 3–6 và Tab 8: các hiệu ứng CV | Kiểm tra trực quan trên ảnh trong nhà và ngoài trời |
| 5 | Gắn vào FastAPI, Prometheus, Docker; viết test cho `geometry.py` | `pytest` và `ruff` đều đạt |

> **Bản rút gọn (MVP):** nếu thời gian ít, chỉ làm **bước 1–3** (so sánh trước/sau, point cloud 3D xoay được, đo khoảng cách). Như vậy đã trực quan hơn hẳn heatmap đơn giản.

---

## 5. Rủi ro và cách xử lý

| Rủi ro | Cách xử lý |
| :--- | :--- |
| Độ sâu tương đối không có đơn vị mét | Dùng checkpoint metric Indoor/Outdoor. Ghi rõ trên giao diện chế độ nào đang được dùng |
| Point cloud bị "kéo màng" ở biên vật thể | Mặt nạ flying pixels theo ngưỡng gradient độ sâu, lọc bilateral |
| Không biết thông số camera (intrinsics) của ảnh mới | Ước lượng `fx` từ FOV, có thanh trượt để người dùng chỉnh. Ảnh NYU/KITTI dùng intrinsics thật |
| VRAM và độ trễ khi nạp nhiều checkpoint | Cache theo kiểu lazy-load, FP16, chỉ giữ model đang dùng trên GPU |
| Giấy phép CC-BY-NC của bản Base | Chỉ dùng cho mục đích học thuật. Webcam/realtime dùng bản Small (Apache-2.0) |

---

## 6. Các điểm cần nhóm quyết định

1. Có dùng checkpoint **metric** (đơn vị mét) hay chỉ hiển thị độ sâu tương đối? Nếu không dùng metric thì bỏ Tab 7, và point cloud chỉ đúng tỉ lệ tương đối.
2. Demo chạy **local**, hay tích hợp vào **Docker + FastAPI** của phần MLOps?
3. Làm **đầy đủ 10 tab**, hay làm **MVP bước 1–3** trước?
