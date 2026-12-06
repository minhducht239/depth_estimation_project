# DÀN Ý & NỘI DUNG TRÌNH BÀY TIẾN ĐỘ BÀI TẬP LỚN — NHÓM 2

**Đề tài:** Ước lượng ảnh độ sâu từ ảnh màu RGB bằng mô hình tạo sinh
**Đơn vị:** Nhóm 2 — Đại học Bách khoa Hà Nội (HUST)
**Mục tiêu buổi báo cáo:** Tóm tắt đề tài đã chọn buổi đầu, làm rõ **phân công chi tiết từng thành viên**, và tập trung trình bày **các kết quả thực tế đã hoàn thành đến hiện tại** (kèm minh chứng số liệu, biểu đồ và mã nguồn).

---

## CẤU TRÚC SLIDE ĐỀ XUẤT (11 SLIDES — THỜI LƯỢNG 8–10 PHÚT)

---

### SLIDE 1: TRANG BÌA
- **Tiêu đề:** Báo cáo Tiến độ Bài tập lớn: *Ước lượng ảnh độ sâu từ ảnh màu RGB bằng mô hình tạo sinh*
- **Nhóm 2:**
  - Hoàng Trần Minh Đức — `20250792E`
  - Phạm Đức Mạnh — `20225361`
  - Nguyễn Đức Quang — `20250756E`
  - Phạm Đặng Mai Hương — `20251084E`
- **Link GitHub Repo nhóm:** `https://github.com/minhducht239/depth_estimation_project`

---

### SLIDE 2: TÓM TẮT ĐỀ TÀI & PHẠM VI LỰA CHỌN (NHẮC LẠI BUỔI 1 — NGẮN GỌN)
*(Chỉ trình bày ~45 giây để nhắc bối cảnh theo yêu cầu giảng viên)*
- **Bài toán:** Từ 1 ảnh RGB đơn → sinh bản đồ độ sâu (Depth Map) dày đặc theo từng pixel.
- **4 cơ chế tạo sinh triển khai & so sánh** *(đã thống nhất rõ từ nhận xét buổi 1)*:
  1. **Conditional GAN (Supervised):** Pix2Pix *(huấn luyện có giám sát trên NYU v2)*.
  2. **Multi-step Latent Diffusion:** Marigold *(zero-shot từ Stable Diffusion)*.
  3. **Flow Matching:** DepthFM *(ít bước suy luận theo trường vận tốc)*.
  4. **1-step Diffusion:** Lotus-G (tạo sinh) & Lotus-D (hồi quy trực tiếp).
  - **Baseline phi tạo sinh đối chiếu:** Depth Anything V2.
- **Bộ dữ liệu & Chuẩn đánh giá:**
  - **NYU Depth v2** (trong nhà): `795` train (`715` train / `80` val nội bộ) & `654` test (Eigen Split).
  - **KITTI Eigen Test Split** (ngoài trời): `652` ảnh chuẩn học thuật + **10–15 ảnh tự chụp thực tế**.
  - **Đánh giá công bằng:** Cùng vùng crop (Eigen / Garg), cùng phép căn chỉnh **Scale/Shift**, đo `AbsRel`, `RMSE`, $\delta_1, \delta_2, \delta_3$, `Latency`, `VRAM`, và **Demo tái dựng 3D Point Cloud**.

---

### SLIDE 3: PHÂN CÔNG CHI TIẾT CÔNG VIỆC TỪNG THÀNH VIÊN *(TRỌNG TÂM)*
*(Thay thế hoàn toàn Slide 22 cũ bị gộp chung "Nhiệm vụ chung" — nêu rõ từng đầu việc, đầu ra và trạng thái hiện tại)*

| Thành viên (MSSV) | Mô hình phụ trách | Nhiệm vụ kỹ thuật riêng phụ trách | Sản phẩm bàn giao (Deliverables) | Trạng thái |
| :--- | :--- | :--- | :--- | :---: |
| **Hoàng Trần Minh Đức**<br>*(20250792E)* | **Pix2Pix**<br>*(Conditional GAN)* | • Xây dựng pipeline tiền xử lý & khóa dữ liệu chung NYU v2 + KITTI<br>• Xây dựng script chấm điểm thống nhất (`eval/evaluate.py`)<br>• Thiết lập Repo chung, CI/CD, Docker, FastAPI/ONNX & Drift Monitor<br>• Xây dựng Demo Gradio + 3D Point Cloud (`demo/app.py`) | • Dữ liệu sạch + file splits cố định<br>• `evaluate.py` đã kiểm thử<br>• 3 checkpoint Pix2Pix + bảng Ablation + preds<br>• App Demo 3D (giai đoạn tiếp theo) | **~85%**<br>*(Xong Data, Eval, Pix2Pix Full + Ablation; còn Demo 3D)* |
| **Phạm Đức Mạnh**<br>*(20225361)* | **Marigold**<br>*(Multi-step Diffusion)* | • Chạy benchmark Marigold (`steps=10, ens=5`) trên NYU & KITTI<br>• Thực nghiệm Ablation `steps` $\in \{1,4,10,50\}$ và `ensemble` $\in \{1,5,10\}$ trên `nyu_ablation_100.txt`<br>• Thu thập & chuẩn hóa bộ ảnh thực tế `real_photos/`<br>• Vẽ biểu đồ đánh đổi Pareto (Latency vs $\delta_1$/AbsRel) | • `preds/marigold_*` (`.npy` + `perf.json`)<br>• Dữ liệu Ablation Marigold<br>• Bộ ảnh `real_photos/` & biểu đồ Pareto | *[Điền % thực tế trước giờ báo cáo]* |
| **Nguyễn Đức Quang**<br>*(20250756E)* | **DepthFM**<br>*(Flow Matching)* | • Chạy benchmark DepthFM (`steps=2/4, ens=4`) trên NYU & KITTI<br>• Thực nghiệm Ablation 1-step vs multi-step & ensemble trên `nyu_ablation_100.txt`<br>• Đo chuẩn hóa `Latency / VRAM / FPS` các mô hình trên cùng 1 loại GPU<br>• Viết `eval/visualize.py` dựng lưới định tính & zoom-in biên vật thể | • `preds/depthfm_*` (`.npy` + `perf.json`)<br>• Bảng hiệu năng chuẩn hóa cùng GPU<br>• Lưới trực quan & phân tích lỗi biên | *[Điền % thực tế trước giờ báo cáo]* |
| **Phạm Đặng Mai Hương**<br>*(20251084E)* | **Lotus (G & D)**<br>*(1-step Diffusion)*<br>+ **Depth Anything V2**<br>*(Baseline)* | • Chạy benchmark **Lotus-G**, **Lotus-D** và baseline **Depth Anything V2** trên NYU, KITTI & `real_photos/`<br>• Thực nghiệm Ablation **Lotus-G (`ens=1, 5`) vs Lotus-D**<br>• Tổng hợp bảng định lượng toàn nhóm & cập nhật hoàn thiện Slide HUST | • `preds/lotus_*` & `preds/da_v2` (`.npy` + `perf.json`)<br>• Dữ liệu Ablation Lotus-G vs Lotus-D<br>• Bộ Slide báo cáo cuối kỳ hoàn chỉnh | *[Điền % thực tế trước giờ báo cáo]* |

> **Speaker Note (Slide 3):** Nhấn mạnh nhóm đã tách rạch ròi 4 đầu mối cả về mô hình lẫn hạ tầng chung (Đức lo dữ liệu + chấm điểm + Pix2Pix + Demo; Mạnh lo Marigold + ảnh thật + biểu đồ Pareto; Quang lo DepthFM + đo hiệu năng chuẩn GPU + trực quan hóa; Hương lo Lotus + baseline DA-V2 + tổng hợp báo cáo).

---

### SLIDE 4: TỔNG QUAN TIẾN ĐỘ ĐÃ HOÀN THÀNH ĐẾN HIỆN TẠI (MILESTONE DASHBOARD)
- **Đã hoàn thành 100% (Sẵn sàng dùng chung cho cả nhóm):**
  - ✅ **Khóa bộ dữ liệu chuẩn:** NYU Depth v2 (`715` train / `80` val / `654` test) & KITTI Eigen Test (`652` ảnh) + các file danh sách cố định (`nyu_ablation_100.txt` với `seed=42`).
  - ✅ **Data Contract & Hệ thống chấm điểm thống nhất (`eval/evaluate.py`):** Hỗ trợ đủ 3 không gian đầu ra (`depth`, `disparity`, `metric_depth`), tự căn chỉnh Scale/Shift và xuất CSV.
  - ✅ **Hoàn tất trọn vẹn Phương án 1 — Pix2Pix (cGAN):** Huấn luyện 3 cấu hình trên GPU NVIDIA L4 (`cGAN+L1 256`, `L1-only 256`, `cGAN+L1 512`), xuất dự đoán đầy đủ trên NYU & KITTI, phân tích định lượng + định tính + cross-domain shift.
  - ✅ **Hạ tầng mã nguồn chuẩn kỹ thuật:** GitHub repo có `Hydra configs`, `Pytest` (`17/17` tests pass, `74%` coverage), GitHub Actions (CI, Docker Build, CML tự xuất bảng kết quả), FastAPI + ONNX (`2.34×` speedup CPU).
- **Đang thực hiện (Tiến độ 3 mô hình tiền huấn luyện):**
  - 🔄 **Marigold (Mạnh), DepthFM (Quang), Lotus-G/D & DA-V2 (Hương):** *[Cập nhật nhanh trước buổi trình bày: đang dựng môi trường / đã chạy thử 5 ảnh mẫu / đã xong NYU test]*.
- **Giai đoạn tiếp theo:** Gộp `preds/` toàn nhóm vào `evaluate.py` → Vẽ biểu đồ Pareto & lưới định tính → Hoàn thiện **Demo Gradio + 3D Point Cloud**.

---

### SLIDE 5: KẾT QUẢ 1 — PIPELINE DỮ LIỆU & HỆ THỐNG ĐÁNH GIÁ CHUNG
- **Vấn đề kỹ thuật đã giải quyết triệt để:**
  1. **Sửa lỗi xoay trục `h5py` của NYU Depth v2:** Chuyển vị `(C, W, H) → (480, 640, 3)` và `(W, H) → (480, 640)` — xác minh trực quan 100% đúng chiều.
  2. **Chống rò rỉ dữ liệu test (Data Leakage):** Tách nội bộ `715` train / `80` val (`seed=42`) từ `795` Eigen train để chọn `best.pt`, giữ `654` ảnh NYU test sạch 100%.
  3. **Xử lý KITTI LiDAR thưa (`78.7%` pixel = `0`) & khung hình siêu rộng (`1242×375`):** Chia đúng `uint16 / 256.0`, áp dụng Garg Crop; với Pix2Pix dùng **cửa sổ trượt ngang trộn mượt cosine** để không làm méo ảnh.
  4. **Data Contract thống nhất (`preds/<config>/`):** Mọi thành viên chỉ cần xuất `<id>.npy` (`float32`, đúng kích thước gốc $H \times W$) + `perf.json` → chạy chung 1 lệnh `eval/evaluate.py`.
- **Hình chèn vào slide:** [eval/results/data_sanity_check.png](../eval/results/data_sanity_check.png) *(chứng minh ảnh NYU đứng thẳng khớp depth và KITTI LiDAR đúng chuẩn)*.

---

### SLIDE 6: KẾT QUẢ 2 — TRIỂN KHAI & QUÁ TRÌNH HUẤN LUYỆN PIX2PIX (cGAN)
- **Kiến trúc đã cài đặt từ đầu (`models/pix2pix/`):**
  - **Generator:** U-Net (`256×256`: 8 tầng, `54.41M` tham số; `512×512`: 9 tầng, `66.99M` tham số), đầu ra `Tanh` chuẩn hóa dải Kinect `[0, 10 m]`.
  - **Discriminator:** PatchGAN $70 \times 70$ (`2.77M` tham số), nhận ghép 4 kênh `(RGB, Depth)`.
  - **Hàm mất mát:** $\mathcal{L}_G = \lambda_{\text{GAN}}\mathcal{L}_{\text{cGAN}} + 100\,\mathcal{L}_{L1}$, huấn luyện trên **Colab Pro GPU NVIDIA L4** (AMP FP16, Adam `lr=2e-4`, linear decay).
- **3 cấu hình thực nghiệm đã huấn luyện hoàn chỉnh:**
  - `pix2pix_nyu_256` (`cGAN+L1`, 200 ep — `18.1 phút`, best val epoch **170**)
  - `pix2pix_nyu_256_l1only` (`L1-only`, 200 ep — `17.6 phút`, best val sớm ở epoch **25**)
  - `pix2pix_nyu_512` (`cGAN+L1`, 150 ep — `41.1 phút`, best val epoch **105**)
- **Phát hiện từ đường cong hội tụ:** Nhánh PatchGAN hoạt động như **bộ điều chuẩn cấu trúc**, giúp `cGAN+L1` tiếp tục cải thiện đến epoch 170 thay vì sớm quá khớp vào mảng mờ trung bình như `L1-only` (bão hòa từ epoch 25).
- **Hình chèn vào slide:** [eval/results/pix2pix_training_curves.png](../eval/results/pix2pix_training_curves.png).

---

### SLIDE 7: KẾT QUẢ 3 — BẢNG ĐỊNH LƯỢNG & ABLATION PIX2PIX (NYU & KITTI)
*(Bảng số liệu thật trích trực tiếp từ `eval/results/pix2pix_all_ablation.csv`)*

| Cấu hình | NYU Test `direct` (`AbsRel` / `RMSE` / `δ₁`) | NYU Test `aligned` (`AbsRel` / `RMSE` / `δ₁`) | NYU Ablation 100 `aligned` (`AbsRel` / `δ₁`) | KITTI `aligned` (`AbsRel` / `δ₁`) | Latency (L4) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pix2pix_nyu_256`** *(cGAN+L1)* | **`0.2846`** / **`0.923`** / **`0.523`** | **`0.2120`** / **`0.660`** / **`0.687`** | **`0.2031`** / **`0.696`** | **`0.4418`** / **`0.352`** | **`17.0 ms`** (~59 FPS) | `1,044 MB` |
| `pix2pix_nyu_256_l1only` *(L1-only)* | `0.3033` / `0.975` / `0.489` | `0.2140` / `0.664` / `0.676` | `0.2091` / `0.679` | `0.4419` / `0.348` | `16.9 ms` (~59 FPS) | `1,023 MB` |
| `pix2pix_nyu_512` *(cGAN+L1)* | `0.2878` / `0.949` / `0.502` | `0.2159` / `0.673` / `0.682` | `0.2098` / `0.687` | `0.4682` / `0.323` | `42.2 ms` (~24 FPS) | `1,490 MB` |

- **3 điểm rút ra chính:**
  1. **`cGAN + L1` vượt trội `L1-only`:** Giảm `6.2%` `AbsRel` direct, tăng `+3.4%` $\delta_1$, không tốn thêm latency khi suy luận.
  2. **`256×256` là điểm tối ưu Pareto trên 715 ảnh train:** Tăng lên `512×512` chậm hơn **`2.5×`**, tốn **`+43%` VRAM** nhưng tổng quát hóa hơi kém hơn do giới hạn dữ liệu có giám sát.
  3. **Điểm mạnh vượt trội của Pix2Pix:** Suy luận 1 bước siêu nhanh (**`17 ms` / ~59 FPS**, chỉ `~1 GB` VRAM).

---

### SLIDE 8: KẾT QUẢ 4 — PHÂN TÍCH ĐỊNH TÍNH TRÊN NYU DEPTH V2
- **Điểm nổi bật:**
  - `L1-only` bị **nhòe biên nặng** (lưng ghế, khung cửa, giá sách hòa vào nền).
  - `cGAN + L1 (256)` giữ được **biên vật thể sắc nét**, nhiều cảnh phòng chuẩn (`#00554`, `#00972`) đạt `AbsRel = 0.10–0.15` ngay cả ở chế độ `direct` không căn chỉnh.
- **Lỗi điển hình quan sát được:**
  - Nhiễu hạt nhẹ PatchGAN trên tường phẳng; khó khăn tại bề mặt kính/cửa sổ ngược sáng (`#00188`) và bề mặt tối phản xạ.
- **Hình chèn vào slide:** [eval/results/pix2pix_qualitative_comparison.png](../eval/results/pix2pix_qualitative_comparison.png).

---

### SLIDE 9: KẾT QUẢ 5 — PHÂN TÍCH CROSS-DOMAIN SHIFT (NYU → KITTI)
- **Hiện tượng:** Chuyển từ phòng kín NYU (`[0, 10 m]`) sang đường phố KITTI (`[0, 80 m]`) khiến `AbsRel` tăng lên `0.8046` (`direct`) và `0.4418` (`aligned`).
- **Bằng chứng định lượng (Kiểm định Kolmogorov–Smirnov 2 mẫu trên 200/200 ảnh):**
  - **11/11 đặc trưng dịch chuyển mạnh ($p < 0.002$):** tỷ lệ khung hình (`1.333 → 3.311`, `KS=1.00`), mật độ biên tăng `+59%` (`KS=0.65`), độ bão hòa màu giảm mạnh (`KS=0.68`).
  - **Sụp đổ phân phối dự đoán:** Dù cảnh ngoài trời sâu tới `80 m`, trung bình dự đoán của Pix2Pix bị kẹt quanh **`2.58 m ± 0.24 m`** (`p95 = 3.91 m`) và nhận nhầm bầu trời sáng thành trần nhà gần.
  - → **Ý nghĩa cho toàn bài:** Đây là lý do cần đối chiếu với các mô hình tạo sinh tiền huấn luyện (*Marigold, DepthFM, Lotus*) ở giai đoạn kế tiếp!
- **Hình chèn vào slide:** [eval/results/pix2pix_kitti_cross_domain.png](../eval/results/pix2pix_kitti_cross_domain.png) *(kèm nhỏ biểu đồ [drift_pix2pix_nyu_test_vs_pix2pix_kitti_test.png](../monitoring/reports/drift_pix2pix_nyu_test_vs_pix2pix_kitti_test.png))*.

---

### SLIDE 10: HẠ TẦNG KỸ THUẬT & ĐẢM BẢO TÁI LẬP (ĐIỂM CỘNG KỸ THUẬT)
- **Mã nguồn chuẩn hóa trên GitHub:** `minhducht239/depth_estimation_project`
  - **Quản lý cấu hình:** `Hydra` YAML (`experiment=cgan_l1 | l1_only | cgan_l1_512`) + `DVC` pipeline (`dvc.yaml`).
  - **Kiểm thử & CI/CD xanh 100%:** `17/17` unit tests (`pytest`, `74%` coverage), `ruff`, `pre-commit`, GitHub Actions (**CI**, **Auto Docker Build**, **CML** tự sinh bảng báo cáo kết quả).
  - **Sẵn sàng triển khai:** FastAPI `/predict` + xuất **ONNX Runtime** tăng tốc **`2.34×`** trên CPU (`232.9 ms → 99.6 ms`, sai lệch `< 0.000002 m`).

---

### SLIDE 11: KẾ HOẠCH HOÀN THIỆN GIAI ĐOẠN CUỐI
- **Tuần tới / Giai đoạn hoàn thiện:**
  1. **Mạnh, Quang, Hương:** Hoàn tất xuất `preds/` (`.npy` + `perf.json`) cho **Marigold**, **DepthFM**, **Lotus-G/D** và **Depth Anything V2** trên NYU (`654`), `nyu_ablation_100`, KITTI (`652`) và `real_photos/`.
  2. **Quang & Mạnh:** Chạy chung `eval/evaluate.py` gom bảng tổng hợp 5 mô hình, đo chuẩn hóa Latency/VRAM cùng GPU, vẽ **biểu đồ Pareto** & **lưới so sánh định tính**.
  3. **Đức:** Xây dựng ứng dụng **Demo Gradio + 3D Point Cloud (`demo/app.py`)** + quay video dự phòng.
  4. **Hương & Cả nhóm:** Cập nhật đầy đủ số liệu/hình ảnh vào Slide cuối kỳ, sửa toàn bộ lỗi slide buổi đầu (Slide 4 vs 6, hình Lotus Slide 9, typo `"depth math"` Slide 13, KITTI 652 Slide 18, bảng phân công Slide 22) và tổng duyệt thuyết trình.

---

## CHECKLIST NHANH TRƯỚC KHI LÊN TRÌNH BÀY (GỬI 3 BẠN CÙNG NHÓM)
- [ ] **Mạnh:** Điền nhanh tiến độ hiện tại của Marigold (đã xong môi trường / chạy thử 5 ảnh / đã chạy bao nhiêu % NYU?) + đã chụp xong `real_photos/` chưa.
- [ ] **Quang:** Điền nhanh tiến độ DepthFM (đã dựng env riêng chưa, đã chạy thử mấy ảnh NYU/KITTI?).
- [ ] **Hương:** Điền nhanh tiến độ Lotus-G/D & Depth Anything V2 + kiểm tra sửa 5 lỗi slide cũ trên PowerPoint HUST.
- [ ] **Chèn 4 hình đã tạo sẵn trong repo vào slide:**
  1. `eval/results/data_sanity_check.png` → Slide 5
  2. `eval/results/pix2pix_training_curves.png` → Slide 6
  3. `eval/results/pix2pix_qualitative_comparison.png` → Slide 8
  4. `eval/results/pix2pix_kitti_cross_domain.png` → Slide 9
