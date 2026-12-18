# DÀN Ý & NỘI DUNG TRÌNH BÀY TIẾN ĐỘ BÀI TẬP LỚN — NHÓM 2

**Đề tài:** Ước lượng ảnh độ sâu từ ảnh màu RGB bằng mô hình tạo sinh
**Đơn vị:** Nhóm 2 — Đại học Bách khoa Hà Nội (HUST)
**Cấu trúc khớp 100% với [Bao_cao_Tien_do_Nhom_2_HUST.pptx](Bao_cao_Tien_do_Nhom_2_HUST.pptx):** **17 slides chính (~10 phút) + 2 Backup Slides Phụ lục Q&A (`A1`–`A2`) = 19 slides** — chia mạch lạc thành **4 Phần (`01`–`04`)**, cân bằng trọng lượng **`2 – 1 – 1 – 1`** cho cả 4 giải pháp tạo sinh và hoàn toàn không chứa yếu tố MLOps.

---

## BẢNG ĐỐI SOÁT 6 GÓP Ý TỪ BÁO CÁO TRƯỚC (ĐÃ XỬ LÝ 6/6)

| STT | Góp ý cần lưu ý từ báo cáo trước | Đã giải quyết tại |
| :-: | :--- | :--- |
| 1 | `[x]` **Tại sao chọn 2 mô hình Diffusion (`Marigold` & `Lotus`)?** | **Slide 3 (`1.2`)**, **Slide 13 (`4.5`)** & **Slide 14 (`4.6`)** *(chứng minh trực tiếp Marigold 1 bước sụp `47.2%` vs Lotus 1 bước `95.0%`)* |
| 2 | `[x]` **Điểm mạnh / yếu điều chỉnh sát bài toán RGB → Depth** | **Slide 4 (`1.3`)** *(bảng 3 cột trích dẫn 4 bài báo gốc)* |
| 3 | `[x]` **Chứng minh mạnh / yếu bằng số liệu thật** | **Slides 10–15 (`4.2`–`4.7`)** *(mỗi phương án có slide kết quả riêng + bảng tổng hợp 6 mô hình)* |
| 4 | `[x]` **Lý do chọn bộ dữ liệu — khác gì nhau?** | **Slide 5 (`2.1`)** & **Phụ lục A1** *(thống kê đầy đủ 2,101 ảnh)* |
| 5 | `[x]` **Công cụ sử dụng (dùng để làm gì, vì sao chọn?)** | **Slide 6 (`2.2`)** *(4 nhóm công cụ ML/DL & Demo 3D, đúng mục đích)* |
| 6 | `[x]` **Giải thích rõ vì sao chọn các chỉ số đánh giá** | **Slide 6 (`2.2`) & Slide 7 (`2.3`)** *(Crop, Scale/Shift, AbsRel vs RMSE vs $\delta_1,\delta_2,\delta_3$ & 3D Point Cloud)* |

---

## CẤU TRÚC 19 SLIDES CÂN BẰNG (4 PHẦN RÕ RÀNG)

### Trang bìa
- **Slide 1 — Trang bìa:** Đề tài, 4 thành viên Nhóm 2 (`Đức 20250792E`, `Hương 20251084E`, `Quang 20250756E`, `Mạnh 20225361`), link GitHub Repo.

### Phần 01 — Tổng quan & Giải pháp (`01. TỔNG QUAN`)
- **Slide 2 — `1.1 Đặt vấn đề & Mục tiêu đề tài`:** Bài toán RGB 2D → Depth 3D (*ill-posed*, mất $Z$, *scale ambiguity*), hướng tiếp cận sinh ảnh có điều kiện và 4 mục tiêu cốt lõi.
- **Slide 3 — `1.2 Bốn giải pháp tạo sinh & Lý do chọn 2 mô hình Diffusion`:** Cơ chế `Pix2Pix`, `Marigold`, `DepthFM`, `Lotus` (+ `DA-V2`); hộp KPI đối chứng `47.2% Marigold (1 bước)` vs `95.0% Lotus (1 bước)`.
- **Slide 4 — `1.3 So sánh ưu – nhược điểm các giải pháp (RGB → Depth)`:** Bảng 3 cột gắn citation 4 bài báo gốc (`Isola CVPR'17`, `Gui AAAI'25`, `He ICLR'25`, `Ke CVPR'24`); dẫn chứng thực nghiệm tại Slides 10–15.

### Phần 02 — Dữ liệu, Công cụ & Phương pháp đánh giá (`02. DỮ LIỆU & ĐÁNH GIÁ`)
- **Slide 5 — `2.1 Bộ dữ liệu thực nghiệm: NYU Depth v2, KITTI & Ảnh thực tế`:** Đối chiếu cảm biến, quy mô, mật độ nhãn (`100%` vs `15.3%`), dải khoảng cách (`2.74 m` vs `15.67 m`, `5.7×`), tỷ lệ khung hình & vai trò.
- **Slide 6 — `2.2 Công cụ triển khai & Giao thức đánh giá công bằng`:** 4 nhóm công cụ ML/DL (`PyTorch+AMP FP16`, `HF diffusers/depth-fm`, `h5py/OpenCV/SciPy`, `Colab Pro/Kaggle & Gradio+Plotly`) + 3 chuẩn (`Eigen Crop`, `Garg Crop 15.3% → 26.8%`, `Scale/Shift s > 0`).
- **Slide 7 — `2.3 Hệ thống chỉ số đánh giá định lượng & định tính`:** `AbsRel`, `RMSE`, $\delta_1/\delta_2/\delta_3$, `Latency & VRAM`, `Định tính & 3D Point Cloud`.

### Phần 03 — Phân công công việc (`03. PHÂN CÔNG`)
- **Slide 8 — `3.1 Phân công nhiệm vụ chi tiết theo từng thành viên`:** Bảng 3 cột (`Thành viên` | `Mô hình phụ trách` | `Nhiệm vụ kỹ thuật & Sản phẩm`) rõ ràng cho 4 thành viên.

### Phần 04 — Kết quả thực nghiệm đã thực hiện (`04. KẾT QUẢ THỰC NGHIỆM` — tỷ lệ cân bằng `2–1–1–1`)
- **Slide 9 — `4.1 Tiền xử lý dữ liệu & Hệ thống đánh giá chung`:** Sửa xoay trục HDF5 `h5py`, tách `715/80` chống *data leakage*, chuẩn hóa `652` ảnh KITTI (`uint16/256.0`), `eval/evaluate.py` + hình `data_sanity_check.png`.
- **Slide 10 — `4.2 Pix2Pix (cGAN) — Huấn luyện & Ablation` *(Đức)*:** Bảng 3 cấu hình (`cGAN+L1 256`, `L1-only 256`, `cGAN+L1 512`) + 2 thẻ kết luận Ablation (`PatchGAN -6.2% AbsRel`, `ep 25 → ep 170`; `256` tối ưu hơn `512`).
- **Slide 11 — `4.3 Pix2Pix (cGAN) — Định tính NYU & Cross-Domain KITTI` *(Đức)*:** Ghép hình `pix2pix_qualitative_comparison.png` + `pix2pix_kitti_cross_domain.png` + 3 hộp KPI (`AbsRel 0.10–0.15`, `KS-test 11/11 drift — kẹt 2.58 m`, `KITTI δ₁: 68.7% → 35.2%`).
- **Slide 12 — `4.4 DepthFM (Flow Matching) — Kết quả Benchmark` *(Quang)*:** Bảng `depthfm.csv` (`NYU 654`: `0.0986 / 0.360 m / 90.14%`; `KITTI 652`: `0.1830 / 4.101 m / 69.81%`) + 3 thẻ phân tích & hướng tối ưu vòng Ablation.
- **Slide 13 — `4.5 Lotus (1-step) & Depth Anything V2 — Kết quả Benchmark` *(Hương)*:** Bảng 3 mô hình (`DA-V2-Base`, `Lotus-G`, `Lotus-D`) + 2 hộp phân tích: đối chứng `Lotus-G` (`AbsRel 0.0851`) vs `Lotus-D` (vô địch `RMSE 0.271/3.075 m`, tụt `-2.01%`) & kiểm chứng sửa `depth → disparity` cho `DA-V2` (`45.5% → 93.5%` KITTI).
- **Slide 14 — `4.6 Marigold (Multi-step) — Kết quả sơ bộ & Ablation` *(Mạnh)*:** Bảng 6 cấu hình `s1_e1 → s10_e10` (`nyu_ablation_100`, Tesla T4) chứng minh sụp đổ ở 1 bước (`47.24%`) và độ trễ `23.27 s/ảnh` ở `s10_e10` + kết quả sơ bộ full test (`NYU 654: 93.96%`, KITTI đang chuẩn hóa lại đúng `652` ảnh).
- **Slide 15 — `4.7 Tổng hợp & Đối chiếu toàn nhóm (NYU & KITTI)`:** Bảng tổng hợp 6 mô hình xếp theo thứ hạng (`DA-V2-Base`, `Lotus-G`, `Lotus-D`, `Marigold †`, `DepthFM`, `Pix2Pix 256`) kèm lưu ý *Aligned Evaluation* & kế hoạch chuẩn hóa FPS/VRAM cùng 1 GPU.

### Kết thúc & Phụ lục Q&A
- **Slide 16 — `Tài liệu tham khảo`:** Đúng 5 bài báo mô hình triển khai + 5 bài báo dữ liệu & chuẩn đánh giá.
- **Slide 17 — `THANK YOU !`:** Giao diện chuẩn HUST.
- **Slide 18 (`Phụ lục A1`):** Bảng đầy đủ 5 chỉ số (`AbsRel, RMSE, δ₁, δ₂, δ₃`) & thống kê phân bố `2,101` ảnh.
- **Slide 19 (`Phụ lục A2`):** Biểu đồ đường cong hội tụ Pix2Pix (`pix2pix_training_curves.png`) & biểu đồ kiểm định KS-test Drift (`drift_pix2pix_nyu_test_vs_pix2pix_kitti_test.png`).
