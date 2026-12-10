# DÀN Ý & NỘI DUNG TRÌNH BÀY TIẾN ĐỘ BÀI TẬP LỚN — NHÓM 2

**Đề tài:** Ước lượng ảnh độ sâu từ ảnh màu RGB bằng mô hình tạo sinh
**Đơn vị:** Nhóm 2 — Đại học Bách khoa Hà Nội (HUST)
**Cấu trúc khớp 100% với [Bao_cao_Tien_do_Nhom_2_HUST.pptx](Bao_cao_Tien_do_Nhom_2_HUST.pptx):** **17 slides chính (~10 phút, gồm Tài liệu tham khảo) + 2 Backup Slides Phụ lục Q&A (`A1`–`A2`) = 19 slides** *(thuần khoa học/thực nghiệm mô hình, không đưa các yếu tố MLOps vào bộ slide trình bày).*

---

## BẢNG ĐỐI SOÁT 6 GÓP Ý TỪ BÁO CÁO TRƯỚC (ĐÃ XỬ LÝ 6/6)

| STT | Góp ý cần lưu ý từ báo cáo trước | Đã giải quyết tại |
| :-: | :--- | :--- |
| 1 | `[x]` **Tại sao chọn 2 mô hình Diffusion (`Marigold` & `Lotus`)?** | **Slide 3** *(nguyên lý + hộp KPI đối chứng `47.2% vs 95.0%`)* & **Phụ lục A2** *(bảng 6 ablation Marigold)* |
| 2 | `[x]` **Điểm mạnh / yếu điều chỉnh sát bài toán RGB → Depth** | **Slide 4** *(bảng 3 cột tinh gọn, trích dẫn 4 bài báo gốc)* |
| 3 | `[x]` **Chứng minh mạnh / yếu bằng số liệu thật** | **Slides 10–15** *(bảng số liệu gọn, đường cong học tập, định tính NYU/KITTI & bảng tổng hợp 6 mô hình)* |
| 4 | `[x]` **Lý do chọn bộ dữ liệu — khác gì nhau?** | **Slide 5** *(bảng 5 tiêu chí cốt lõi)* & **Phụ lục A1** *(thống kê đầy đủ 2,101 ảnh)* |
| 5 | `[x]` **Công cụ sử dụng (dùng để làm gì, vì sao chọn?)** | **Slide 6** *(4 nhóm công cụ ML/DL & Demo 3D, đúng mục đích)* |
| 6 | `[x]` **Giải thích rõ vì sao chọn các chỉ số đánh giá** | **Slide 6 & Slide 7** *(Crop, Scale/Shift, AbsRel vs RMSE vs $\delta_1,\delta_2,\delta_3$ & 3D Point Cloud)* |

---

## PHẦN CHÍNH: 17 SLIDES (THỜI LƯỢNG ~10 PHÚT)

- **Slide 1 — Trang bìa:** Đề tài, 4 thành viên Nhóm 2, link GitHub Repo.
- **Slide 2 — Đặt vấn đề & Mục tiêu đề tài:** Bài toán RGB 2D → Depth 3D (*ill-posed*, mất $Z$, *scale ambiguity*), hướng sinh ảnh có điều kiện và 4 mục tiêu cốt lõi.
- **Slide 3 — Tóm tắt 4 Giải pháp & Lý do chọn 2 mô hình Diffusion:** Cơ chế `Pix2Pix (cGAN)`, `Marigold (Multi-step)`, `DepthFM (ODE)`, `Lotus (1-step)` + Baseline `DA-V2`; hộp KPI `47.2% vs 95.0%` tại $T = 1$ *(chi tiết tại Phụ lục A2)*.
- **Slide 4 — Điểm mạnh / yếu điều chỉnh sát bài toán RGB → Depth:** Bảng 3 cột gắn trích dẫn 4 bài báo gốc (`Isola et al., CVPR'17`, `Gui et al., AAAI'25`, `He et al., ICLR'25`, `Ke et al., CVPR'24`); dẫn chứng thực nghiệm tại Slides 10–15.
- **Slide 5 — Lý do chọn 3 Bộ dữ liệu — Khác biệt cốt lõi:** Bảng đối chiếu `NYU Depth v2` (`100%`, `0.7–10 m`, `4:3`), `KITTI Eigen Test` (`15.3%` LiDAR, `2–80 m`, `3.31:1`) và `real_photos/`.
- **Slide 6 — Công cụ triển khai & Chuẩn đánh giá công bằng:**
  - Trái: `PyTorch + AMP FP16`, `HF diffusers/transformers & CompVis/depth-fm`, `h5py/OpenCV/NumPy/SciPy`, `Google Colab Pro (GPU L4) / Kaggle & Gradio + Plotly`.
  - Phải: `Eigen Crop`, `Garg Crop (15.3% → 26.8%)`, `Scale/Shift (s > 0)`.
- **Slide 7 — Ý nghĩa & Lý do dùng đồng thời các chỉ số đánh giá:** `AbsRel`, `RMSE`, $\delta_1/\delta_2/\delta_3$, `Latency & VRAM`, `Định tính & 3D Point Cloud`.
- **Slide 8 — Phân công chi tiết & Tiến độ từng thành viên:** Bảng 3 cột (`Thành viên` | `Mô hình phụ trách` | `Nhiệm vụ`) cho Đức (`20250792E`), Hương (`20251084E`), Quang (`20250756E`), Mạnh (`20225361`).
- **Slide 9 — Pipeline dữ liệu & Hệ thống đánh giá chung *(Tiền xử lý dữ liệu & chuẩn chấm điểm — KHÔNG phải MLOps)*:** Sửa xoay trục HDF5 `h5py`, tách nội bộ `715/80` chống *data leakage*, chuẩn hóa `652` ảnh KITTI (`uint16/256.0`), chuẩn đầu ra chung & `eval/evaluate.py` + hình `data_sanity_check.png`.
- **Slide 10 — Huấn luyện & Ablation Pix2Pix — Bảng số liệu:** Bảng 3 cấu hình (`cGAN+L1 256`, `L1-only 256`, `cGAN+L1 512`) + 2 thẻ kết luận Ablation (`-6.2% AbsRel`, `+3.4% δ₁`; `256` tối ưu hơn `512`).
- **Slide 11 — Vai trò điều chuẩn PatchGAN:** Đồ thị `pix2pix_training_curves.png` + 2 hộp KPI (`Epoch 25 → Epoch 170`, `41.1 phút best val Epoch 105`).
- **Slide 12 — Đánh giá định tính Pix2Pix trên NYU Test:** Hình `pix2pix_qualitative_comparison.png` + 2 hộp nhận xét (`cGAN+L1` sắc biên vs `L1-only` nhòe biên; ca lỗi ngược sáng `#00188`).
- **Slide 13 — Cross-Domain Shift (NYU → KITTI) & KS-Test:** Hình `pix2pix_kitti_cross_domain.png` + biểu đồ kiểm định thống kê KS-test + 3 hộp KPI (`11/11 drift, p < 0.002`, `kẹt 2.58 ± 0.24 m`, `δ₁: 68.7% → 35.2%`).
- **Slide 14 — Benchmark DepthFM — Flow Matching:** Bảng gọn `depthfm.csv` (`NYU 654`: `0.0986 / 0.360 m / 90.14%`; `KITTI 652`: `0.1830 / 4.101 m / 69.81%`) + 3 thẻ phân tích & hướng tối ưu vòng Ablation.
- **Slide 15 — Bảng đối chiếu tổng hợp toàn nhóm (NYU & KITTI):** Bảng gọn 6 mô hình (`DA-V2-Base`, `Lotus-G`, `Lotus-D`, `DepthFM`, `Pix2Pix 256`, `Marigold s10_e5 †`) với `AbsRel / RMSE / δ₁` và `Độ tụt δ₁`.
- **Slide 16 — Tài liệu tham khảo:** Đúng 5 bài báo mô hình triển khai (`CVPR'17`, `CVPR'24`, `AAAI'25`, `ICLR'25`, `NeurIPS'24`) và 5 bài báo bộ dữ liệu/chuẩn đánh giá (`NYU v2`, `KITTI`, `Eigen`, `Garg`, `MiDaS`).
- **Slide 17 — Thank You & Q&A:** Giao diện chuẩn HUST.

---

## PHỤ LỤC Q&A (BACKUP SLIDES — SLIDE 18–19)

- **Slide 18 (`Phụ lục A1`):** Bảng đầy đủ 5 chỉ số (`AbsRel, RMSE, δ₁, δ₂, δ₃`) của 6 mô hình + bảng thống kê phân bố thực đo `2,101` ảnh (`train_715`, `val_80`, `test_654`, `abl_100`, `kitti_652`).
- **Slide 19 (`Phụ lục A2`):** Bảng 6 cấu hình Ablation Marigold (`s1_e1 → s10_e10` trên `nyu_ablation_100`, Tesla T4) chứng minh sụp đổ ở 1 bước (`47.24%`) và đánh đổi độ trễ (`23.27 s/ảnh`).
