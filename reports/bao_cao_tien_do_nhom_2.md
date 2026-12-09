# DÀN Ý & NỘI DUNG TRÌNH BÀY TIẾN ĐỘ BÀI TẬP LỚN — NHÓM 2

**Đề tài:** Ước lượng ảnh độ sâu từ ảnh màu RGB bằng mô hình tạo sinh
**Đơn vị:** Nhóm 2 — Đại học Bách khoa Hà Nội (HUST)
**Mục tiêu buổi báo cáo:**
1. Tóm tắt ngắn gọn đề tài đã trình bày buổi đầu và **khắc phục triệt để 6 góp ý của giảng viên từ bản slide trước** (`HUST PPT Template 2021 ( Red 3X4).pdf`).
2. Làm rõ **phân công chi tiết từng thành viên** (khắc phục Slide 22 cũ).
3. Tập trung trình bày **các kết quả thực nghiệm đã hoàn thành thực tế** (Đức `20250792E` & Hương `20251084E`).

---

## BẢNG ĐỐI SOÁT 6 GÓP Ý TỪ BÁO CÁO TRƯỚC (CHECKLIST ĐÃ XỬ LÝ)

| STT | Góp ý cần lưu ý từ báo cáo trước | Đã bổ sung & giải quyết tại |
| :-: | :--- | :--- |
| 1 | `[x]` **Tại sao chọn 2 mô hình Diffusion (`Marigold` & `Lotus`)?** | **Slide 2** *(tách rõ 4 cơ chế tạo sinh: Multi-step $\epsilon$-pred vs 1-step $x_0$-pred + Lotus-G/D)* |
| 2 | `[x]` **Điểm mạnh / yếu điều chỉnh sát bài toán RGB → Depth** | **Slide 3** *(viết lại hoàn toàn bảng ưu–nhược gắn với scale ambiguity, biên vật thể, zero-shot, tốc độ)* |
| 3 | `[x]` **Chứng minh mạnh / yếu bằng cơ sở & số liệu thật** | **Slide 3, Slide 8–12** *(chứng minh bằng số liệu thật của Pix2Pix, Lotus-G/D, DA-V2, Ablation & KS-test)* |
| 4 | `[x]` **Lý do chọn bộ dữ liệu — khác gì nhau?** | **Slide 4** *(bảng đối chiếu 6 tiêu chí thực đo trên 2,101 ảnh: cảm biến, mật độ, tầm đo, tỷ lệ khung hình, KS-test)* |
| 5 | `[x]` **Công cụ sử dụng (dùng để làm gì, vì sao chọn?)** | **Slide 5** *(phân nhóm rõ vai trò từng công cụ, không liệt kê chung chung)* |
| 6 | `[x]` **Giải thích rõ vì sao chọn các chỉ số đánh giá** | **Slide 5 & Slide 6** *(giải thích Eigen/Garg Crop, Scale/Shift, AbsRel vs RMSE vs $\delta_1,\delta_2,\delta_3$ & 3D Point Cloud)* |

---

## CẤU TRÚC SLIDE ĐỀ XUẤT (14 SLIDES — THỜI LƯỢNG 10–12 PHÚT)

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

### SLIDE 2: TÓM TẮT ĐỀ TÀI & LÝ DO CHỌN 4 CƠ CHẾ (VÌ SAO CÓ 2 MÔ HÌNH DIFFUSION?)
*(Giải quyết góp ý `[x] 2 mô hình dfs ?` và lỗi Slide 4 vs Slide 6 buổi trước)*

- **Bài toán:** Từ 1 ảnh RGB đơn → sinh bản đồ độ sâu dày đặc (*ill-posed*, mất chiều sâu $Z$, tồn tại bất định thang đo).
- **4 cơ chế tạo sinh khác biệt nhau về bản chất + 1 Baseline đối chiếu:**
  1. **Conditional GAN — Pix2Pix:** Học có giám sát từ đầu bằng cặp `(RGB, Depth)` → đại diện **sinh 1 bước không cần tiền huấn luyện**.
  2. **Multi-step Diffusion — Marigold:** Khử nhiễu lặp nhiều bước ($T = 10\text{--}50$), dự đoán **nhiễu $\epsilon$** (*$\epsilon$-prediction*) kết hợp *test-time ensemble* từ Stable Diffusion.
  3. **Flow Matching — DepthFM:** Học **trường vận tốc** đi theo quỹ đạo thẳng từ ảnh sang độ sâu → giảm mạnh xuống còn **2–4 bước**.
  4. **1-step Diffusion — Lotus (`Lotus-G` & `Lotus-D`):** Đổi mục tiêu sang dự đoán trực tiếp **latent sạch $x_0$** (*$x_0$-prediction*) chỉ trong **1 bước duy nhất ($T = 1$)** kèm *detail preserver*.
  - **Baseline phi tạo sinh (Discriminative):** **Depth Anything V2-Base** để đối chiếu xem mô hình tạo sinh đang đứng ở đâu so với mô hình hồi quy hiện đại.
- **Tại sao chọn CẢ 2 mô hình Diffusion (`Marigold` và `Lotus`)?**
  1. **Khác nhau hoàn toàn về cơ chế lấy mẫu & mục tiêu huấn luyện:** `Marigold` là *multi-step $\epsilon$-prediction* (chậm, cần lặp nhiều bước + ensemble), còn `Lotus` là *1-step $x_0$-prediction* (tối ưu hóa bước nhảy từ 50 bước xuống 1 bước).
  2. **Cho phép thí nghiệm đối chứng "Sinh vs. Hồi quy" trên cùng một kiến trúc:** `Lotus` có song song **`Lotus-G`** (tạo sinh có nhiễu đầu vào) và **`Lotus-D`** (hồi quy trực tiếp không nhiễu) → trả lời trực tiếp câu hỏi khoa học *"bản thân tính tạo sinh đóng góp gì cho độ sâu?"*.

---

### SLIDE 3: PHÂN TÍCH ĐIỂM MẠNH / YẾU THEO BÀI TOÁN RGB → DEPTH & CHỨNG MINH
*(Giải quyết góp ý `[x] điểm mạnh yếu điều chỉnh lại cho bài toán` và `[x] chứng minh mạnh yếu` — thay thế Slide 14 cũ quá chung chung)*

| Cơ chế / Mô hình | Điểm mạnh **đối với bài toán ước lượng độ sâu** | Điểm yếu **đối với bài toán ước lượng độ sâu** | Chứng minh (Cơ sở & Số liệu thực nghiệm) |
| :--- | :--- | :--- | :--- |
| **Pix2Pix**<br>*(cGAN supervised)* | • Học trực tiếp **độ sâu mét tuyệt đối (`metric_depth`)** không cần căn chỉnh nếu đúng miền.<br>• Suy luận 1 bước siêu nhanh, nhẹ, đáp ứng **thời gian thực**.<br>• Nhánh PatchGAN giữ **biên vật thể sắc nét** hơn hồi quy $L_1$ thuần. | • **Bị khóa chặt trong miền huấn luyện** (`0–10 m` phòng kín), không tổng quát hóa *zero-shot* sang ngoài trời.<br>• Dễ lệch thang đo toàn cục khi ánh sáng thay đổi; phụ thuộc mạnh vào cỡ tập nhãn ghép cặp. | **Đã chứng minh thực nghiệm:**<br>• Ablation: `cGAN+L1` giảm `6.2%` `AbsRel` direct và tăng `+3.4%` $\delta_1$ so với `L1-only` (biên sắc nét rõ trên Hình Slide 10).<br>• Cross-domain KITTI: $\delta_1$ sập từ `68.7% → 35.2%`; KS-test chỉ ra độ sâu dự đoán bị kẹt quanh `2.58 m` thay vì `80 m`. |
| **Lotus (`G` & `D`)**<br>*(1-step Diffusion)* | • Kế thừa tri thức hình học 3D từ Stable Diffusion → **zero-shot cực tốt cả trong nhà & ngoài trời** chỉ với **1 bước**.<br>• `Lotus-G` giữ chi tiết/độ chính xác tương đối (`AbsRel`) sát baseline; `Lotus-D` ổn định, ít ngoại lai vùng xa (`RMSE` thấp nhất). | • Chỉ dự đoán độ sâu tương đối (*affine-invariant*), bắt buộc căn chỉnh Scale/Shift để lấy đơn vị mét.<br>• `Lotus-G` ở không gian `disparity` dễ bị khuếch đại nhiễu ở vùng xa `40–80 m` (tăng `RMSE`). | **Đã chứng minh thực nghiệm:**<br>• NYU: `δ₁ = 95.0%` (`AbsRel = 0.0641`, giảm `3.3×` so với Pix2Pix).<br>• KITTI zero-shot: `Lotus-G` đạt `AbsRel = 0.0851` (ngang `DA-V2` `0.0847`); `Lotus-D` vô địch `RMSE = 3.075 m` (thấp hơn `DA-V2` `14.7%` và `Lotus-G` `23.2%`), độ tụt $\delta_1$ chỉ `-2.01%`. |
| **Marigold**<br>*(Multi-step Diffusion)* | • Khử nhiễu lặp nhiều bước + *ensemble* giúp tái tạo **biên vật thể mảnh, độ chi tiết mịn** và độ bền cao trên cảnh phức tạp (kính, vật nhỏ). | • **Độ trễ rất lớn** do lặp nhiều bước UNet × nhiều lần ensemble → khó dùng thời gian thực.<br>• Đầu ra *affine-invariant*, cần Scale/Shift. | *Cơ sở lý thuyết (Ke et al., CVPR 2024) + đang kiểm chứng bằng Ablation `steps` $\in \{1,4,10,50\}$ & `ensemble` $\in \{1,5,10\}$ của Mạnh.* |
| **DepthFM**<br>*(Flow Matching)* | • Quỹ đạo thẳng (ODE) giúp đạt chất lượng gần Diffusion nhiều bước chỉ trong **2–4 bước** → cân bằng tốc độ – độ chính xác cho ước lượng độ sâu. | • Chất lượng nhạy với bộ giải ODE và số bước lấy mẫu; chỉ dự đoán độ sâu tương đối (*affine-invariant*). | *Cơ sở lý thuyết (Gui et al., AAAI 2025) + đang kiểm chứng bằng Ablation `1-step` vs `2/4/10-step` của Quang.* |

---

### SLIDE 4: LÝ DO CHỌN BỘ DỮ LIỆU — SỰ KHÁC BIỆT CỐT LÕI GIỮA CÁC TẬP
*(Giải quyết góp ý `[x] lý do chọn bộ dữ liệu (khác gì nhau ?)` — dùng 100% số liệu thực đo trên `2,101` ảnh của dự án)*

| Tiêu chí so sánh | **NYU Depth v2** *(Trong nhà)* | **KITTI Eigen Test** *(Ngoài trời)* | **`real_photos/`** *(Ảnh tự chụp)* |
| :--- | :--- | :--- | :--- |
| **Cảm biến & Vật lý đo** | Microsoft **Kinect v1** (ánh sáng cấu trúc hồng ngoại) | **Velodyne HDL-64E LiDAR** 64 tia laser + camera stereo | Camera điện thoại thông thường |
| **Quy mô & Chia tập** | `1,449` cặp: **`715` train / `80` val nội bộ / `654` test** (`Eigen Split`, + `100` ảnh Ablation cố định `seed=42`) | **`652` cặp test chuẩn học thuật** (trích từ gói đánh giá Marigold/ETH thay vì bộ thô 190 GB) | **`10–15` ảnh** tự thu thập (trong nhà, ngoài trời, gương/kính, thiếu sáng) |
| **Mật độ nhãn độ sâu** | **Dày đặc `100.00%`** (đã nội suy lấp kín lỗ Kinect) | **Rất thưa:** chỉ **`15.28%`** toàn ảnh có điểm LiDAR (**`84.72%` pixel = `0` khuyết**, đặc biệt bầu trời) | Không có nhãn GT (đánh giá định tính & Demo 3D) |
| **Dải khoảng cách thực đo** | **`0.71 – 9.99 m`**<br>Mean: **`2.74 m`** \| `p95`: **`4.41 m`** | **`2.01 – 80.00 m`** *(xa gấp `8×`)*<br>Mean: **`15.67 m`** *(gấp `5.7×`)* \| `p95`: **`39.62 m`** *(gấp `9.0×`)* | Đa dạng khoảng cách & ánh sáng thực tế |
| **Hình học khung hình** | Cố định `480 × 640` (tỷ lệ **`1.33:1`**) | 5 biến thể hiệu chỉnh quanh `375 × 1242` (tỷ lệ siêu rộng **`3.31:1`**) | Tỷ lệ dọc/ngang tự nhiên |
| **Vai trò trong đề tài** | Huấn luyện có giám sát Pix2Pix + đánh giá độ chính xác **in-domain** trong nhà | Thử thách **zero-shot cross-domain** ngoài trời (KS-test xác nhận `8/8` đặc trưng RGB dịch chuyển mạnh) | Kiểm chứng độ bền **in-the-wild** (gương, kính, thiếu sáng) & Demo 3D |

---

### SLIDE 5: CÔNG CỤ TRIỂN KHAI & CHUẨN ĐÁNH GIÁ CÔNG BẰNG
*(Giải quyết góp ý `[x] công cụ` & mở đầu `[x] chỉ số đánh giá ?`)*

#### 1. Hệ sinh thái Công cụ — Lý do lựa chọn cụ thể
| Nhóm công cụ | Vai trò cụ thể trong dự án | Vì sao lựa chọn? |
| :--- | :--- | :--- |
| **PyTorch + AMP FP16** | Cài đặt & huấn luyện từ đầu Pix2Pix; chạy suy luận toàn bộ 5 mô hình | Linh hoạt tự xây kiến trúc U-Net/PatchGAN, hỗ trợ FP16 giảm VRAM và tăng tốc ~2× |
| **HF `diffusers` & `transformers`** | Nạp checkpoint chính thức **Marigold**, **Lotus**, **Depth Anything V2** | Chuẩn hóa pipeline suy luận, tránh sai lệch trọng số so với paper gốc |
| **`h5py`, `OpenCV`, `NumPy`, `SciPy`** | Sửa xoay trục HDF5 NYU, đọc PNG 16-bit KITTI, cửa sổ trượt cosine, kiểm định KS-test | Xử lý chính xác dữ liệu khoa học (`float32`, `uint16`), không nén mất dữ liệu |
| **Colab Pro (`NVIDIA L4`) + `google-colab-cli`** | Huấn luyện 3 cấu hình Pix2Pix & chạy benchmark GPU tập trung | Tự động đẩy source, chạy & tắt VM tiết kiệm chi phí (3 run Pix2Pix hết `5.63` CU) |
| **GitHub, `Hydra`, `Pytest`, CI/Docker/CML, `ONNX`, `Gradio+Plotly`** | Quản lý cấu hình ablation, kiểm thử tự động (`17/17`), tối ưu suy luận & dựng Demo 3D | Đảm bảo cả 4 thành viên làm việc độc lập nhưng **tái lập 100%** và chấm chung 1 chuẩn |

#### 2. Tại sao bắt buộc dùng `Eigen/Garg Crop` & căn chỉnh `Scale/Shift`?
- **Eigen Crop (NYU `[45:471, 41:601]`):** Bỏ viền ngoài nơi cảm biến RGB và hồng ngoại Kinect bị lệch góc nhìn (nhãn nội suy nhiễu).
- **Garg Crop (KITTI `[0.4081H:0.9919H, 0.0359W:0.9641W]`):** Bỏ ~40% vùng bầu trời phía trên không có tia LiDAR, tập trung vào mặt đường & vật cản (mật độ LiDAR tăng `15.3% → 26.8%`).
- **Căn chỉnh `Scale/Shift` ($s \cdot \hat{y} + t$ với $s > 0$):** Các mô hình tạo sinh tiền huấn luyện chỉ xuất độ sâu tương đối (`depth` hoặc `disparity` $1/d$) không có đơn vị mét → bình phương tối thiểu đưa mọi mô hình về cùng hệ mét (ràng buộc $s > 0$ để không lật gần–xa). Riêng Pix2Pix chấm cả `direct` (mét thật) và `aligned` (so ngang hàng).

---

### SLIDE 6: Ý NGHĨA & LÝ DO DÙNG ĐỒNG THỜI CÁC CHỈ SỐ ĐÁNH GIÁ
*(Giải quyết triệt để góp ý `[x] chỉ số đánh giá ?`)*

Mỗi thang đo bắt một loại lỗi khác nhau — dùng đơn lẻ sẽ gây đánh giá phiến diện:

| Thang đo | Công thức / Bản chất | Lý do bắt buộc sử dụng trong bài toán ước lượng độ sâu |
| :--- | :--- | :--- |
| **`AbsRel`** ↓ | $\frac{1}{N}\sum \frac{\|d_i - \hat{d}_i\|}{d_i}$ | **Công bằng theo khoảng cách & không phụ thuộc đơn vị:** Sai `0.5 m` ở khoảng cách `1 m` là lỗi nặng (`50%`), nhưng ở `50 m` chỉ là `1%`. Cho phép so sánh công bằng giữa NYU và KITTI. |
| **`RMSE`** ↓ *(mét)* | $\sqrt{\frac{1}{N}\sum (d_i - \hat{d}_i)^2}$ | **Phạt rất nặng các lỗi ngoại lai lớn (*outliers*):** Nhờ bình phương sai số, phát hiện ngay các mô hình bị vọt sai ở khoảng cách xa *(VD thực tế của nhóm: `Lotus-G` thắng `AbsRel` nhưng `Lotus-D` thắng đậm `RMSE` `3.075 m` vs `4.006 m` trên KITTI)*. |
| **$\delta_1, \delta_2, \delta_3$** ↑ | % pixel có $\max\!\left(\frac{\hat{d}_i}{d_i}, \frac{d_i}{\hat{d}_i}\right) < 1.25^k$ | **Tránh bị vài % pixel lỗi nặng kéo lệch như trung bình:** Đo trực tiếp % diện tích ảnh "đạt chuẩn" ở 3 mức — **$\delta_1$** (<25%, ngưỡng chặt thực dụng), **$\delta_2$** (<56%, cấu trúc tổng thể), **$\delta_3$** (<95%, bắt lỗi sụp đổ nghiêm trọng). |
| **Latency & VRAM** | ms/ảnh (FPS) & Peak VRAM (GB) | Phản ánh đúng trọng tâm đánh đổi **Chất lượng – Tốc độ – Tài nguyên (Pareto)** giữa 4 cơ chế tạo sinh *(sẽ đo chuẩn hóa cùng 1 GPU ở bước sau)*. |
| **Định tính & 3D Point Cloud** | Lưới colormap `Inferno` (2–98%) + chiếu ngược $(X, Y, Z)$ | Bản đồ 2D nhìn mượt vẫn có thể bị cong tường hoặc kéo vệt biên (*flying pixels*) — xoay khối 3D giúp kiểm chứng hình học trung thực nhất. |

---

### SLIDE 7: PHÂN CÔNG CHI TIẾT CÔNG VIỆC TỪNG THÀNH VIÊN & TIẾN ĐỘ *(TRỌNG TÂM)*
*(Thay thế Slide 22 cũ bị gộp chung — làm rõ từng đầu mối, sản phẩm bàn giao và trạng thái)*

| Thành viên (MSSV) | Mô hình phụ trách | Nhiệm vụ kỹ thuật riêng phụ trách | Sản phẩm bàn giao (Deliverables) | Trạng thái |
| :--- | :--- | :--- | :--- | :---: |
| **Hoàng Trần Minh Đức**<br>*(20250792E)* | **Pix2Pix**<br>*(Conditional GAN)* | • Pipeline tiền xử lý & khóa dữ liệu chung NYU v2 + KITTI<br>• Script chấm điểm thống nhất (`eval/evaluate.py`)<br>• Hạ tầng Repo, CI/CD, Docker, FastAPI/ONNX & Drift Monitor<br>• Demo Gradio + 3D Point Cloud (`demo/app.py`) | • Dữ liệu sạch + splits cố định<br>• `evaluate.py` đã kiểm thử<br>• 3 checkpoint Pix2Pix + Ablation + preds<br>• App Demo 3D (giai đoạn tiếp theo) | **~85%**<br>*(Xong Data, Eval, Pix2Pix Full + Ablation, MLOps; còn Demo 3D)* |
| **Phạm Đặng Mai Hương**<br>*(20251084E)* | **Lotus (`G` & `D`)**<br>*(1-step Diffusion)*<br>+ **Depth Anything V2**<br>*(Baseline)* | • Chạy benchmark **Lotus-G**, **Lotus-D** và baseline **Depth Anything V2-Base** trên toàn bộ NYU (`654`) & KITTI (`652`)<br>• Ablation **Lotus-G (`ens=1, 5`) vs Lotus-D** trên `nyu_ablation_100.txt`<br>• Tổng hợp bảng định lượng & hoàn thiện Slide HUST | • `final_benchmark_summary_2.csv` (đủ NYU `654` & KITTI `652` cho cả 3 model)<br>• Dữ liệu Ablation Lotus-G vs Lotus-D<br>• Bộ Slide báo cáo cuối kỳ | **~80%**<br>*(Xong 100% benchmark độ chính xác NYU & KITTI cho 3 model; còn Ablation ens=5 & Slide cuối)* |
| **Phạm Đức Mạnh**<br>*(20225361)* | **Marigold**<br>*(Multi-step Diffusion)* | • Chạy benchmark Marigold (`steps=10, ens=5`) trên NYU & KITTI<br>• Ablation `steps` $\in \{1,4,10,50\}$ & `ensemble` $\in \{1,5,10\}$ trên `nyu_ablation_100.txt`<br>• Thu thập bộ ảnh thực tế `real_photos/` & vẽ biểu đồ Pareto | • `preds/marigold_*` (`.npy` + `perf.json`)<br>• Dữ liệu Ablation Marigold<br>• Bộ ảnh `real_photos/` & biểu đồ Pareto | *[Điền % thực tế trước giờ báo cáo]* |
| **Nguyễn Đức Quang**<br>*(20250756E)* | **DepthFM**<br>*(Flow Matching)* | • Chạy benchmark DepthFM (`steps=2/4, ens=4`) trên NYU & KITTI<br>• Ablation 1-step vs multi-step & ensemble trên `nyu_ablation_100.txt`<br>• Đo chuẩn hóa `FPS / Latency / VRAM` trên cùng 1 GPU<br>• Viết `eval/visualize.py` dựng lưới định tính & phân tích biên | • `preds/depthfm_*` (`.npy` + `perf.json`)<br>• Bảng hiệu năng chuẩn cùng GPU<br>• Lưới trực quan & zoom-in biên vật thể | *[Điền % thực tế trước giờ báo cáo]* |

---

### SLIDE 8: KẾT QUẢ 1 — PIPELINE DỮ LIỆU & HỆ THỐNG ĐÁNH GIÁ CHUNG *(Đức — 20250792E)*
- **Đã hoàn tất & kiểm chứng 100%:**
  - Sửa lỗi xoay trục HDF5 `h5py` của NYU v2 (`(C,W,H) → (480,640,3)`), tách chặt nội bộ `715/80` (`seed=42`) chống rò rỉ tập `654` test.
  - Chuẩn hóa `652` cặp KITTI `uint16` gốc (`/ 256.0`) và 5 biến thể kích thước bằng Garg Crop theo tỷ lệ; xử lý tỷ lệ siêu rộng `3.31:1` bằng **cửa sổ trượt ngang trộn mượt cosine** cho Pix2Pix.
  - Hoàn thiện `eval/evaluate.py` hỗ trợ đủ 3 `output_space` (`depth`, `disparity`, `metric_depth`).
- **Hình chèn vào slide:** [eval/results/data_sanity_check.png](../eval/results/data_sanity_check.png).

---

### SLIDE 9: KẾT QUẢ 2 — HUẤN LUYỆN & ABLATION PIX2PIX *(Đức — 20250792E)*
- **3 cấu hình huấn luyện hoàn chỉnh trên GPU NVIDIA L4 (`AMP FP16`, `seed=42`):**
  - `pix2pix_nyu_256` (`cGAN+L1`, `54.41M + 2.77M`, 200 ep, `18.1 phút`, best val epoch **170**)
  - `pix2pix_nyu_256_l1only` (`L1-only`, 200 ep, `17.6 phút`, best val sớm ở epoch **25**)
  - `pix2pix_nyu_512` (`cGAN+L1`, `66.99M + 2.77M`, 150 ep, `41.1 phút`, best val epoch **105**)

| Cấu hình Pix2Pix | NYU Test `direct`<br>(`AbsRel` / `RMSE` / $\delta_1$) | NYU Test `aligned`<br>(`AbsRel` / `RMSE` / $\delta_1$) | NYU Ablation 100 `aligned`<br>(`AbsRel` / $\delta_1$) | KITTI `aligned`<br>(`AbsRel` / `RMSE` / $\delta_1$) |
| :--- | :---: | :---: | :---: | :---: |
| **`pix2pix_nyu_256`** *(cGAN+L1)* | **`0.2846`** / **`0.923`** / **`52.3%`** | **`0.2120`** / **`0.660`** / **`68.7%`** | **`0.2031`** / **`69.6%`** | **`0.4418`** / **`9.144`** / **`35.2%`** |
| `pix2pix_nyu_256_l1only` *(L1-only)* | `0.3033` / `0.975` / `48.9%` | `0.2140` / `0.664` / `67.6%` | `0.2091` / `67.9%` | `0.4419` / `9.233` / `34.8%` |
| `pix2pix_nyu_512` *(cGAN+L1)* | `0.2878` / `0.949` / `50.2%` | `0.2159` / `0.673` / `68.2%` | `0.2098` / `68.7%` | `0.4682` / `9.444` / `32.3%` |

- **Phát hiện chính:** Nhánh PatchGAN vừa làm sắc nét biên vừa đóng vai trò **điều chuẩn cấu trúc** (tránh bão hòa sớm ở epoch 25 như `L1-only`), còn `512×512` bị quá khớp nhẹ trên `715` ảnh train.
- **Hình chèn vào slide:** [eval/results/pix2pix_training_curves.png](../eval/results/pix2pix_training_curves.png).

---

### SLIDE 10: KẾT QUẢ 3 — PHÂN TÍCH ĐỊNH TÍNH PIX2PIX TRÊN NYU DEPTH V2 *(Đức — 20250792E)*
- `L1-only` nhòe biên nặng ở lưng ghế, khung cửa, giá sách; `cGAN + L1 (256)` giữ đường biên sắc nét, đạt `direct AbsRel = 0.10–0.15` ở các cảnh phòng chuẩn (`#00554`, `#00972`).
- Lỗi điển hình: nhiễu hạt PatchGAN nhẹ trên tường phẳng, khó khăn ở cửa sổ ngược sáng (`#00188`) và bề mặt tối phản xạ.
- **Hình chèn vào slide:** [eval/results/pix2pix_qualitative_comparison.png](../eval/results/pix2pix_qualitative_comparison.png).

---

### SLIDE 11: KẾT QUẢ 4 — PHÂN TÍCH CROSS-DOMAIN SHIFT (NYU → KITTI) *(Đức — 20250792E)*
- Khi chuyển sang KITTI (`2–80 m`), `Pix2Pix 256` tăng sai số mạnh (`direct AbsRel = 0.8046`, `aligned = 0.4418`, $\delta_1 = 35.2\%$).
- **Kiểm định KS-test 2 mẫu (`200/200` ảnh):** **`11/11` đặc trưng dịch chuyển mạnh ($p < 0.002$)** (`aspect_ratio KS=1.00`, `edge_density` tăng `+59%`); trung bình độ sâu dự đoán bị kẹt quanh **`2.58 m ± 0.24 m`** (`p95 = 3.91 m`) và nhận nhầm bầu trời sáng thành trần nhà gần.
- **Hình chèn vào slide:** [eval/results/pix2pix_kitti_cross_domain.png](../eval/results/pix2pix_kitti_cross_domain.png) *(kèm nhỏ [drift_pix2pix_nyu_test_vs_pix2pix_kitti_test.png](../monitoring/reports/drift_pix2pix_nyu_test_vs_pix2pix_kitti_test.png))*.

---

### SLIDE 12: KẾT QUẢ 5 — LOTUS (`G` & `D`), BASELINE DA-V2 & ĐỐI CHIẾU TỔNG HỢP *(Hương — 20251084E & Đức — 20250792E)*
*(Trích từ [final_benchmark_summary_2.csv](../final_benchmark_summary_2.csv) & [pix2pix_all_ablation.csv](../eval/results/pix2pix_all_ablation.csv) — chế độ `aligned`; phần FPS/VRAM sẽ chuẩn hóa cùng GPU ở giai đoạn sau)*

| Mô hình (Phụ trách) | Cơ chế / Không gian | **NYU Test (`654`)**<br>`AbsRel` ↓ / `RMSE` ↓ / $\delta_1$ ↑ / $\delta_3$ ↑ | **KITTI Test (`652`)**<br>`AbsRel` ↓ / `RMSE` ↓ / $\delta_1$ ↑ / $\delta_3$ ↑ | Độ giảm $\delta_1$<br>*(NYU → KITTI)* |
| :--- | :--- | :---: | :---: | :---: |
| **Depth-Anything-V2-Base** *(Hương)* | Baseline Discriminative (`disparity`) | **`0.0576`** / `0.286` / **`95.89%`** / `99.61%` | **`0.0847`** / `3.605` / **`93.46%`** / **`99.69%`** | `-2.43%` |
| **Lotus-G** *(Hương)* | 1-step Diffusion sinh (`disparity`) | `0.0641` / `0.311` / `94.99%` / `99.58%` | `0.0851` / `4.006` / `92.24%` / `99.64%` | `-2.75%` |
| **Lotus-D** *(Hương)* | 1-step Diffusion hồi quy (`depth`) | `0.0654` / **`0.271`** / `94.82%` / **`99.65%`** | `0.0933` / **`3.075`** / `92.81%` / `99.66%` | **`-2.01%`** |
| **Pix2Pix 256** *(Đức)* | cGAN supervised (`metric_depth`) | `0.2120` / `0.660` / `68.72%` / `96.91%` | `0.4418` / `9.144` / `35.18%` / `83.90%` | `-33.54%` |

- **3 kết luận nổi bật đã được chứng minh bằng số liệu thật:**
  1. **Sức mạnh của tiền huấn luyện (Stable Diffusion prior):** `Lotus` giảm `AbsRel` gấp **`3.3×`** trên NYU và **`5.2×`** trên KITTI zero-shot (`+57.6%` $\delta_1$) so với `Pix2Pix`.
  2. **`Lotus-G` vs `Lotus-D`:** `Lotus-G` bám sát `DA-V2` về `AbsRel` (`0.0851` vs `0.0847` KITTI), còn **`Lotus-D` dẫn đầu tuyệt đối về `RMSE`** trên cả 2 tập (`0.271 m` NYU; `3.075 m` KITTI) và bền nhất khi chuyển miền (`-2.01%`).
  3. **Kiểm chứng thực tế vai trò của `output_space`:** Khi sửa `DA-V2-Base` từ `depth` về đúng `disparity`, `AbsRel` KITTI giảm từ `0.3101 → 0.0847` ($\delta_1$: `45.5% → 93.5%`), chứng minh vai trò thiết yếu của giao thức căn chỉnh chuẩn.

---

### SLIDE 13: HẠ TẦNG KỸ THUẬT & ĐẢM BẢO TÁI LẬP *(Đức — 20250792E)*
- **GitHub Repo chuẩn hóa:** `minhducht239/depth_estimation_project`
  - **Cấu hình & Pipeline:** `Hydra` YAML (`experiment=cgan_l1 | l1_only | cgan_l1_512`) + `DVC` DAG (`dvc.yaml`).
  - **Kiểm thử & CI/CD xanh 100%:** `17/17` unit tests (`pytest`, `74%` coverage), `ruff`, `pre-commit`, GitHub Actions (**CI**, **Auto Docker Build**, **CML** tự xuất bảng kết quả).
  - **Triển khai & Tối ưu:** FastAPI `/predict` + xuất **ONNX Runtime** tăng tốc **`2.34×`** trên CPU (`232.9 ms → 99.6 ms`, sai lệch `< 0.000002 m`).

---

### SLIDE 14: KẾ HOẠCH HOÀN THIỆN GIAI ĐOẠN CUỐI
1. **Mạnh (`20225361`) & Quang (`20250756E`):** Hoàn tất benchmark & ablation trên NYU (`654`), `nyu_ablation_100` và KITTI (`652`) cho **Marigold** và **DepthFM** + thu thập `real_photos/`.
2. **Hương (`20251084E`):** Chạy bổ sung Ablation **Lotus-G (`ens=5`) vs `ens=1` vs Lotus-D** trên `nyu_ablation_100.txt`, ghi rõ phiên bản checkpoint (`v1`/`v2`), và hoàn thiện bộ Slide cuối kỳ (sửa các lỗi nhỏ bản cũ như typo `"depth math"` Slide 13, sơ đồ Lotus Slide 9, bỏ tham khảo thừa `GeoWizard/DA-2K` Slide 24).
3. **Quang & Cả nhóm:** Chuẩn hóa đo **`FPS / Latency / Peak VRAM`** độc lập cho toàn bộ 5 mô hình trên **cùng 1 loại GPU** → vẽ biểu đồ Pareto & lưới so sánh định tính (`eval/visualize.py`).
4. **Đức (`20250792E`):** Xây dựng **Demo Gradio + 3D Point Cloud (`demo/app.py`)** + quay video dự phòng 30–60 giây.

---

## CHECKLIST NHANH TRƯỚC KHI LÊN TRÌNH BÀY
- [x] Đã xử lý đầy đủ **6/6 góp ý từ báo cáo trước** (2 mô hình Diffusion, mạnh–yếu sát bài toán, chứng minh bằng số liệu thật, so sánh 3 bộ dữ liệu, vai trò công cụ, giải thích chi tiết thang đo).
- [x] **Đức (`20250792E`):** Xong Data, `evaluate.py`, Pix2Pix (chính + 2 ablation), MLOps & 4 hình biểu đồ.
- [x] **Hương (`20251084E`):** Xong benchmark độ chính xác đầy đủ NYU `654` & KITTI `652` cho **Lotus-G**, **Lotus-D** & **Depth Anything V2-Base** (`final_benchmark_summary_2.csv`).
- [ ] **Mạnh (`20225361`):** Điền nhanh % tiến độ Marigold + bộ ảnh `real_photos/` vào Slide 7.
- [ ] **Quang (`20250756E`):** Điền nhanh % tiến độ DepthFM vào Slide 7.
- [ ] **Chèn 4 hình đã tạo sẵn trong repo vào slide:**
  1. `eval/results/data_sanity_check.png` → Slide 8
  2. `eval/results/pix2pix_training_curves.png` → Slide 9
  3. `eval/results/pix2pix_qualitative_comparison.png` → Slide 10
  4. `eval/results/pix2pix_kitti_cross_domain.png` → Slide 11
