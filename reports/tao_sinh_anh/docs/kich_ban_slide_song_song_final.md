# KỊCH BẢN THUYẾT TRÌNH KÈM GIẢI THÍCH LÝ THUYẾT CHI TIẾT (22 SLIDES)

**Đề tài:** Ước lượng ảnh độ sâu từ ảnh màu RGB bằng mô hình tạo sinh — **Nhóm 2 (HUST)**
**Khớp 100% từng trang với:** [Bao_cao_Tien_do_Nhom_2_HUST.pptx](Bao_cao_Tien_do_Nhom_2_HUST.pptx) *(20 slides chính ~10–11 phút + 2 Backup Slides Phụ lục `A1`–`A2`; toàn bộ số liệu đã chốt chuẩn `654` ảnh NYU & `652` ảnh KITTI Eigen Test, gồm Marigold `652` ảnh mới nhất).*

**Cách sử dụng tài liệu này:**
- Mỗi slide gồm **3 phần từ trên xuống dưới**: **(1) Trên màn chiếu**, **(2) Giải thích lý thuyết & Thuật ngữ** (đọc trước để hiểu bản chất & trả lời phản biện), và **(3) Nên nói như thế nào? (Speaker Script)** có nhịp chỉ tay `👉` khớp đúng từng con số hiển thị trên màn hình.

---

## PHÂN BỔ THỜI LƯỢNG TỔNG QUAN (20 SLIDES CHÍNH ≈ 10.5 PHÚT)

| Mục lớn | Slides | Thời lượng | Trọng tâm |
| :--- | :---: | :---: | :--- |
| **Trang bìa & `1. Bài toán và mục tiêu`** | Slide 1 – 2 | ~0 phút 55 giây | Mở bài, bài toán *ill-posed*, hướng tạo sinh & 4 mục tiêu |
| **`2. Giải pháp` (Mô hình, Data, Công cụ, Chỉ số, Pipeline)** | Slide 3 – 7 | ~3 phút 25 giây | 4 mô hình (mạnh/yếu + 2 Diffusion), 3 dataset, công cụ/crop/Scale-Shift, 5 thang đo, tiền xử lý |
| **`3. Thử nghiệm mô hình` (Pix2Pix, DepthFM, Marigold, Lotus)** | Slide 8 – 16 | ~4 phút 50 giây | Pix2Pix (5), DepthFM (1), Marigold Ablation (2), Lotus & DA-V2 (1) |
| **`4. Tổng hợp`, `5. Phân công`, `6. TLTK` & Kết thúc** | Slide 17 – 20 | ~1 phút 25 giây | Bảng tổng hợp 6 mô hình, phân công 4 thành viên, TLTK & Q&A *(+ A1–A2)* |

---

## SLIDE 1: TRANG BÌA *(20 giây)*

### 1. Trên màn chiếu
- Tên đề tài, 4 thành viên Nhóm 2 (`Đức 20250792E`, `Hương 20251084E`, `Quang 20250756E`, `Mạnh 20225361`), logo & họa tiết HUST.

### 2. Mục tiêu mở bài
- Giới thiệu gọn 5 mạch chính của bài báo cáo tiến độ: bài toán & mục tiêu → hệ thống giải pháp (mô hình, dữ liệu, công cụ, chỉ số, tiền xử lý) → kết quả thử nghiệm đầy đủ 4 mô hình → bảng tổng hợp → phân công công việc.

### 3. Nên nói như thế nào?
> *"Em xin kính chào Thầy/Cô và các bạn. Hôm nay Nhóm 2 xin trình bày báo cáo tiến độ đề tài **Ước lượng ảnh độ sâu từ ảnh màu RGB bằng mô hình tạo sinh**. Bài trình bày của nhóm đi qua 5 nội dung chính: tóm tắt bài toán và mục tiêu; hệ thống giải pháp cùng giải đáp các góp ý từ buổi đầu; kết quả thử nghiệm thực tế của cả 4 phương án tạo sinh; bảng đối chiếu tổng hợp; và bảng phân công chi tiết công việc từng thành viên."*

---

## SLIDE 2: `1. Bài toán và mục tiêu` *(35 giây)*

### 1. Trên màn chiếu
- **Trên:** Bài toán RGB 2D → bản đồ độ sâu dày đặc, gợi ý đơn mắt, hướng tiếp cận sinh ảnh có điều kiện.
- **Dưới:** 4 mục tiêu (`Đa dạng cơ chế`, `Đánh giá công bằng`, `Phân tích đánh đổi`, `Ứng dụng thực tế`).

### 2. Giải thích lý thuyết & Thuật ngữ
- **Bản đồ độ sâu dày đặc (*Dense Depth Map*):** Ma trận kích thước $H \times W$ cùng cỡ ảnh RGB, mỗi pixel $(u, v)$ lưu khoảng cách thực $d(u, v) > 0$ (mét) từ camera tới điểm bề mặt cảnh tương ứng.
- **Bài toán ngược không đặt chuẩn (*Ill-posed*) & Bất định thang đo (*Scale Ambiguity*):** Phép chiếu phối cảnh biến điểm 3D $(X, Y, Z)$ thành điểm 2D $(u, v) = (f_x X/Z + c_x, \, f_y Y/Z + c_y)$ nên thông tin chiều sâu $Z$ bị mất hoàn toàn. Một vật nhỏ đặt gần tạo hình chiếu giống hệt vật lớn đặt xa → mô hình phải dựa vào **gợi ý đơn mắt (*monocular cues*)** như kích thước quen thuộc, phối cảnh đường thẳng, bóng đổ và độ che khuất.
- **Hướng tiếp cận sinh ảnh có điều kiện (*Conditional Generation*):** Coi ước lượng độ sâu là bài toán sinh $p(\text{depth} \mid \text{RGB})$ thay vì chỉ hồi quy từng pixel, giúp tận dụng tri thức thị giác 3D từ các mô hình nền tảng lớn như Stable Diffusion.

### 3. Nên nói như thế nào?
> 👉 *Chỉ khối trên (Bài toán) → khối dưới (4 Mục tiêu):*
> *"Nhắc lại ngắn gọn đề tài nhóm đã trình bày buổi đầu: đầu vào là **1 ảnh màu RGB 2D**, đầu ra là **bản đồ độ sâu dày đặc** — khoảng cách từ camera tới từng pixel bề mặt. Vì phép chiếu 3D xuống 2D làm mất chiều sâu $Z$ và gây bất định thang đo, đây là bài toán ngược rất khó, buộc mô hình phải học các gợi ý đơn mắt như kích thước vật thể, phối cảnh, bóng đổ và che khuất.*
>
> *Nhóm tiếp cận theo hướng **sinh ảnh có điều kiện** để tận dụng tri thức thị giác từ các mô hình lớn như Stable Diffusion, hướng tới 4 mục tiêu cụ thể: triển khai 4 giải pháp tạo sinh (**Pix2Pix, Marigold, DepthFM, Lotus**), chấm điểm công bằng trên cùng bộ dữ liệu và phép căn chỉnh Scale/Shift, phân tích đánh đổi chất lượng – biên – tốc độ, và kiểm chứng trên ảnh thực tế kèm Demo tái dựng 3D Point Cloud."*

---

## SLIDE 3: `2. Giải pháp: Mô hình` *(55 giây)*

### 1. Trên màn chiếu
- Bảng 3 cột (`Mô hình` | `Điểm mạnh đối với bài toán độ sâu` | `Điểm yếu đối với bài toán độ sâu`) cho 4 phương án: `Pix2Pix (cGAN)`, `DepthFM (Flow Matching)`, `Lotus (G & D — 1-step)`, `Marigold (Multi-step)`.

### 2. Giải thích lý thuyết & Thuật ngữ (và cách trả lời góp ý "Tại sao 2 mô hình Diffusion?")
- **Cơ chế 4 mô hình (trích từ 4 bài báo gốc):**
  1. **Pix2Pix (`Isola et al., CVPR'17`):** Generator U-Net có *skip connections* giữ biên sắc nét + Discriminator PatchGAN `70×70` phân biệt cặp `(RGB, depth map)` thật/giả, tối ưu $\mathcal{L}_{\text{cGAN}} + \lambda L_1$ ($\lambda=100$). Học có giám sát theo cặp (*paired*) nên xuất thẳng độ sâu mét (`metric_depth`), nhưng phụ thuộc cỡ tập nhãn và bị khóa trong miền train trong nhà.
  2. **DepthFM (`Gui et al., AAAI'25`):** Kế thừa Stable Diffusion v2.1 nhưng dùng **Flow Matching** — học trường vận tốc đẩy phân phối ảnh sang độ sâu theo **quỹ đạo thẳng ODE**, rút ngắn xuống chỉ còn `1–4` bước.
  3. **Lotus (`He et al., ICLR'25`):** Đổi mục tiêu Latent Diffusion từ dự đoán nhiễu ($\epsilon$) sang **dự đoán trực tiếp đích sạch ($x_0$-prediction)** trong **1 bước duy nhất** kèm *detail preserver*. Cung cấp 2 chế độ trên cùng kiến trúc: **`Lotus-G`** (giữ nhiễu đầu vào — tạo sinh) và **`Lotus-D`** (bỏ nhiễu — hồi quy xác định, ổn định hơn).
  4. **Marigold (`Ke et al., CVPR'24`):** Tái sử dụng Latent Diffusion của Stable Diffusion, khử nhiễu lặp `10–50` bước theo mục tiêu **dự đoán nhiễu ($\epsilon$-prediction)** + *test-time ensembling* → *zero-shot* ấn tượng, biên mảnh nhưng độ trễ rất lớn.
- **⚠️ Lưu ý sống còn — Giải đáp góp ý *"Tại sao chọn cả 2 mô hình Diffusion (`Marigold` & `Lotus`)?"* ngay tại Slide 3:**
  - Trên bảng có sẵn dòng điểm yếu của Marigold (`sụp nếu ép về 1 bước`) đối lập trực tiếp với dòng điểm mạnh của Lotus (`đổi sang x₀-prediction trong 1 bước` + `Lotus-G vs Lotus-D`). Khi thuyết trình cần nhấn mạnh 2 ý này để trả lời trọn vẹn góp ý buổi 1!
- **Giải thích toán học vì sao `Lotus-G` (`disparity`, $1/d$) dễ khuếch đại nhiễu vùng xa lên `RMSE`:** Với $z = 1/d$, vi phân cho $|\Delta d| \approx d^2 |\Delta z|$ — ở vật xa `60 m` trên KITTI, sai số nhỏ bị nhân $60^2 = 3600$ lần!

### 3. Nên nói như thế nào?
> 👉 *Chỉ lần lượt 4 dòng bảng từ trên xuống dưới, dừng nhấn mạnh ở cặp `Lotus` & `Marigold`:*
> *"Tiếp thu góp ý buổi đầu, nhóm đã viết lại bảng ưu–nhược điểm bám sát bài toán ước lượng độ sâu (trích từ 4 bài báo gốc và sẽ tự chứng minh ở Phần 3):*
> - ***Pix2Pix (cGAN)** học có giám sát theo cặp nên xuất trực tiếp độ sâu mét thật và PatchGAN giữ biên sắc hơn $L_1$ thuần, nhưng lại bị khóa chặt trong miền train trong nhà.*
> - ***DepthFM (Flow Matching)** kế thừa Stable Diffusion v2.1 và đi theo quỹ đạo thẳng ODE nên rút gọn còn `1–4` bước, nhưng đầu ra tương đối cần căn chỉnh Scale/Shift và nhạy cấu hình bước ODE cùng tỷ lệ ảnh.*
> - *Đặc biệt, đây cũng là lý do nhóm chọn **cả 2 mô hình Diffusion (`Marigold` và `Lotus`)**: **Marigold** đại diện cho Diffusion nhiều bước dự đoán nhiễu $\epsilon$ kết hợp ensemble — zero-shot ấn tượng nhưng tốn độ trễ rất lớn và sụp nếu ép về 1 bước; ngược lại **Lotus** cải tiến mục tiêu sang dự đoán thẳng đích sạch $x_0$ chỉ trong **1 bước**, đồng thời tách thành `Lotus-G` (tạo sinh) và `Lotus-D` (hồi quy xác định) để đối chứng trực tiếp lợi ích của tính tạo sinh. Tuy nhiên cả 2 đều xuất độ sâu tương đối (*affine-invariant*), và riêng bản `Lotus-G` dùng *disparity* dễ khuếch đại nhiễu vùng xa lên `RMSE`."*

---

## SLIDE 4: `2. Giải pháp: Dataset` *(35 giây)*

### 1. Trên màn chiếu
- Bảng 4 tiêu chí (`Tiêu chí` | `NYU Depth v2 (Trong nhà)` | `KITTI (Ngoài trời)` | `real_photos/ (Tự chụp)`): Cảm biến đo, Quy mô & Chia tập, Mật độ nhãn độ sâu (`100%` vs `15.3%`), Dải khoảng cách (`0.7–10 m` vs `2–80 m`).

### 2. Giải thích lý thuyết & Thuật ngữ
- **Kinect v1 (NYU Depth v2):** Cảm biến ánh sáng cấu trúc hồng ngoại, chỉ đo trong nhà (`< 10 m`); bộ chuẩn `1,449` ảnh đã được nội suy lấp kín lỗ nên mật độ nhãn đạt `100%`. Tách `715` train / `80` val nội bộ / `654` test (Eigen Split) để huấn luyện Pix2Pix và đánh giá **in-domain**.
- **Velodyne HDL-64E LiDAR (KITTI):** 64 tia laser xoay trên nóc xe, không có tia bắn lên bầu trời → mật độ nhãn toàn ảnh chỉ **`15.3%`** (`84.7%` khuyết), nhưng tầm đo xa tới **`80 m`** (gấp `8×` NYU), khung hình siêu rộng `3.31:1` → thử thách khắt khe cho **zero-shot cross-domain**.
- **`real_photos/` (`10–15` ảnh điện thoại):** Kiểm chứng định tính **in-the-wild** ở các ca bẫy thị giác khó (gương, kính, thiếu sáng) và dựng Demo 3D.

### 3. Nên nói như thế nào?
> 👉 *Chỉ 2 dòng dưới cùng (Mật độ nhãn & Dải khoảng cách) giữa cột NYU và KITTI:*
> *"Về lý do chọn 3 bộ dữ liệu và sự khác biệt giữa chúng: 3 tập đảm nhiệm 3 vai trò hoàn toàn không trùng lặp. **NYU Depth v2** đo bằng Kinect trong nhà có nhãn dày đặc **`100%`**, tầm gần `0.7–10 m`, chia cố định `715` train / `80` val / `654` test để vừa train Pix2Pix vừa chấm **in-domain**. Trái ngược hoàn toàn, **KITTI (`652` ảnh test)** đo bằng LiDAR ngoài trời có tầm xa gấp 8 lần (`2–80 m`) và dữ liệu rất thưa — chỉ **`15.3%`** điểm ảnh có tia LiDAR — dùng để thử thách năng lực **zero-shot khác miền**. Còn **`real_photos/`** kiểm chứng các tình huống thực tế khó như gương, kính, thiếu sáng."*

---

## SLIDE 5: `2. Giải pháp: Công cụ triển khai` *(45 giây)*

### 1. Trên màn chiếu
- **Trái:** 4 nhóm công cụ (`PyTorch + AMP FP16`, `HF diffusers/transformers & CompVis/depth-fm`, `h5py/OpenCV/NumPy/SciPy`, `Google Colab Pro L4 / Kaggle & Gradio + Plotly`).
- **Phải:** 3 thẻ giao thức chấm công bằng (`1. Eigen Crop`, `2. Garg Crop`, `3. Scale/Shift s > 0`).

### 2. Giải thích lý thuyết & Thuật ngữ
- **AMP FP16 (*Automatic Mixed Precision*):** Chạy phép tính nặng ở 16-bit giảm ~45% VRAM và tăng tốc ~2× nhờ Tensor Cores, vẫn giữ trọng số/loss ở 32-bit tránh tràn số.
- **Lý do dùng `h5py` & OpenCV đọc `uint16`:** Ảnh depth KITTI lưu PNG 16-bit (`1/256 m ≈ 3.9 mm`), tránh mở nhầm sang 8-bit làm mất độ phân giải độ sâu.
- **Eigen Crop (`[45:471, 41:601]`):** Bỏ viền mép nhiễu do lệch trục ống kính màu và cảm biến hồng ngoại Kinect.
- **Garg Crop (KITTI):** Bỏ ~40% vùng bầu trời không có tia LiDAR, nâng mật độ điểm hợp lệ từ `15.3%` lên `26.8%`.
- **Căn chỉnh tuyến tính `Scale/Shift` ($s \cdot \hat{y} + t$ với $s > 0$):** Khớp bình phương tối thiểu đưa cả 3 đầu ra (`metric_depth`, `depth` tương đối, `disparity` $1/d$) về cùng hệ mét; ràng buộc **$s > 0$** cấm lật ngược vật gần thành vật xa.

### 3. Nên nói như thế nào?
> 👉 *Chỉ cột công cụ trái → 3 thẻ chuẩn đánh giá phải:*
> *"Về công cụ, nhóm chọn theo đúng mục đích kỹ thuật: **PyTorch + AMP FP16** để tự cài đặt và huấn luyện Pix2Pix; **Hugging Face `diffusers`/`transformers`** cùng repo chính thức **`CompVis/depth-fm`** giữ nguyên trọng số paper gốc của Marigold, Lotus, DA-V2 và DepthFM; **`h5py`, OpenCV và SciPy** bảo toàn dữ liệu khoa học `float32`/`uint16` và kiểm định thống kê; cùng **Colab Pro / Kaggle** chạy GPU và **Gradio + Plotly** cho Demo 3D.*
>
> *Để chấm công bằng 5 mô hình, nhóm áp dụng 3 chuẩn ở cột phải: **Eigen Crop** bỏ viền lệch trục Kinect, **Garg Crop** bỏ ~40% bầu trời trống LiDAR nâng tỷ lệ điểm hợp lệ từ `15.3%` lên `26.8%`, và căn chỉnh **Scale/Shift ($s > 0$)** đưa cả 3 không gian đầu ra về cùng hệ mét mà không lật chiều gần–xa."*

---

## SLIDE 6: `2. Giải pháp: Các chỉ số đánh giá` *(35 giây)*

### 1. Trên màn chiếu
- Bảng 2 cột (`Thang đo` | `Lý do sử dụng`) cho 5 nhóm: `AbsRel`, `RMSE`, `δ₁/δ₂/δ₃`, `Latency & VRAM`, `Định tính & 3D Point Cloud`.

### 2. Giải thích lý thuyết & Thuật ngữ
- **`AbsRel` ($\frac{1}{N}\sum \frac{|d_i - \hat{d}_i|}{d_i}$):** Chia sai số cho khoảng cách thật $d_i$ nên công bằng gần–xa (`0.5 m` ở `1 m` là lỗi nặng `50%`, ở `50 m` chỉ `1%`) và so sánh chéo được giữa NYU và KITTI.
- **`RMSE` ($\sqrt{\frac{1}{N}\sum (d_i - \hat{d}_i)^2}$):** Bình phương sai số nên **phạt rất nặng ngoại lai vùng xa (*outliers*)**.
- **Ngưỡng $\delta_1, \delta_2, \delta_3$:** % pixel có $\max(\hat{d}/d, d/\hat{d}) < 1.25^k$ (`<25%`, `<56%`, `<95%`), không bị vài % pixel gương/kính lỗi nặng kéo lệch trung bình.
- **3D Point Cloud & *Flying Pixels*:** Chiếu ngược $(u, v, \hat{d}) \to (X, Y, Z)$; ảnh 2D bị mờ biên (như `L1-only`) sinh ra các điểm lơ lửng giả giữa vật gần và tường xa gọi là *flying pixels*, xoay 3D sẽ lộ ngay.

### 3. Nên nói như thế nào?
> 👉 *Chỉ lần lượt 5 dòng trên bảng:*
> *"Lý do nhóm dùng đồng thời 5 nhóm thang đo là mỗi chỉ số bắt một loại lỗi khác nhau: **`AbsRel`** công bằng giữa vật gần và xa — sai `0.5 m` ở `1 m` là lỗi `50%`, nhưng ở `50 m` chỉ `1%`; **`RMSE`** bình phương sai số nên phạt rất nặng các ngoại lai vùng xa; bộ ngưỡng **$\delta_1, \delta_2, \delta_3$** đo trực tiếp % diện tích đạt chuẩn để không bị vài % pixel gương/kính kéo lệch trung bình; **Latency & VRAM** đánh giá đường biên Pareto (sẽ đo chuẩn hóa cùng 1 GPU ở giai đoạn cuối); và **3D Point Cloud** phơi bày lỗi cong tường hay *flying pixels* ở biên."*

---

## SLIDE 7: `2. Giải pháp: Pipeline dữ liệu & Hệ thống đánh giá chung` *(40 giây)*

### 1. Trên màn chiếu
- **Trái:** 4 bước tiền xử lý dữ liệu & chuẩn chấm điểm (`h5py` transpose, tách `715/80` anti-leakage, KITTI `uint16/256.0` & 5 độ phân giải, chuẩn đầu ra chung & `eval/evaluate.py`).
- **Phải:** Hình kiểm chứng `data_sanity_check.png`.

### 2. Giải thích lý thuyết & Thuật ngữ
- **Lỗi xoay trục HDF5 `h5py`:** File `.mat` của NYU lưu theo chuẩn MATLAB (*column-major*), đọc bằng Python/NumPy (*row-major*) bị xoay $90^\circ$ → phải chuyển vị về `(480, 640, 3)` và kiểm chứng khớp từng pixel.
- **Chống rò rỉ dữ liệu (*Data Leakage*):** Tách nội bộ `715` train / `80` val (`seed=42`) để chọn checkpoint `best.pt`, giữ nguyên `654` ảnh test hoàn toàn chưa từng chạm tới.
- **5 độ phân giải KITTI:** Do hiệu chỉnh ống kính khác nhau theo từng ngày quay → Garg Crop phải tính theo tỷ lệ phần trăm thay vì tọa độ pixel cố định.

### 3. Nên nói như thế nào?
> 👉 *Chỉ 4 ý bên trái → chỉ hình `data_sanity_check.png` bên phải:*
> *"Để đảm bảo cả 4 mô hình được đánh giá công bằng trên cùng một nền dữ liệu sạch, nhóm đã xử lý triệt để 4 khâu tiền xử lý: thứ nhất, chuyển vị trục HDF5 `h5py` sửa lỗi xoay $90^\circ$ của NYU và kiểm chứng trực quan ảnh đứng thẳng, khớp biên như hình bên phải; thứ hai, tách nội bộ `715` train / `80` val để chống rò rỉ tập `654` test (*data leakage*); thứ ba, giải mã đúng `652` ảnh KITTI `uint16 / 256.0`, lọc `84.7%` điểm trống và hỗ trợ đủ 5 độ phân giải camera; cuối cùng, thống nhất chuẩn đầu ra `.npy` + `perf.json` chấm chung trên 1 script `eval/evaluate.py`."*

---

## SLIDE 8: `3. Thử nghiệm mô hình: Pix2pix` *(Bảng số liệu & 2 Ablation — 40 giây)*

### 1. Trên màn chiếu
- Bảng 3 cấu hình (`pix2pix_nyu_256 cGAN+L1`, `l1only`, `512`) trên 3 cột (`NYU direct`, `NYU aligned`, `KITTI aligned`).
- 2 hộp Ablation bên dưới (`PatchGAN -6.2% AbsRel direct, ep 25 → ep 170`; `256` tối ưu hơn `512`).

### 2. Giải thích lý thuyết & Thuật ngữ
- **Siêu tham số huấn luyện (dùng khi giảng viên hỏi sâu):** Chuẩn hóa RGB và depth `[0, 10 m]` về `[-1, 1]`, lật ngang đồng bộ (`p = 0.5`), optimizer **Adam (`lr = 2×10⁻⁴, β₁ = 0.5, β₂ = 0.999`)**, `batch = 16` (`256`) / `8` (`512`), `lr` giảm tuyến tính nửa sau. Val AbsRel chọn checkpoint (`80` ảnh): `ep 170 = 0.3052` (`256 cGAN`), `ep 25 = 0.3101` (`L1-only`), `ep 105 = 0.2948` (`512`).
- **Chấm `direct` vs `aligned`:** `direct` đo độ chính xác mét tuyệt đối không căn chỉnh (`0.2846`), `aligned` căn chỉnh Scale/Shift (`0.2120`) để so sánh công bằng với các mô hình *affine-invariant*.
- **Lưu ý độ trễ:** Khi suy luận chỉ giữ lại mạng **Generator**, bỏ hoàn toàn **Discriminator PatchGAN** nên không tốn thêm thời gian tính toán.

### 3. Nên nói như thế nào?
> 👉 *Chỉ dòng tô hồng `pix2pix_nyu_256` → 2 hộp Ablation bên dưới:*
> *"Sang Phần 3 — Thử nghiệm mô hình, đầu tiên là **Pix2Pix (cGAN)** tự huấn luyện từ đầu trên GPU NVIDIA L4 với 3 cấu hình. Nhìn vào bảng, **`pix2pix_nyu_256 (cGAN+L1)` thắng ở mọi cột**: so với `L1-only`, thêm PatchGAN giảm **`6.2%` `AbsRel` direct** (`0.3033 → 0.2846`) và tăng **`+3.4%` $\delta_1$** (`48.9% → 52.3%`). Trong khi đó nâng lên `512×512` tăng `23%` tham số (`67.0M`) và tốn gấp `2.3×` thời gian (`41.1 phút`) nhưng bị quá khớp nhẹ trên `715` ảnh train (`aligned AbsRel` `0.2159` vs `0.2120`). Vì vậy `256×256 (cGAN+L1)` là cấu hình tối ưu nhất, và khi suy luận chỉ giữ Generator nên không tăng độ trễ."*

---

## SLIDE 9: `3. Thử nghiệm mô hình: Pix2pix` *(Đường cong học tập — 30 giây)*

### 1. Trên màn chiếu
- Biểu đồ lớn `pix2pix_training_curves.png` (Train L1 Loss | Internal Validation 80 NYU AbsRel | Validation $\delta_1$).

### 2. Giải thích lý thuyết & Thuật ngữ
- **Vai trò điều chuẩn cấu trúc (*Structural Regularizer*) của PatchGAN:** Tối ưu $L_1$ thuần (`L1-only`) hội tụ về trung vị mờ → train loss giảm thấp nhưng validation chạm đáy rất sớm ngay **epoch 25** rồi chững lại. Áp lực đối kháng từ PatchGAN phạt các mảng mờ nên ép U-Net học cấu trúc hình học thật đến tận **epoch 170**.

### 3. Nên nói như thế nào?
> 👉 *Chỉ vào điểm đáy đường xanh đứt (`ep 25`) so với đường đỏ liền (`ep 170`) ở biểu đồ giữa:*
> *"Biểu đồ quá trình hội tụ lý giải trực quan kết quả bảng vừa rồi: đường `L1-only` (xanh đứt) dù train loss thấp nhưng chạm đáy validation ngay từ **epoch 25** rồi không cải thiện thêm vì chỉ học mảng mờ trung bình. Ngược lại, nhánh đối kháng PatchGAN đóng vai trò **điều chuẩn cấu trúc**, giúp `cGAN+L1 (256)` tiếp tục tối ưu ổn định tới **epoch 170**."*

---

## SLIDE 10: `Đánh giá định tính Pix2Pix trên NYU Test` *(30 giây)*

### 1. Trên màn chiếu
- Ảnh lưới 4 cảnh NYU Test (`#00015`, `#00188`, `#00554`, `#00972`) so sánh Ground Truth, `cGAN+L1 (256)`, `L1-only (256)`, `cGAN+L1 (512)` + 2 thẻ nhận xét bên phải.

### 2. Giải thích lý thuyết & Thuật ngữ
- **Nhòe biên (*Over-smoothing*):** Đặc trưng cố hữu của hồi quy pixel `L1-only` làm cạnh ghế, khung cửa hòa mờ vào tường.
- **Bảng màu `Inferno` đảo chuẩn hóa bách phân vị `2–98%`:** Sáng/vàng = gần, tối/tím = xa; cắt ngưỡng `2–98%` giúp 1% pixel nhiễu không làm bệt màu toàn ảnh.

### 3. Nên nói như thế nào?
> 👉 *Chỉ cột `L1-only` (thứ 4) vs `cGAN+L1 (256)` (thứ 3) ở 2 hàng dưới (`#00554`, `#00972`):*
> *"Kiểm chứng định tính trên 4 cảnh NYU Test: cột `L1-only` bị **nhòe biên (over-smoothing)** rõ rệt — lưng ghế và khung cửa hòa mờ vào nền; còn `cGAN+L1 (256)` giữ đường biên sắc nét, đạt `direct AbsRel` chỉ `0.10–0.15` ở các phòng tiêu chuẩn như `#00554` và `#00972`. Các ca lỗi chủ yếu nằm ở cửa sổ ngược sáng mạnh (`#00188`) do bão hòa trắng mất kết cấu."*

---

## SLIDE 11: `Cross-Domain Shift (NYU → KITTI) & KS-Test` *(Ảnh KITTI — 25 giây)*

### 1. Trên màn chiếu
- 2 cảnh KITTI (`375×1242`) gồm RGB, Sparse LiDAR GT và dự đoán `Pix2Pix 256 Sliding-Window` (`aligned AbsRel = 0.51` và `0.41`).

### 2. Giải thích lý thuyết & Thuật ngữ
- **Cửa sổ trượt ngang trộn mượt cosine (*Horizontal Sliding-Window Raised-Cosine Blending*):** Ảnh KITTI siêu rộng `3.31:1`; thay vì ép vuông làm bóp dẹt xe cộ gấp `3.3×`, em trượt ô vuông `375×375` dọc chiều ngang (chồng lấn `50%`) rồi nhân trọng số cosine mượt để loại bỏ cả méo hình lẫn vệt nối ghép.

### 3. Nên nói như thế nào?
> 👉 *Chỉ vùng bầu trời sáng màu vàng cam trên ảnh dự đoán bên phải:*
> *"Khi đưa Pix2Pix sang chạy **cross-domain trên KITTI**, em đã áp dụng kỹ thuật **cửa sổ trượt ngang trộn mượt cosine** để bảo toàn tỷ lệ siêu rộng `3.31:1`. Tuy không bị méo hình, nhìn vào ảnh dự đoán bên phải ta thấy rõ lỗi hệ thống: mô hình nhận nhầm toàn bộ vùng bầu trời sáng phía trên thành... trần nhà màu sáng ở rất gần, khiến $\delta_1$ sập từ `68.7%` xuống `35.2%`."*

---

## SLIDE 12: `Cross-Domain Shift (NYU → KITTI) & KS-Test` *(Biểu đồ KS-Test — 30 giây)*

### 1. Trên màn chiếu
- Biểu đồ phân phối 11 đặc trưng từ kiểm định **KS-test 2 mẫu** trên `200` ảnh NYU (xanh) vs `200` ảnh KITTI (cam) — tiêu đề trên hình: **`11/11 features drifted`**.

### 2. Giải thích lý thuyết & Thuật ngữ
- **Kiểm định Kolmogorov–Smirnov 2 mẫu (*Two-sample KS-test*):** Kiểm định thống kê phi tham số đo khoảng cách cực đại giữa 2 hàm phân phối tích lũy thực nghiệm; $p < 0.002$ trên cả `11/11` đặc trưng xác nhận dịch chuyển phân phối đầu vào cực mạnh (**Covariate Shift**, đặc biệt `aspect_ratio KS = 1.00`).
- **Prediction Collapse (hàng dưới cùng của biểu đồ):** `pred_depth_mean` của KITTI (màu cam) trùng khít vào dải `2.0–3.5 m` của NYU (trung bình `2.58 m`) thay vì vươn ra `15–80 m` — chứng minh định lượng giới hạn khóa miền của cGAN học từ đầu.

### 3. Nên nói như thế nào?
> 👉 *Chỉ dòng tiêu đề `11/11 features drifted` → chỉ 3 biểu đồ hàng dưới cùng (`pred_depth_mean`):*
> *"Để chứng minh định lượng nguyên nhân, em chạy **kiểm định thống kê KS-test 2 mẫu** trên `200` ảnh NYU và `200` ảnh KITTI: cả **`11/11` đặc trưng đều dịch chuyển mạnh ($p < 0.002$)** (**Covariate Shift**). Nhìn vào hàng biểu đồ cuối cùng, phân phối độ sâu dự đoán trên KITTI (màu cam) bị mắc kẹt hoàn toàn trong vùng `2–4 m` của phòng kín NYU thay vì vươn tới `80 m` — đây chính là lý do nhóm phải tiến tới các mô hình tạo sinh tiền huấn luyện."*

---

## SLIDE 13: `3. Thử nghiệm mô hình: DepthFM` *(35 giây)*

### 1. Trên màn chiếu
- Bảng 2 dòng (`NYU 654`: `0.0986 / 0.360 m / 90.14%`; `KITTI 652`: `0.1830 / 4.101 m / 69.81%`) + 2 gạch đầu dòng nhận xét.

### 2. Giải thích lý thuyết & Thuật ngữ
- **Flow Matching (`Gui et al., AAAI'25`):** Học trường vận tốc đi theo đường thẳng ODE từ ảnh sang latent độ sâu nên cần rất ít bước.
- **Nhận định về độ tụt KITTI (`90.14% → 69.81%`):** Trong nhà giảm `AbsRel` hơn `2×` so với Pix2Pix (`0.0986` vs `0.2120`), còn ngoài trời tụt về `~70%` — Quang sẽ khảo sát thêm số bước ODE và cách giữ nguyên tỷ lệ khung hình KITTI ở vòng Ablation.

### 3. Nên nói như thế nào?
> 👉 *Chỉ dòng NYU `90.14%` → dòng KITTI `69.81%`:*
> *"Giải pháp thứ 2 là **DepthFM (Flow Matching)** do bạn Quang thực hiện. Nhờ tri thức tiền huấn luyện và quỹ đạo thẳng ODE, trên `654` ảnh NYU trong nhà DepthFM đạt **`AbsRel = 0.0986`, `RMSE = 0.360 m` và `δ₁ = 90.14%`** — thấp hơn Pix2Pix hơn `2` lần về `AbsRel`. Tuy nhiên khi ra ngoài trời KITTI (`652` ảnh), kết quả giảm rõ rệt còn **`69.81%`** (vẫn cao hơn nhiều so với Pix2Pix), và nhóm sẽ tiếp tục khảo sát số bước ODE cùng cách xử lý tỷ lệ khung hình rộng ở vòng ablation tới."*

---

## SLIDE 14: `3. Thử nghiệm mô hình: Marigold` *(Ablation 1: Steps — 35 giây)*

### 1. Trên màn chiếu
- Giới thiệu `1. Ablation Study` trên `100` mẫu NYU, giữ cố định `ensemble = 1`, khảo sát `Steps = 1, 4, 10, 50`:
  - `AbsRel`: `0.3448 → 0.0777 → 0.0730 → 0.0715`
  - `RMSE`: `0.935 → 0.299 → 0.286 → 0.284`
  - `δ₁`: **`47.24% → 91.79% → 92.45% → 92.95%`**

### 2. Giải thích lý thuyết & Thuật ngữ
- **Tại sao `Steps = 1` sụp còn `47.24%`?** Marigold dùng bộ lập lịch khử nhiễu đa bước DDIM theo mục tiêu dự đoán nhiễu ($\epsilon$-prediction), không được chưng cất (*distilled*) cho suy luận 1 bước → chỉ 1 bước khử nhiễu sẽ để lại nhiễu hạt cực lớn.
- **Điểm bão hòa tại `Steps = 10`:** Từ `1 → 4` nhảy vọt `+44.5%` $\delta_1$; từ `4 → 10` tăng tiếp về `92.45%`; còn kéo dài gấp 5 lần lên `50` bước chỉ cải thiện thêm `0.50%` $\delta_1$ trong khi thời gian tăng gần `4×` (`2.14 s → 8.33 s`, xem Phụ lục A2).

### 3. Nên nói như thế nào?
> 👉 *Chỉ từ cột `Steps = 1` (`47.24%`) trượt sang `Steps = 10` (`92.45%`) và `Steps = 50` (`92.95%`):*
> *"Giải pháp thứ 3 là **Marigold (Multi-step Diffusion)** của bạn Mạnh. Trên tập `100` ảnh NYU ablation, đầu tiên nhóm giữ cố định `ensemble = 1` và thay đổi số bước khử nhiễu từ `1` đến `50`. Kết quả chứng minh rất rõ điểm yếu đã nêu ở Slide 3: tại **`Steps = 1`**, Marigold sụp đổ chỉ đạt **`47.24%`** $\delta_1$ (`AbsRel = 0.3448`). Tăng lên `4` bước phục hồi ngay về `91.79%`, đạt `92.45%` ở **`10` bước**, và gần như bão hòa khi kéo lên `50` bước (`92.95%`)."*

---

## SLIDE 15: `3. Thử nghiệm mô hình: Marigold` *(Ablation 2: Ensemble & Kết luận — 35 giây)*

### 1. Trên màn chiếu
- Bảng cố định `steps = 10`, thay đổi `Ens = 1 / 5 / 10`:
  - `AbsRel`: `0.0730 → 0.0699 → 0.0690`
  - `RMSE`: `0.286 → 0.274 → 0.272`
  - `δ₁`: `92.45% → 92.86% → 93.05%`
- 4 dòng Kết luận phía dưới (`steps=1` không phù hợp; bão hòa `10→50`; `s10_e5` vượt `s50_e1`; chọn `s10_e5`).

### 2. Giải thích lý thuyết & Thuật ngữ
- **Tại sao `s10_e5` (`AbsRel 0.0699, RMSE 0.274`) vượt `s50_e1` (`0.0715, 0.284`) dù cùng tổng `50` lượt gọi U-Net (`10×5 = 50×1`)?**
  - Khi chạy `50` bước trên **1 mẫu nhiễu khởi tạo duy nhất**, sai số ngẫu nhiên từ hạt giống ban đầu vẫn tồn tại; còn khi chạy `5` mẫu độc lập (`10` bước mỗi mẫu) rồi lấy trung bình/trung vị căn chỉnh (*test-time ensembling*), phương sai ngẫu nhiên triệt tiêu mạnh → chính xác hơn hẳn!
- **Chi phí thực tế (Phụ lục A2):** `s10_e5` mất `12.56 s/ảnh` trên T4, còn `s10_e10` mất tới `23.27 s/ảnh` nhưng chỉ tăng `+0.19%` $\delta_1$ → chọn **`s10_e5`** làm điểm dừng cân bằng để benchmark full test.

### 3. Nên nói như thế nào?
> 👉 *Chỉ bảng `Ens = 1 → 5 → 10` → nhấn mạnh ý `s10_e5` vượt `s50_e1`:*
> *"Tiếp theo, giữ cố định `steps = 10` và tăng kích thước ensemble từ `1` lên `5` và `10`: `AbsRel` tiếp tục giảm đều từ `0.0730` xuống `0.0699` và `0.0690`. Một phát hiện rất thú vị là **`s10_e5` vượt hẳn `s50_e1`** (`AbsRel 0.0699` vs `0.0715`) dù tổng số lượt chạy mạng như nhau (`50` lượt) — chứng tỏ tổng hợp nhiều mẫu nhiễu khởi tạo giúp triệt tiêu nhiễu ngẫu nhiên hiệu quả hơn kéo dài số bước đơn lẻ. Do đó nhóm chốt **`s10_e5`** làm cấu hình tiêu chuẩn khi ưu tiên độ chính xác."*

---

## SLIDE 16: `3. Thử nghiệm mô hình: Lotus (1-step) & Depth Anything V2` *(45 giây)*

### 1. Trên màn chiếu
- Bảng 3 mô hình (`Depth-Anything-V2-Base`, `Lotus-G`, `Lotus-D`) trên `654` NYU & `652` KITTI kèm cột `Độ tụt δ₁`.
- 2 dòng nhận xét phân tích `Lotus-G` vs `Lotus-D`.

### 2. Giải thích lý thuyết & Thuật ngữ
- **Đối chứng `Lotus-G` (tạo sinh, `disparity`) vs `Lotus-D` (hồi quy, `depth`):**
  - `Lotus-G` đạt `AbsRel` KITTI **`0.0851`** — bám sát tuyệt đối baseline `DA-V2` (`0.0847`), nhưng vì xuất `disparity` ($1/d$) nên nhiễu vùng xa `40–80 m` bị nhân $d^2$ kéo `RMSE` lên `4.006 m`.
  - **`Lotus-D`** hồi quy trực tiếp trên `depth` không nhiễu nên **vô địch toàn bảng về `RMSE`** (`0.271 m` NYU; **`3.075 m`** KITTI — thấp hơn cả `DA-V2` **`14.7%`**) và tụt $\delta_1$ ít nhất (**`−2.01%`**).
- **Kinh nghiệm Q&A đắt giá:** Khi Hương phát hiện và sửa đúng không gian căn chỉnh của `DA-V2` từ `depth` về `disparity`, kết quả KITTI nhảy vọt từ `45.5%` lên **`93.46%`** — minh chứng sống cho Slide 5 về tầm quan trọng của `output_space`.

### 3. Nên nói như thế nào?
> 👉 *Chỉ bảng 3 dòng → nhấn vào `RMSE 0.271 m / 3.075 m` và `−2.01%` của `Lotus-D`:*
> *"Giải pháp thứ 4 là **Lotus (1-step Diffusion)** cùng baseline **Depth Anything V2** do bạn Hương thực hiện trên đủ `654` NYU và `652` KITTI. Chỉ trong **1 bước duy nhất**, cặp `Lotus-G/D` đạt $\delta_1$ xấp xỉ **`95%`** trên NYU và **`92.2–92.8%`** trên KITTI — trái ngược hoàn toàn với mức sụp `47.24%` của Marigold ở 1 bước.*
>
> *Đối chứng 2 biến thể cho thấy: **`Lotus-G`** đạt `AbsRel` KITTI `0.0851` gần như ngang bằng baseline `DA-V2` (`0.0847`), nhưng không gian `disparity` ($1/\hat{z}$) khuếch đại nhiễu vùng xa làm tăng `RMSE` lên `4.006 m`; trong khi **`Lotus-D`** vô địch toàn bảng về `RMSE` (`0.271 m` NYU và **`3.075 m`** KITTI — thấp hơn `DA-V2` `14.7%`) và bền chuyển miền nhất (**`−2.01%`**)."*

---

## SLIDE 17: `4. Bảng tổng hợp` *(45 giây)*

### 1. Trên màn chiếu
- Bảng tổng hợp đủ **6 mô hình** đã chốt chuẩn trên `654` ảnh NYU & `652` ảnh KITTI Eigen Test:
  1. `Depth-Anything-V2-Base`: NYU `0.0576 / 0.286 m / 95.89%` | KITTI `0.0847 / 3.605 m / 93.46%` | `−2.43%`
  2. `Lotus-G`: NYU `0.0641 / 0.311 m / 94.99%` | KITTI `0.0851 / 4.006 m / 92.24%` | `−2.75%`
  3. `Lotus-D`: NYU `0.0654 / 0.271 m / 94.82%` | KITTI `0.0933 / 3.075 m / 92.81%` | `−2.01%`
  4. `Marigold s10_e5`: NYU `0.0696 / 0.283 m / 93.96%` | KITTI **`0.1136 / 3.673 m / 87.14%`** | **`−6.82%`**
  5. `DepthFM`: NYU `0.0986 / 0.360 m / 90.14%` | KITTI `0.1830 / 4.101 m / 69.81%` | `−20.33%`
  6. `Pix2Pix 256 (cGAN+L1)`: NYU `0.2120 / 0.660 m / 68.72%` | KITTI `0.4418 / 9.144 m / 35.18%` | `−33.54%`

### 2. Giải thích lý thuyết & Thuật ngữ (lưu ý học thuật khi phản biện)
- **Thứ hạng phân tầng rõ ràng:** `DA-V2-Base` $\gtrsim$ `Lotus-G/D` $>$ `Marigold (s10_e5)` $>$ `DepthFM` $\gg$ `Pix2Pix`.
- **Cảnh báo học thuật về `Aligned Evaluation`:** Toàn bộ bảng trên là kết quả sau căn chỉnh `Scale/Shift` (dùng ground-truth ước lượng $s, t$), nên đo **độ chính xác cấu trúc độ sâu tương đối**, không đồng nghĩa với độ sâu mét tuyệt đối nguyên bản (chỉ Pix2Pix học trực tiếp `metric_depth`).
- **Phần FPS & Peak VRAM:** Tạm chưa gộp vào bảng do các thành viên chạy trên các GPU khác nhau; giai đoạn cuối sẽ đo chuẩn hóa trên cùng 1 GPU để vẽ biểu đồ Pareto.

### 3. Nên nói như thế nào?
> 👉 *Quét từ trên xuống dưới bảng tổng hợp:*
> *"Tổng hợp toàn bộ 6 mô hình đã hoàn thành trên cùng chuẩn **`654` ảnh NYU** và **`652` ảnh KITTI**: thứ hạng phân tầng rất rõ rệt — dẫn đầu là Baseline **`Depth-Anything-V2-Base`**, bám sát nhất là cặp 1-step Diffusion **`Lotus-G` và `Lotus-D`** (vượt Pix2Pix từ `3.3×` đến `5.2×` về `AbsRel`, riêng `Lotus-D` vô địch `RMSE` và tụt $\delta_1$ ít nhất `−2.01%`), tiếp theo là **`Marigold s10_e5`** (`93.96%` NYU và `87.14%` KITTI, tụt `−6.82%`), **`DepthFM`** và cuối cùng là **`Pix2Pix`** học từ đầu. Lưu ý đây là kết quả *Aligned Evaluation* đo chất lượng cấu trúc tương đối sau Scale/Shift; giai đoạn tới nhóm sẽ chuẩn hóa đo FPS và Peak VRAM trên cùng 1 GPU để chốt biểu đồ Pareto."*

---

## SLIDE 18: `5. Phân công công việc` *(30 giây)*

### 1. Trên màn chiếu
- Bảng 3 cột (`Thành viên` | `Mô hình phụ trách` | `Nhiệm vụ`) phân rõ trách nhiệm của Đức, Hương, Quang, Mạnh.

### 2. Nên nói như thế nào?
> 👉 *Chỉ lần lượt 4 thành viên:*
> *"Về phân công công việc chi tiết: mỗi thành viên phụ trách trọn vẹn 1 hướng mô hình đi kèm một đầu việc chung. **Em (Đức — `20250792E`)** phụ trách **Pix2Pix**, pipeline dữ liệu, `evaluate.py` và Demo 3D; **bạn Hương (`20251084E`)** phụ trách **Lotus-G/D**, **DA-V2**, báo cáo phân tích và slide cuối kỳ; **bạn Quang (`20250756E`)** phụ trách **DepthFM**, chủ trì đo chuẩn hóa FPS/VRAM cùng 1 GPU và viết `visualize.py`; **bạn Mạnh (`20225361`)** phụ trách **Marigold**, ảnh tự chụp `real_photos/` và vẽ biểu đồ Pareto."*

---

## SLIDE 19: `6. Tài liệu tham khảo` *(5 giây — lướt nhanh)*

### 1. Nên nói như thế nào?
> *"Đây là danh mục 5 bài báo mô hình nhóm trực tiếp triển khai cùng 5 bài báo nền tảng về bộ dữ liệu và chuẩn đánh giá."*

---

## SLIDE 20: `THANK YOU !` *(10 giây)*

### 1. Nên nói như thế nào?
> *"Trên đây là toàn bộ báo cáo tiến độ của Nhóm 2. Nhóm em rất mong nhận được góp ý và sẵn sàng trả lời câu hỏi của Thầy/Cô và các bạn. Em xin cảm ơn!"*

---

## PHỤ LỤC Q&A (BACKUP SLIDES — CHỈ BẤM MỞ KHI GIẢNG VIÊN HỎI SÂU)

### SLIDE 21 (`Phụ lục A1`): BẢNG ĐỦ 5 CHỈ SỐ ($\delta_1, \delta_2, \delta_3$) & THỐNG KÊ `2,101` ẢNH
- **Khi nào mở:** Khi giảng viên hỏi *"Chỉ số `δ₂, δ₃` của các mô hình đâu?"*, *"Tập `ablation_100` có đại diện cho `654` test không?"*, hoặc *"Cho xem phân vị `p95` và độ lệch chuẩn của NYU & KITTI?"*.
- **Cách trả lời nhanh:** *"Dạ bảng trên có đủ `δ₁, δ₂, δ₃` của cả 6 mô hình trên chuẩn `654` NYU và `652` KITTI (gồm Marigold `87.14% / 97.48% / 99.15%`); bảng dưới là thống kê thực đo `2,101` ảnh — riêng tập `nyu_ablation_100` có mean `2.695 m` so với `2.740 m` của toàn bộ `654` test (độ lệch `< 1.6%`), đảm bảo tính đại diện cao."*

### SLIDE 22 (`Phụ lục A2`): BẢNG ĐẦY ĐỦ 6 CẤU HÌNH ABLATION MARIGOLD KÈM LATENCY (TESLA T4)
- **Khi nào mở:** Khi giảng viên hỏi *"Thời gian suy luận cụ thể của từng cấu hình Marigold (`s1_e1 → s10_e10`) mất bao lâu?"*.
- **Cách trả lời nhanh:** *"Dạ trên Tesla T4, `s1_e1` mất `0.76 s` nhưng sụp chất lượng (`47.24%`), `s10_e1` mất `2.14 s` (`92.45%`), `s50_e1` mất `8.33 s` (`92.95%`), `s10_e5` mất `12.56 s` (`92.86%`), còn `s10_e10` mất tới `23.27 s/ảnh` (chậm gấp `10.9×` so với `s10_e1`) nhưng chỉ nhích thêm `+0.60%` $\delta_1$."*
