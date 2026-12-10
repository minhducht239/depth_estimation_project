# KỊCH BẢN THUYẾT TRÌNH KÈM GIẢI THÍCH LÝ THUYẾT CHI TIẾT (19 SLIDES)

**Đề tài:** Ước lượng ảnh độ sâu từ ảnh màu RGB bằng mô hình tạo sinh — **Nhóm 2 (HUST)**
**Khớp 100% với:** [Bao_cao_Tien_do_Nhom_2_HUST.pptx](Bao_cao_Tien_do_Nhom_2_HUST.pptx) *(17 slides chính ~10 phút gồm Tài liệu tham khảo + 2 Phụ lục Q&A `A1`–`A2`; thuần bài toán & thực nghiệm mô hình, không có MLOps).*

**Cấu trúc mỗi slide trong tài liệu này:**
1. **Trên màn chiếu:** Những điểm chính đang hiển thị.
2. **Giải thích lý thuyết & Thuật ngữ (để hiểu sâu):** Giải nghĩa cặn kẽ từng khái niệm, công thức, cơ chế và cơ sở bài báo — giúp bạn làm chủ hoàn toàn bài nói khi bị giảng viên hỏi ngang.
3. **Cách nói thực tế (Speaker Script):** Lời thuyết trình tự nhiên, có nhịp chỉ tay `👉` khớp đúng từng con số đang chiếu.

---

## PHÂN BỔ THỜI LƯỢNG TỔNG QUAN (16 SLIDES CHÍNH ≈ 10 PHÚT)

| Phần | Slides | Thời lượng | Trọng tâm |
| :--- | :---: | :---: | :--- |
| **Mở đầu, Tóm tắt buổi 1 & 6 góp ý** | Slide 1 – 7 | ~4 phút 05 giây | Đặt vấn đề, 4 giải pháp, 2 Diffusion, Mạnh/yếu có citation, 3 bộ data, Công cụ & Chỉ số |
| **Phân công, Tiền xử lý & Pix2Pix** | Slide 8 – 13 | ~3 phút 40 giây | Phân công 4 thành viên, Tiền xử lý NYU/KITTI, Pix2Pix (bảng / curves / định tính / KITTI KS-test) |
| **DepthFM, Bảng tổng hợp, TLTK & Kết thúc** | Slide 14 – 17 | ~1 phút 55 giây | DepthFM (Quang), Bảng tổng hợp 6 mô hình, Tài liệu tham khảo & Q&A *(+ Phụ lục A1–A2)* |

---

## SLIDE 1: TRANG BÌA *(20 giây)*

### 1. Trên màn chiếu
- Tên đề tài, danh sách 4 thành viên Nhóm 2 (`Đức 20250792E`, `Hương 20251084E`, `Quang 20250756E`, `Mạnh 20225361`), link GitHub Repo.

### 2. Mục tiêu mở bài
- Dẫn dắt ngay 3 trụ cột mà giảng viên yêu cầu cho buổi báo cáo tiến độ: **(1)** nhắc lại đề tài & trả lời 6 góp ý buổi đầu, **(2)** phân công chi tiết từng thành viên, **(3)** kết quả thực nghiệm đã hoàn thành.

### 3. Nên nói như thế nào?
> *"Em xin kính chào Thầy/Cô và các bạn. Hôm nay Nhóm 2 xin trình bày báo cáo tiến độ đề tài **Ước lượng ảnh độ sâu từ ảnh màu RGB bằng mô hình tạo sinh**. Trong khoảng 10 phút tới, nhóm tập trung vào 3 nội dung: đầu tiên là tóm tắt lại đề tài và giải đáp đầy đủ 6 góp ý của Thầy/Cô từ buổi đầu; thứ hai là bảng phân công chi tiết công việc từng thành viên; và trọng tâm là các kết quả thực nghiệm nhóm đã hoàn thành tính đến hiện tại."*

---

## SLIDE 2: ĐẶT VẤN ĐỀ & MỤC TIÊU ĐỀ TÀI *(35 giây)*

### 1. Trên màn chiếu
- **Trái:** Bài toán RGB 2D → Depth 3D (*ill-posed*, mất $Z$, *scale ambiguity*), gợi ý đơn mắt, hướng tiếp cận sinh ảnh có điều kiện.
- **Phải:** 4 mục tiêu cốt lõi của Nhóm 2.

### 2. Giải thích lý thuyết & Thuật ngữ
- **Bản đồ độ sâu dày đặc (*Dense Depth Map*):** Ma trận kích thước $H \times W$ cùng cỡ ảnh RGB, mỗi pixel $(u, v)$ mang một giá trị thực $d(u, v) > 0$ là khoảng cách (tính bằng mét) từ tâm quang học camera tới điểm bề mặt cảnh tương ứng.
- **Bài toán ngược đặt không chuẩn (*Ill-posed Inverse Problem*):** Theo định nghĩa Hadamard, một bài toán là *ill-posed* khi nghiệm không duy nhất. Phép chiếu phối cảnh (pinhole camera) biến điểm 3D $(X, Y, Z)$ thành điểm 2D $(u, v) = (f_x X/Z + c_x, \, f_y Y/Z + c_y)$ — mọi điểm nằm trên cùng một tia sáng đi qua tâm camera đều chiếu vào **cùng một pixel**, tức thông tin chiều sâu $Z$ bị mất hoàn toàn.
- **Bất định thang đo (*Scale Ambiguity*):** Một vật nhỏ đặt gần (ví dụ mô hình ô tô dài `20 cm` cách `1 m`) tạo ra hình chiếu giống hệt vật lớn đặt xa (ô tô thật dài `4 m` cách `20 m`). Nếu không biết tiêu cự camera hoặc kích thước thật, mạng chỉ nhìn 1 ảnh rất khó chắc chắn mét tuyệt đối.
- **Gợi ý đơn mắt (*Monocular Cues*):** Các dấu hiệu thị giác trong 1 ảnh giúp não người và mạng nơ-ron suy luận chiều sâu: kích thước quen thuộc của vật thể, đường phối cảnh hội tụ, độ dốc kết cấu (*texture gradient*), bóng đổ và quan hệ che khuất (*occlusion*).
- **Sinh ảnh có điều kiện (*Conditional Generation*):** Thay vì hồi quy từng pixel độc lập bằng $L_1/L_2$ (dễ mờ biên), mô hình học phân phối có điều kiện $p(\text{depth} \mid \text{RGB})$, cho phép tận dụng tri thức thị giác 3D khổng lồ đã học sẵn trong các mô hình tạo sinh lớn (như Stable Diffusion).

### 3. Nên nói như thế nào?
> 👉 *Chỉ khối trái → khối phải:*
> *"Tóm tắt nhanh bài toán đã trình bày buổi đầu: đầu vào là **1 ảnh màu RGB 2D**, đầu ra là **bản đồ độ sâu dày đặc** — tức khoảng cách từ camera tới từng điểm bề mặt. Về hình học, khi chiếu cảnh 3D xuống ảnh 2D thì chiều sâu $Z$ bị mất hoàn toàn nên đây là bài toán ngược **đặt không chuẩn (ill-posed)** và tồn tại **bất định thang đo (scale ambiguity)** — ví dụ một vật nhỏ ở gần có thể trông giống hệt vật lớn ở xa. Do đó mô hình phải học các gợi ý đơn mắt như phối cảnh, kích thước vật thể, bóng đổ và che khuất.*
>
> *Thay vì chỉ hồi quy từng pixel, nhóm tiếp cận theo hướng **sinh ảnh có điều kiện** để tận dụng tri thức thị giác từ các mô hình tạo sinh lớn như Stable Diffusion, với 4 mục tiêu ở cột phải: triển khai 4 giải pháp tạo sinh cùng baseline Depth Anything V2, so sánh công bằng trên cùng dữ liệu và phép căn chỉnh Scale/Shift, phân tích đánh đổi chất lượng – biên – tốc độ, và dựng Demo 3D từ ảnh thực tế."*

---

## SLIDE 3: TÓM TẮT 4 GIẢI PHÁP & LÝ DO CHỌN 2 MÔ HÌNH DIFFUSION *(50 giây)*

### 1. Trên màn chiếu
- 4 thẻ cơ chế: `Pix2Pix (cGAN)`, `Marigold (Multi-step)`, `DepthFM (ODE)`, `Lotus (1-step)` + Baseline `DA-V2`.
- Khung đỏ dưới: Trả lời góp ý *Tại sao chọn cả 2 mô hình Diffusion?* kèm hộp KPI **`47.2% Marigold (1 bước)` vs `95.0% Lotus (1 bước)`**.

### 2. Giải thích lý thuyết & Thuật ngữ
- **Pix2Pix — Conditional GAN (cGAN):**
  - **Generator (U-Net):** Kiến trúc Encoder–Decoder có **kết nối tắt (*skip connections*)** nối thẳng feature map ở encoder sang decoder cùng độ phân giải để giữ chi tiết biên sắc nét thay vì bị mất qua nút cổ chai (*bottleneck*).
  - **Discriminator (PatchGAN `70×70`):** Không phán xét cả bức ảnh là thật/giả bằng 1 con số duy nhất, mà trượt đánh giá từng vùng cục bộ kích thước `70×70` pixel trên cặp ghép 4 kênh `(RGB, Depth)`.
  - **Hàm mất mát $\mathcal{L}_{\text{cGAN}} + \lambda L_1$ ($\lambda = 100$):** Thành phần $L_1$ giữ độ sâu tổng thể đúng khoảng cách mét, còn $\mathcal{L}_{\text{cGAN}}$ phạt vùng mờ để ép đường biên sắc nét.
- **Marigold — Multi-step Latent Diffusion (LDM):**
  - **Latent Diffusion Model (LDM):** Thay vì khuếch tán trên ảnh pixel lớn, ảnh RGB $x$ và depth $d$ được nén qua bộ mã hóa **VAE** sang không gian ẩn (*latent*) nhỏ hơn `8×` ($z^{(x)}, z^{(d)}$) để tiết kiệm bộ nhớ.
  - **Dự đoán nhiễu ($\epsilon$-prediction):** Ở mỗi bước $t$, U-Net nhận $(z^{(x)}, z_t^{(d)}, t)$ và dự đoán thành phần nhiễu $\hat{\epsilon}$ cần trừ đi, lặp `10–50` bước mới ra bản đồ độ sâu sạch.
  - **Test-time Ensemble:** Chạy nhiều lần từ các nhiễu khởi tạo khác nhau rồi lấy trung vị/trung bình căn chỉnh để giảm phương sai ngẫu nhiên.
- **DepthFM — Flow Matching:**
  - Thay vì đi theo đường khuếch tán cong ngẫu nhiên (SDE) từ nhiễu sang ảnh, **Flow Matching** học một **trường vận tốc (*velocity field*)** $v_\theta(x, t)$ đẩy trực tiếp phân phối ảnh sang phân phối độ sâu theo **quỹ đạo thẳng của phương trình vi phân thường (ODE)**: $\frac{dx}{dt} = v_\theta(x, t)$. Đường đi thẳng nên chỉ cần `2–4` bước giải ODE thay vì `50` bước.
- **Lotus — 1-step Latent Diffusion:**
  - **Dự đoán trực tiếp đích sạch ($x_0$-prediction):** Nghiên cứu của *He et al. (ICLR 2025)* chỉ ra rằng $\epsilon$-prediction tích lũy phương sai rất lớn ở bài toán dự đoán dày đặc. Lotus đổi mục tiêu cho U-Net dự đoán thẳng latent độ sâu sạch $x_0$ chỉ trong **1 bước duy nhất ($T = 1$)** kết hợp **Detail Preserver** (công tắc nhiệm vụ giữ nguyên năng lực tái tạo chi tiết của Stable Diffusion).
  - **Lotus-G vs Lotus-D:** `Lotus-G` giữ nhiễu Gaussian đầu vào (có tính ngẫu nhiên — tạo sinh), còn `Lotus-D` bỏ hẳn nhiễu đầu vào (xác định — hồi quy trực tiếp trên cùng trọng số kiến trúc).
- **Lý do chọn CẢ 2 mô hình Diffusion (`Marigold` & `Lotus`):**
  1. Đại diện cho **2 thế hệ khác hẳn nhau về bản chất tối ưu** (`Multi-step ε-prediction` vs `1-step x₀-prediction`), được kiểm chứng ngay bằng chênh lệch `47.2%` vs `95.0%` tại $T = 1$.
  2. Cặp `Lotus-G / Lotus-D` cho phép làm **thí nghiệm đối chứng khoa học** xem tính tạo sinh có thực sự giúp ích hơn hồi quy trên cùng 1 kiến trúc hay không.

### 3. Nên nói như thế nào?
> 👉 *Chỉ lần lượt 4 thẻ trên → nhấn mạnh khung đỏ & hộp số ở góc phải dưới:*
> *"Tóm tắt cơ chế 4 giải pháp đã nêu buổi đầu — nhóm đã chuẩn hóa tách rõ thành 4 cơ chế và sửa lỗi chính tả `depth map`: **Pix2Pix (cGAN)** dùng U-Net kết nối tắt và PatchGAN `70×70` học có giám sát cặp `(RGB, depth map)` theo hàm $\mathcal{L}_{\text{cGAN}} + \lambda L_1$; **Marigold** kế thừa Latent Diffusion của Stable Diffusion, khử nhiễu lặp `10–50` bước theo mục tiêu dự đoán nhiễu $\epsilon$ kết hợp ensemble; **DepthFM** dùng Flow Matching học trường vận tốc đi theo quỹ đạo thẳng ODE chỉ trong `2–4` bước; còn **Lotus** đột phá bằng cách đổi sang dự đoán trực tiếp đích sạch $x_0$ trong **1 bước duy nhất** kèm bộ giữ chi tiết (*detail preserver*), đi cùng baseline **Depth Anything V2**.*
>
> *Đây cũng là câu trả lời trực tiếp cho góp ý **tại sao chọn cả 2 mô hình Diffusion**: như hộp số ở góc phải dưới, khi ép xuống 1 bước thì **Marigold bị sụp chỉ còn `47.2%`** trong khi **Lotus đạt ngay `95.0%`** (bảng ablation chi tiết nằm ở Phụ lục A2); đồng thời Lotus cung cấp song song bản `Lotus-G` tạo sinh và `Lotus-D` hồi quy để nhóm đối chứng trực tiếp đóng góp của tính tạo sinh."*

---

## SLIDE 4: ĐIỂM MẠNH / YẾU ĐIỀU CHỈNH SÁT BÀI TOÁN RGB → DEPTH *(45 giây)*

### 1. Trên màn chiếu
- Bảng 3 cột (`Mô hình & Nguồn gốc` | `Điểm mạnh đối với bài toán độ sâu` | `Điểm yếu đối với bài toán độ sâu`) gắn trích dẫn 4 bài báo gốc (`Isola et al., CVPR'17`, `Gui et al., AAAI'25`, `He et al., ICLR'25`, `Ke et al., CVPR'24`).
- Thanh dẫn xanh: *Cơ sở từ 4 bài báo gốc & kiểm chứng thực nghiệm tại Slides 10–15.*

### 2. Giải thích lý thuyết & Thuật ngữ (và ranh giới Paper gốc vs Thực nghiệm nhóm)
- **Độ sâu mét (*Metric Depth*) vs Độ sâu tương đối (*Affine-Invariant Depth*):**
  - `Metric depth` (như Pix2Pix học trực tiếp trên NYU): đầu ra mang sẵn đơn vị mét thật (`0–10 m`), dùng thẳng cho robot/đo đạc được nhưng dễ chết khi đổi camera hoặc đổi sang ngoài trời.
  - `Affine-invariant depth` (như Marigold, DepthFM, Lotus, DA-V2): đầu ra chỉ đúng thứ tự và cấu trúc hình học tương đối sai khác một phép biến đổi tuyến tính $d \approx s \cdot \hat{y} + t$ (chưa biết tỷ lệ $s$ và độ dịch $t$), nhờ vậy tổng quát *zero-shot* cực mạnh trên mọi camera và mọi không gian.
- **Tại sao `disparity` ($1/d$) dễ khuếch đại nhiễu vùng xa lên `RMSE`?**
  - Xét sai số nhỏ $\Delta z$ trên thị sai $z = 1/d$. Theo vi phân: $|\Delta d| \approx d^2 \cdot |\Delta z|$.
  - Ở vật gần $d = 2\text{ m}$, sai số chỉ nhân $2^2 = 4$; nhưng ở vật xa trên KITTI $d = 60\text{ m}$, sai số bị nhân tới **$60^2 = 3600$ lần** — tạo ra ngoại lai rất lớn kéo vọt `RMSE` lên cao!
- **Lưu ý phản biện cực quan trọng về nguồn trích dẫn:**
  - Nếu giảng viên hỏi *"Nhận định mạnh/yếu này lấy từ đâu?"*: Trả lời rõ ràng — **cơ chế lý thuyết lấy từ 4 bài báo gốc đã trích dẫn ở Cột 1**, còn **hiệu quả thực tế trên NYU/KITTI được nhóm tự kiểm chứng lại qua thực nghiệm ở Slides 10–15** *(đặc biệt với DepthFM, paper gốc `AAAI'25` đạt tốt trên KITTI nên kết quả KITTI hiện tại của nhóm chỉ là điểm cần tiếp tục tối ưu ở vòng ablation, không quy kết thành nhược điểm cố hữu của paper)*.

### 3. Nên nói như thế nào?
> 👉 *Quét nhanh cột nguồn trích dẫn → các ý chính → thanh dẫn xanh bên dưới:*
> *"Tiếp thu góp ý của Thầy/Cô, nhóm đã viết lại bảng ưu–nhược bám sát bài toán ước lượng độ sâu, dựa trên cơ chế của 4 bài báo gốc đã trích dẫn ngay cột 1 và tự kiểm chứng lại ở phần sau:*
> - ***Pix2Pix** (Isola et al., CVPR'17) mạnh học trực tiếp độ sâu mét thật và giữ biên sắc hơn $L_1$, nhưng vì học có giám sát theo cặp nên phụ thuộc mạnh vào cỡ tập nhãn và khó tổng quát ngoài miền train.*
> - ***DepthFM** (Gui et al., AAAI'25) kế thừa Stable Diffusion v2.1 và dùng quỹ đạo thẳng ODE rút gọn còn 1–4 bước, nhưng xuất độ sâu tương đối (*affine-invariant*) và nhạy với cấu hình bước ODE cũng như tỷ lệ ảnh.*
> - ***Lotus** (He et al., ICLR'25) đột phá 1 bước $x_0$-prediction với `Lotus-D` xác định ổn định hơn `Lotus-G`, nhưng bản dùng thị sai nghịch đảo *disparity* ($1/d$) dễ khuếch đại nhiễu ở vùng xa khi quy đổi sang mét.*
> - ***Marigold** (Ke et al., CVPR'24) tái tạo biên mảnh sắc nét nhờ lặp nhiều bước và ensemble, nhưng đổi lại độ trễ rất lớn và sụp nếu ép về 1 bước.*
> *Toàn bộ các điểm này sẽ được chứng minh trực tiếp bằng số liệu tại Slides 10–15."*

---

## SLIDE 5: LÝ DO CHỌN 3 BỘ DỮ LIỆU — KHÁC BIỆT CỐT LÕI *(40 giây)*

### 1. Trên màn chiếu
- Bảng 5 tiêu chí so sánh `NYU Depth v2` vs `KITTI Eigen Test` vs `real_photos/`, tô nổi 2 dòng **Mật độ nhãn (`100%` vs `15.3%`)** và **Dải khoảng cách (`2.74 m` vs `15.67 m`, `5.7×`)**.

### 2. Giải thích lý thuyết & Thuật ngữ
- **Ánh sáng cấu trúc hồng ngoại (*Structured Light* — Kinect v1):** Chiếu lưới chấm hồng ngoại lên vật thể rồi tính độ lệch để ra độ sâu dày đặc nhưng chỉ hoạt động được trong nhà (`< 10 m`), ra nắng bị nhiễu hồng ngoại mặt trời. Bộ NYU chính thức (`1,449` ảnh) đã được tác giả nội suy lấp kín lỗ (*inpainted*) nên mật độ nhãn đạt `100%`.
- **Velodyne HDL-64E LiDAR (KITTI):** Quét 64 tia laser xoay 360° đặt trên nóc ô tô. Do chỉ có 64 đường quét rời rạc và không có vật phản xạ trên bầu trời, bản đồ độ sâu chiếu lên ảnh chỉ phủ được **`15.3%`** pixel (`84.7%` pixel bằng `0` không có nhãn), nhưng tầm đo rất xa (`2–80 m`).
- **Eigen Split (`795 / 654` NYU và `652` KITTI):** Bộ chia chuẩn học thuật kinh điển từ bài báo *Eigen et al. (NeurIPS 2014)*, giúp kết quả của nhóm so sánh trực tiếp được với hàng trăm bài báo quốc tế.
- **In-domain vs Zero-shot Cross-domain vs In-the-wild:**
  - *In-domain:* Đánh giá trên cùng phân bố cảnh đã học (trong nhà NYU).
  - *Zero-shot Cross-domain:* Không train lại, đem thẳng mô hình sang miền hoàn toàn khác (ngoài trời KITTI — tầm xa gấp `5.7×`, tỷ lệ siêu rộng `3.31:1`).
  - *In-the-wild:* Ảnh thực tế do chính nhóm chụp bằng điện thoại với các ca bẫy thị giác khó (gương, kính trong suốt, thiếu sáng).

### 3. Nên nói như thế nào?
> 👉 *Chỉ 2 dòng tô hồng (Mật độ nhãn & Dải khoảng cách) giữa cột NYU và KITTI:*
> *"Về góp ý **tại sao chọn 3 bộ dữ liệu và chúng khác gì nhau**: 3 tập đại diện cho 3 vai trò hoàn toàn không trùng lặp. **NYU Depth v2** đo bằng cảm biến Kinect trong nhà có nhãn dày đặc **`100%`**, tầm gần `0.7–10 m` (trung bình **`2.74 m`**), khung hình `4:3`, dùng để huấn luyện Pix2Pix và đánh giá **in-domain**.*
>
> *Trái ngược hoàn toàn, **KITTI Eigen Test (`652` ảnh)** đo bằng LiDAR 64 tia ngoài trời có tầm xa gấp **`5.7×`** (`2–80 m`, trung bình **`15.67 m`**), khung hình siêu rộng **`3.31:1`** và rất thưa với **`84.7%`** pixel bằng `0` do không có tia bắn lên trời — đây là bài kiểm tra cực khắt khe cho năng lực **zero-shot cross-domain**. Cuối cùng **`real_photos/`** kiểm chứng **in-the-wild** các ca khó như gương, kính, thiếu sáng và dựng Demo 3D."*

---

## SLIDE 6: CÔNG CỤ TRIỂN KHAI & CHUẨN ĐÁNH GIÁ CÔNG BẰNG *(45 giây)*

### 1. Trên màn chiếu
- **Trái:** 4 nhóm công cụ (`PyTorch + AMP FP16`, `HF diffusers/transformers & CompVis/depth-fm`, `h5py/OpenCV/NumPy/SciPy`, `Google Colab Pro L4 / Kaggle & Gradio + Plotly`).
- **Phải:** 3 thẻ chuẩn đánh giá (`Eigen Crop`, `Garg Crop`, `Scale/Shift s > 0`).

### 2. Giải thích lý thuyết & Thuật ngữ
- **AMP FP16 (*Automatic Mixed Precision*):** Kỹ thuật tính toán hỗn hợp của PyTorch — tự động chạy các phép nhân ma trận/tích chập nặng ở 16-bit (`float16`) để giảm ~40–50% VRAM và tăng tốc ~2× nhờ Tensor Cores, nhưng vẫn giữ trọng số gốc và phép cộng loss ở 32-bit (`float32`) để tránh tràn số.
- **Tại sao dùng `h5py` & OpenCV đọc `uint16` thay vì `PIL` thường?** Ảnh depth KITTI lưu ở PNG 16-bit (`uint16`, độ chính xác `1/256 m ≈ 3.9 mm`). Nếu mở nhầm sang ảnh 8-bit (`0–255`) hoặc JPEG nén mất dữ liệu thì độ sâu sẽ bị lượng tử hóa sai nát hoàn toàn.
- **Eigen Crop (NYU `[45:471, 41:601]`):** Do ống kính màu RGB và cảm biến hồng ngoại trên Kinect đặt lệch nhau vài cm, 4 mép ngoài của ảnh bị vùng khuyết nội suy giả — phải cắt bỏ theo chuẩn Eigen để không chấm oan.
- **Garg Crop (KITTI `[0.4081H:0.9919H, 0.0359W:0.9641W]`):** Cắt bỏ ~40% phần trên của ảnh (vùng bầu trời không có tia LiDAR), chỉ chấm vùng mặt đường & xe cộ, nâng mật độ điểm hợp lệ từ `15.3%` lên `26.8%`.
- **Căn chỉnh tuyến tính `Scale/Shift` ($s \cdot \hat{y} + t$ với $s > 0$):** Giải bài toán bình phương tối thiểu (OLS) tìm hệ số $(s, t)$ khớp dự đoán $\hat{y}$ với ground-truth $d$ (hoặc $1/d$ nếu mô hình xuất `disparity`). **Tại sao bắt buộc ràng buộc $s > 0$?** Nếu không ép $s > 0$, thuật toán có thể chọn $s < 0$ để lật ngược vật gần thành xa nhằm giảm sai số giả tạo — vi phạm hoàn toàn ý nghĩa vật lý!

### 3. Nên nói như thế nào?
> 👉 *Chỉ bảng công cụ bên trái → 3 thẻ chuẩn đánh giá bên phải:*
> *"Về góp ý **công cụ**, nhóm chọn từng nhóm theo đúng mục đích kỹ thuật: **PyTorch + AMP FP16** (tính toán hỗn hợp 16-bit giúp giảm VRAM và tăng tốc `~2×`) để tự cài đặt Pix2Pix và suy luận thống nhất; **Hugging Face `diffusers`/`transformers`** cùng repo chính thức **`CompVis/depth-fm`** giữ đúng trọng số paper gốc; **`h5py`, OpenCV và SciPy** đọc chuẩn dữ liệu khoa học `float32`/`uint16` không mất độ chính xác và chạy kiểm định thống kê; cùng **Colab Pro / Kaggle** chạy GPU và **Gradio + Plotly** dựng Demo 3D.*
>
> *Để chấm công bằng 5 mô hình, nhóm áp dụng 3 chuẩn ở cột phải: **Eigen Crop** bỏ viền mép nhiễu lệch trục camera Kinect, **Garg Crop** bỏ ~40% bầu trời trống LiDAR nâng tỷ lệ điểm hợp lệ từ `15.3%` lên `26.8%`, và căn chỉnh **Scale/Shift ($s > 0$)** quy đổi cả `depth` tương đối lẫn `disparity` ($1/d$) về cùng hệ mét mà không bị lật ngược chiều gần–xa."*

---

## SLIDE 7: Ý NGHĨA & LÝ DO DÙNG ĐỒNG THỜI CÁC CHỈ SỐ ĐÁNH GIÁ *(35 giây)*

### 1. Trên màn chiếu
- Bảng 5 thang đo (`AbsRel`, `RMSE`, `δ₁/δ₂/δ₃`, `Latency & VRAM`, `Định tính & 3D Point Cloud`).

### 2. Giải thích lý thuyết & Thuật ngữ
- **`AbsRel` (Absolute Relative Error — càng nhỏ càng tốt):** $\frac{1}{N}\sum \frac{|d_i - \hat{d}_i|}{d_i}$. Nhờ chia cho $d_i$, sai số được chuẩn hóa theo tỷ lệ phần trăm khoảng cách thật — giải quyết nhược điểm của sai số tuyệt đối thuần (sai `0.5 m` ở vật cách `1 m` là đâm xe `50%`, nhưng ở `50 m` chỉ là `1%`), đồng thời so sánh được giữa NYU (`0–10 m`) và KITTI (`2–80 m`).
- **`RMSE` (Root Mean Squared Error — mét, càng nhỏ càng tốt):** $\sqrt{\frac{1}{N}\sum (d_i - \hat{d}_i)^2}$. Vì bình phương sai số nên **cực kỳ nhạy với ngoại lai lớn (*outliers*) ở vùng xa** — một điểm sai `20 m` bị phạt nặng gấp `400` lần điểm sai `1 m`.
- **Ngưỡng tỷ số $\delta_k$ ($\delta_1, \delta_2, \delta_3$ — %, càng lớn càng tốt):** Phần trăm pixel thỏa $\max(\hat{d}_i/d_i, \, d_i/\hat{d}_i) < 1.25^k$:
  - $\delta_1$ ($< 1.25$, sai số dưới `25%`): ngưỡng chặt đánh giá độ sắc nét chính xác.
  - $\delta_2$ ($< 1.5625$): ngưỡng trung bình.
  - $\delta_3$ ($< 1.9531$, sai số dưới `95%`): bắt các vùng bị "sụp đổ" sai hoàn toàn (như nhầm bầu trời thành tường gần).
  - *Ưu điểm:* Không bị vài % pixel nhiễu (gương, kính) kéo lệch toàn bộ điểm trung bình như `AbsRel`/`RMSE`.
- **Đường biên Pareto (Latency & VRAM):** Tập các mô hình không bị mô hình nào khác thắng đồng thời ở cả độ chính xác lẫn tốc độ — giúp chọn mô hình tối ưu theo nhu cầu thực tế.
- **3D Point Cloud & *Flying Pixels*:** Chiếu ngược từng pixel $(u, v, \hat{d})$ về tọa độ 3D $(X, Y, Z) = \left(\frac{(u-c_x)\hat{d}}{f_x}, \frac{(v-c_y)\hat{d}}{f_y}, \hat{d}\right)$. Nếu mô hình làm mờ biên vật thể (như `L1-only`), các pixel ở ranh giới giữa tiền cảnh `2 m` và hậu cảnh `6 m` bị nội suy thành giá trị trung gian `4 m`, tạo ra đám điểm lơ lửng giả giữa không trung gọi là ***flying pixels*** — ảnh màu 2D nhìn qua rất khó thấy nhưng xoay khối 3D sẽ lộ ngay!

### 3. Nên nói như thế nào?
> 👉 *Chỉ từ trên xuống dưới từng dòng bảng:*
> *"Lý do nhóm bắt buộc dùng đồng thời 5 nhóm thước đo là mỗi thang đo bắt một loại lỗi khác nhau: **`AbsRel`** chia sai số cho khoảng cách thật $d$ nên công bằng giữa vật gần và xa — sai `0.5 m` ở `1 m` là lỗi nặng `50%`, nhưng ở `50 m` chỉ `1%`; **`RMSE`** bình phương sai số nên **phạt rất nặng các điểm ngoại lai (*outliers*) ở vùng xa**; bộ ngưỡng **$\delta_1, \delta_2, \delta_3$** đo trực tiếp % diện tích ảnh đạt chuẩn (`<25%`, `<56%`, `<95%`) để tránh bị vài % pixel gương/kính kéo lệch trung bình; còn **Latency/VRAM** đánh giá đường biên Pareto và **3D Point Cloud** vạch trần lỗi cong tường hay *flying pixels* (điểm bay lơ lửng ở biên bị mờ) mà ảnh 2D che giấu."*

---

## SLIDE 8: PHÂN CÔNG CHI TIẾT & TIẾN ĐỘ TỪNG THÀNH VIÊN *(40 giây)*

### 1. Trên màn chiếu
- Bảng 3 cột (`Thành viên` | `Mô hình phụ trách` | `Nhiệm vụ`) phân rõ trách nhiệm 4 thành viên.

### 2. Mục tiêu cần nhấn mạnh
- Trả lời thẳng yêu cầu của giảng viên ở thông báo tiến độ: **"phân công chi tiết công việc từng thành viên trong nhóm"**. Mỗi người vừa phụ trách 1 mô hình riêng, vừa gánh 1 đầu việc chung rõ ràng (Data/Eval + Demo 3D; Báo cáo phân tích & Slide; Chuẩn hóa GPU & Trực quan hóa; Ảnh thực tế & Pareto).

### 3. Nên nói như thế nào?
> 👉 *Chỉ lần lượt từng dòng thành viên:*
> *"Khắc phục góp ý bảng phân công buổi đầu, nhóm đã tách rạch ròi đầu mối từng mô hình đi kèm nhiệm vụ chung: **Em (Đức — `20250792E`)** phụ trách **Pix2Pix**, pipeline dữ liệu NYU/KITTI, script chấm chung `evaluate.py` và Demo Gradio 3D; **bạn Hương (`20251084E`)** phụ trách **Lotus-G/D** và **Baseline Depth Anything V2** — đã xong 100% benchmark chính NYU & KITTI kèm báo cáo phân tích; **bạn Quang (`20250756E`)** phụ trách **DepthFM**, chuẩn hóa đo tốc độ cùng GPU và trực quan hóa — đã xong benchmark chính NYU & KITTI; còn **bạn Mạnh (`20225361`)** phụ trách **Marigold**, ảnh tự chụp `real_photos/` và biểu đồ Pareto — đã có số liệu NYU cùng 6 điểm ablation và đang chạy lại đúng chuẩn `652` ảnh KITTI."*

---

## SLIDE 9: PIPELINE DỮ LIỆU & HỆ THỐNG ĐÁNH GIÁ CHUNG *(40 giây)*

### 1. Trên màn chiếu
- **Trái:** 4 bước tiền xử lý dữ liệu & chuẩn chấm điểm (`h5py` transpose, tách `715/80` anti-leakage, KITTI `uint16/256.0` & 5 độ phân giải, chuẩn đầu ra chung & `eval/evaluate.py`).
- **Phải:** Hình kiểm chứng `data_sanity_check.png`.

### 2. Giải thích lý thuyết & Thuật ngữ
- **Lỗi xoay trục HDF5 `h5py`:** File gốc `nyu_depth_v2_labeled.mat` lưu ở định dạng MATLAB v7.3 (HDF5) theo quy ước **ưu tiên cột (*column-major*)**, còn NumPy/Python đọc theo quy ước **ưu tiên hàng (*row-major*)**. Do đó mảng ảnh đọc ra có kích thước `(N, 3, 640, 480)` bị xoay $90^\circ$ và lật — bắt buộc phải chuyển vị trục `transpose(0, 3, 2, 1)` về `(N, 480, 640, 3)` rồi mới kiểm chứng trực quan bằng mắt.
- **Rò rỉ dữ liệu (*Data Leakage*):** Nếu dùng trực tiếp tập `654` ảnh test NYU để theo dõi validation và chọn epoch `best.pt` cho Pix2Pix, kết quả đánh giá sẽ bị lạc quan giả tạo (*test-set overfitting*). Tách nội bộ `715` train / `80` val (`seed=42`) từ tập `795` train giữ cho `654` ảnh test hoàn toàn chưa từng bị chạm tới.
- **5 độ phân giải camera KITTI:** Do hiệu chỉnh méo ống kính (*rectification*) khác nhau theo từng ngày quay, `652` ảnh KITTI gồm 5 kích thước (`375×1242`, `370×1226`, `376×1241`, `370×1224`, `374×1238`). Vì vậy Garg Crop phải tính theo **tỷ lệ phần trăm** (`0.4081H..0.9919H`) chứ không cắt cứng theo tọa độ pixel cố định.
- **3 không gian đầu ra (`output_space`):** `metric_depth` (Pix2Pix), `depth` tương đối (Marigold, DepthFM, Lotus-D), `disparity` $1/d$ (Lotus-G, DA-V2) — tất cả quy về chung 1 script `eval/evaluate.py` để chấm công bằng tuyệt đối.

### 3. Nên nói như thế nào?
> 👉 *Chỉ lần lượt 4 ý trái → chỉ hình `data_sanity_check.png` bên phải:*
> *"Đi vào phần việc đã hoàn thành: trước hết về **tiền xử lý dữ liệu và hệ thống đánh giá chung**, em đã giải quyết 4 bài toán kỹ thuật quan trọng. Thứ nhất, khi đọc file `.mat` của NYU bằng Python `h5py`, do MATLAB lưu theo cột còn Python đọc theo hàng nên ảnh bị xoay $90^\circ$ — em đã chuyển vị trục về `(480, 640, 3)` và kiểm chứng trực quan như hình bên phải, ảnh RGB và bản đồ độ sâu đứng thẳng, khớp từng pixel. Thứ hai, để tuyệt đối không bị **rò rỉ tập test (data leakage)**, em tách riêng `715` train / `80` val nội bộ để chọn checkpoint tốt nhất, giữ sạch 100% tập `654` test. Thứ ba, trên `652` ảnh KITTI em giải mã `uint16 / 256.0`, lọc `84.7%` điểm trống và dùng Garg Crop theo tỷ lệ cho đủ 5 kích thước camera. Cuối cùng, thống nhất chuẩn đầu ra `.npy` + `perf.json` để cả 4 thành viên chấm chung trên 1 script `evaluate.py`."*

---

## SLIDE 10: HUẤN LUYỆN & ABLATION PIX2PIX — BẢNG SỐ LIỆU *(40 giây)*

### 1. Trên màn chiếu
- Bảng 3 cấu hình Pix2Pix (`pix2pix_nyu_256 cGAN+L1`, `pix2pix_nyu_256_l1only`, `pix2pix_nyu_512`) trên 3 cột (`NYU direct`, `NYU aligned`, `KITTI aligned`).
- 2 hộp kết luận Ablation bên dưới.

### 2. Giải thích lý thuyết & Thuật ngữ
- **Ablation Study (Thí nghiệm cắt bỏ / thay đổi từng biến):** Giữ cố định mọi yếu tố (cùng dữ liệu `715/80`, cùng `seed=42`, cùng GPU L4, cùng optimizer), chỉ thay đổi **đúng 1 yếu tố** để cô lập nguyên nhân:
  - *Ablation 1 (`cGAN+L1` vs `L1-only`):* Tắt hoàn toàn nhánh Discriminator PatchGAN để đo đóng góp thực sự của hàm mất mát đối kháng lên độ sâu.
  - *Ablation 2 (`256×256` vs `512×512`):* Tăng độ phân giải đầu vào gấp `4×` diện tích (thêm 1 tầng U-Net từ `54.4M` lên `67.0M` tham số) để kiểm tra trên tập nhãn nhỏ `715` ảnh thì độ phân giải cao có lợi hay gây quá khớp (*overfitting*).
- **Chấm `direct` vs `aligned` cho Pix2Pix:** Vì Pix2Pix học trực tiếp ra mét thật (`[0, 10 m]`), nhóm chấm cả **`direct`** (đo độ chính xác mét tuyệt đối không căn chỉnh) lẫn **`aligned`** (đã căn chỉnh Scale/Shift để so sánh công bằng với các mô hình *affine-invariant*). Chênh lệch giữa `direct` (`0.2846`) và `aligned` (`0.2120`) cho thấy khoảng `25%` sai số của Pix2Pix đến từ lệch thang đo toàn cục (*global scale drift*).
- **Siêu tham số & lưu ý khi hỏi sâu (Q&A):** Chuẩn hóa RGB và depth `[0, 10 m]` về `[-1, 1]`, tăng cường dữ liệu lật ngang đồng bộ (`p = 0.5`) và biến đổi nhẹ sáng/tương phản chỉ trên RGB; optimizer **Adam (`lr = 2×10⁻⁴, β₁ = 0.5, β₂ = 0.999`)**, giữ nguyên `lr` nửa đầu và giảm tuyến tính về `0` nửa sau (`batch = 16` ở `256`, `batch = 8` ở `512`). Checkpoint chọn theo `val AbsRel` trên `80` ảnh (`ep 170 = 0.3052`, `ep 25 = 0.3101`, `ep 105 = 0.2948`). **Đặc biệt:** khi suy luận chỉ giữ lại mạng **Generator**, nhánh **Discriminator PatchGAN không tham gia** nên **không làm tăng độ trễ suy luận**.

### 3. Nên nói như thế nào?
> 👉 *Chỉ dòng tô hồng `pix2pix_nyu_256` → 2 hộp Ablation dưới:*
> *"Với Phương án 1 **Pix2Pix**, em tự cài đặt mạng U-Net (`54.4M` tham số ở `256`, `67.0M` ở `512`) kết hợp PatchGAN `70×70` và huấn luyện đủ 3 cấu hình trên GPU NVIDIA L4. Nhìn vào bảng trên, **`pix2pix_nyu_256 (cGAN+L1)` đạt tốt nhất ở mọi cột**:*
> - *Ở Ablation 1, so với `L1-only`, thêm nhánh PatchGAN giảm **`6.2%` `AbsRel` direct** (`0.3033 → 0.2846`) và tăng **`+3.4%` $\delta_1$** (`48.9% → 52.3%`).*
> - *Ở Ablation 2, tăng lên `512×512` tăng thêm `23%` tham số trên tập train nhỏ `715` ảnh gây quá khớp nhẹ (`aligned AbsRel` tăng `0.2120 → 0.2159`), khẳng định **`256×256 (cGAN+L1)`** là cấu hình tối ưu nhất."*

---

## SLIDE 11: VAI TRÒ ĐIỀU CHUẨN PATCHGAN *(35 giây)*

### 1. Trên màn chiếu
- Đồ thị lớn `pix2pix_training_curves.png` (Train L1 Loss, Val AbsRel, Val $\delta_1$).
- 2 hộp KPI: `Epoch 25 (L1-only) → Epoch 170 (cGAN+L1)` và `41.1 phút (gấp 2.3×) — Best Val Epoch 105`.

### 2. Giải thích lý thuyết & Thuật ngữ
- **Vai trò điều chuẩn cấu trúc (*Structural Regularizer*) của PatchGAN:**
  - Nếu chỉ tối ưu $L_1$ thuần (`L1-only`), nghiệm tối ưu toán học tại vùng bất định là **trung vị (median) mờ** của nhiều khả năng độ sâu → mạng nhanh chóng học thuộc bảng trung bình mờ trên tập train (train loss giảm rất thấp) nhưng validation chạm đáy cực sớm ngay **epoch 25** rồi ngừng tiến bộ.
  - Khi có **PatchGAN**, bất kỳ vùng độ sâu nào bị làm mờ thiếu cấu trúc biên đều bị Discriminator phát hiện là "giả" và phạt ngược về Generator. Áp lực đối kháng này ép U-Net phải học đặc trưng hình học thật thay vì học thuộc mảng mờ, giúp validation tiếp tục giảm đều đến tận **epoch 170**.

### 3. Nên nói như thế nào?
> 👉 *Chỉ vào đường xanh nét đứt (`ep 25`) vs đường đỏ (`ep 170`) trên biểu đồ giữa:*
> *"Nguyên nhân của kết quả bảng vừa rồi thể hiện rất rõ trên đường cong học tập này: đường `L1-only` tuy train loss giảm thấp nhưng chạm đáy validation ngay từ **epoch 25** rồi chững lại do chỉ học mảng mờ trung bình. Ngược lại, nhánh đối kháng PatchGAN đóng vai trò **điều chuẩn cấu trúc**, giúp `cGAN+L1 (256)` tiếp tục tối ưu ổn định đến **epoch 170** chỉ trong `18.1 phút`. Còn bản `512` tốn `41.1 phút` (gấp `2.3×` thời gian) nhưng dừng ở **epoch 105** và không thắng được bản `256`."*

---

## SLIDE 12: ĐÁNH GIÁ ĐỊNH TÍNH PIX2PIX TRÊN NYU TEST *(30 giây)*

### 1. Trên màn chiếu
- Ảnh lưới 4 cảnh NYU Test (`pix2pix_qualitative_comparison.png`): RGB | Ground Truth | `cGAN+L1 (256)` | `L1-only (256)` | `cGAN+L1 (512)`.
- 2 hộp nhận xét bên dưới.

### 2. Giải thích lý thuyết & Thuật ngữ
- **Hiện tượng nhòe biên (*Over-smoothing*):** Đặc trưng cố hữu của hồi quy pixel $L_1/L_2$ thuần — làm các cạnh lưng ghế, khung cửa, kệ sách bị nhòe hòa vào tường phía sau (và khi dựng 3D sẽ tạo nhiều *flying pixels*).
- **Chuẩn hóa bảng màu `Inferno` theo bách phân vị `2–98%`:** Thang màu nhiệt đảo (*sáng/vàng = gần, tối/tím = xa*) được căng độ tương phản chung theo bách phân vị `2–98%` của Ground Truth để so sánh trực quan công bằng giữa các mô hình mà không bị 1% pixel ngoại lai làm bệt màu cả ảnh.
- **Tại sao cửa sổ ngược sáng (`#00188`) gây lỗi?** Vùng chói trắng bị bão hòa cảm biến (`RGB = 255, 255, 255`) mất sạch thông tin kết cấu/phối cảnh, trong khi mô hình học từ đầu trên `715` ảnh không có đủ tri thức ngữ nghĩa để biết đó là cửa sổ nhìn ra ngoài trời.

### 3. Nên nói như thế nào?
> 👉 *Chỉ cột `L1-only` (thứ 4) so với `cGAN+L1 (256)` (thứ 3) ở 2 hàng dưới (`#00554`, `#00972`):*
> *"Kiểm chứng bằng hình ảnh trực quan trên 4 cảnh NYU Test: cột `L1-only` bị **nhòe biên (over-smoothing)** rất nặng — lưng ghế, khung cửa và giá sách hòa tan vào nền; trong khi `cGAN+L1 (256)` giữ đường biên sắc nét rõ rệt, đạt `direct AbsRel` chỉ `0.10–0.15` ở các phòng chuẩn như `#00554` và `#00972`. Các ca lỗi tập trung ở vùng cửa sổ ngược sáng mạnh (`#00188`) và bề mặt tối mất kết cấu."*

---

## SLIDE 13: CROSS-DOMAIN SHIFT (NYU → KITTI) & KS-TEST *(45 giây)*

### 1. Trên màn chiếu
- **Trái:** Ảnh KITTI (`pix2pix_kitti_cross_domain.png`) suy luận bằng cửa sổ trượt ngang trộn mượt cosine.
- **Phải:** Biểu đồ kiểm định thống kê KS-test 2 mẫu (`200` NYU vs `200` KITTI).
- **Dưới:** 3 hộp KPI (`11/11 đặc trưng drift, p < 0.002` | `Kẹt quanh 2.58 ± 0.24 m` | `δ₁: 68.7% → 35.2%`).

### 2. Giải thích lý thuyết & Thuật ngữ
- **Cửa sổ trượt ngang trộn mượt cosine (*Horizontal Sliding-Window Raised-Cosine Blending*):** Ảnh KITTI có tỷ lệ siêu rộng `3.31:1` (`1242×375`). Nếu ép trực tiếp vào mạng `256×256`, ô tô và con đường bị bóp dẹt gấp `3.3×` làm sai lệch hoàn toàn gợi ý kích thước. Kỹ thuật trượt ô vuông `375×375` dọc theo chiều ngang (chồng lấn `50%`) rồi nhân cửa sổ trọng số cosine mượt $\frac{1}{2}(1 - \cos(\dots))$ ở vùng giao giúp loại bỏ hoàn toàn đường nối ghép lẫn lỗi méo tỷ lệ.
- **Kiểm định Kolmogorov–Smirnov 2 mẫu (*Two-sample KS-test*):** Kiểm định thống kê phi tham số (không cần giả sử phân phối chuẩn) đo khoảng cách cực đại $D = \sup_x |F_1(x) - F_2(x)|$ giữa hai hàm phân phối tích lũy thực nghiệm của NYU và KITTI. Giá trị $p < 0.002$ trên cả `11/11` đặc trưng bác bỏ hoàn toàn giả thuyết hai miền có cùng phân phối.
- **Covariate Shift & Prediction Collapse:**
  - *Covariate Shift:* Phân phối đầu vào $P(X)$ thay đổi triệt để (tỷ lệ ảnh `KS = 1.00`, độ sáng bầu trời, mật độ cạnh).
  - *Prediction Collapse:* Dù cảnh KITTI sâu tới `80 m`, đầu ra của Pix2Pix bị "mắc kẹt" hoàn toàn trong vùng nhớ phòng kín quanh **`2.58 ± 0.24 m`** và nhận nhầm bầu trời sáng ở trên cao thành... trần nhà màu trắng ở gần!

### 3. Nên nói như thế nào?
> 👉 *Chỉ vùng bầu trời sáng trên ảnh KITTI trái → sang biểu đồ KS-test phải → 3 hộp KPI dưới:*
> *"Khi đưa Pix2Pix sang chạy **cross-domain trên KITTI**, dù em đã dùng kỹ thuật **cửa sổ trượt ngang trộn mượt cosine** để giữ nguyên tỷ lệ siêu rộng `3.31:1` không bị méo hình, $\delta_1$ vẫn sập từ **`68.7%` xuống `35.2%`**. Để chứng minh định lượng bằng thống kê, em chạy **kiểm định Kolmogorov–Smirnov (KS-test)** 2 mẫu trên `200` ảnh NYU và `200` ảnh KITTI như biểu đồ bên phải: cả **`11/11` đặc trưng đều dịch chuyển mạnh ($p < 0.002$)** (**Covariate Shift**), khiến đầu ra Pix2Pix bị **sụp đổ phân phối (Prediction Collapse)** — kẹt quanh **`2.58 ± 0.24 m`** thay vì vươn tới `80 m` và nhận nhầm bầu trời sáng thành trần nhà gần. Đây là bằng chứng trực tiếp cho thấy cần chuyển sang các mô hình tạo sinh tiền huấn luyện."*

---

## SLIDE 14: BENCHMARK DEPTHFM — FLOW MATCHING *(35 giây)*

### 1. Trên màn chiếu
- Bảng gọn 2 dòng (`NYU 654`: `0.0986 / 0.360 m / 90.14%`; `KITTI 652`: `0.1830 / 4.101 m / 69.81%`).
- 3 thẻ phân tích bên dưới.

### 2. Giải thích lý thuyết & Thuật ngữ
- **Bản chất Flow Matching (*Lipman et al., ICLR 2023; Gui et al., AAAI 2025*):** Nối thẳng ảnh RGB ($t=0$) tới latent độ sâu ($t=1$) bằng nội suy tuyến tính $x_t = (1-t)x_0 + t x_1$, rồi huấn luyện mạng dự đoán trường vận tốc không đổi $v = x_1 - x_0$. Khi suy luận chỉ cần tích phân phương trình vi phân thường (ODE) vài bước là tới đích.
- **Tại sao kết quả KITTI (`69.81%`) đang thấp hơn NYU (`90.14%`) tới `-20.33%`?** Ngoài việc ảnh ngoài trời khó hơn, một giả thuyết kỹ thuật quan trọng cần Quang kiểm tra ở vòng tiếp theo là cách tiền xử lý tỷ lệ khung hình siêu rộng `1242×375` (nếu resize ép vuông sẽ làm biến dạng mạnh hình học đường phố) cùng số bước ODE (`steps`) và kích thước ensemble.

### 3. Nên nói như thế nào?
> 👉 *Chỉ dòng NYU `90.14%` → KITTI `69.81%` → 3 thẻ dưới:*
> *"Tiếp theo là phần thực nghiệm **DepthFM (Flow Matching)** của bạn Quang (`20250756E`). Flow Matching học trường vận tốc đi theo quỹ đạo thẳng ODE giúp sinh độ sâu nhanh trong vài bước từ tri thức tiền huấn luyện. Trên `654` ảnh NYU Test, DepthFM đạt **`AbsRel = 0.0986`, `RMSE = 0.360 m` và `δ₁ = 90.14%`** — thấp hơn Pix2Pix **`2.15` lần** về `AbsRel`. Sang `652` ảnh KITTI ngoài trời, mô hình đạt `δ₁ = 69.81%` (tụt `-20.33%` so với NYU). Ở vòng Ablation tiếp theo, bạn Quang sẽ khảo sát số bước `steps ∈ {1, 2, 4, 10}` và kiểm tra lại cách giữ nguyên tỷ lệ khung hình rộng trên KITTI để cải thiện kết quả ngoài trời."*

---

## SLIDE 15: BẢNG ĐỐI CHIẾU TỔNG HỢP TOÀN NHÓM (NYU & KITTI) *(60 giây)*

### 1. Trên màn chiếu
- Bảng tổng hợp 6 mô hình (`Depth-Anything-V2-Base`, `Lotus-G`, `Lotus-D`, `DepthFM`, `Pix2Pix 256`, `Marigold s10_e5 †`) với 3 chỉ số `AbsRel / RMSE / δ₁` trên NYU (`654`) & KITTI (`652`) + `Độ tụt δ₁`.

### 2. Giải thích lý thuyết & Thuật ngữ (điểm nhấn phản biện quan trọng nhất!)
- **Ý nghĩa thứ hạng:** `Depth Anything V2` (Baseline discriminative huấn luyện trên `62M` ảnh) $\gtrsim$ `Lotus-G/D` (1-step Diffusion) $>$ `Marigold` *(sơ bộ)* $>$ `DepthFM` $\gg$ `Pix2Pix` (supervised từ đầu trên `715` ảnh). Khoảng cách `3.3×` (NYU) đến `5.2×` (KITTI) giữa Lotus và Pix2Pix chứng minh sức mạnh quyết định của **tri thức thị giác tiền huấn luyện (*foundation prior*)**.
- **Nghịch lý thú vị giữa `Lotus-G` và `Lotus-D` (Minh chứng sống cho Slide 7!):**
  - `Lotus-G` (`disparity`, có nhiễu tạo sinh) đạt `AbsRel` KITTI `0.0851` — gần như ngang tuyệt đối baseline `DA-V2` (`0.0847`), nhưng `RMSE` lên tới `4.006 m`.
  - **`Lotus-D`** (`depth`, hồi quy không nhiễu) lại **vô địch toàn bảng về `RMSE`** (`0.271 m` NYU; **`3.075 m`** KITTI — thấp hơn cả `DA-V2` `14.7%` và `Lotus-G` `23.2%`) và tụt $\delta_1$ ít nhất (**`-2.01%`**).
  - *Giải thích toán học:* `Lotus-D` hồi quy trực tiếp trên `depth` và không có nhiễu ngẫu nhiên nên cực ít ngoại lai vùng xa; còn `Lotus-G` và `DA-V2` xuất `disparity` ($1/d$), khi nghịch đảo về mét ở vùng `40–80 m` thì sai số nhỏ bị nhân với $d^2$ làm tăng `RMSE`.
- **Lưu ý phản biện quan trọng về `Aligned Evaluation`:** Các kết quả `aligned` của Lotus, DepthFM, Marigold và DA-V2 có sử dụng ground-truth ở bước chấm để ước lượng hệ số `Scale/Shift` — vì vậy chúng phản ánh **khả năng khôi phục cấu trúc độ sâu tương đối sau hiệu chỉnh**, không đồng nghĩa với khả năng dự đoán khoảng cách mét tuyệt đối nguyên bản (điều mà chỉ mô hình *metric depth* như Pix2Pix trực tiếp xuất ra).
- **Tính minh bạch khoa học:**
  - Nêu thẳng cột KITTI của **Marigold** đang là số liệu sơ bộ chạy trên `1,000` ảnh (`†`) và Mạnh sẽ chạy lại đúng danh sách chuẩn `652` ảnh.
  - Phần **FPS & Peak VRAM** tạm tách ra chưa gộp vì các thành viên chạy trên các GPU khác nhau (L4, T4, Kaggle), sẽ được Quang đo chuẩn hóa trên **cùng 1 GPU** ở bước chốt.

### 3. Nên nói như thế nào?
> 👉 *Quét từ trên xuống dưới bảng → chỉ rõ vào hàng `Lotus-D` (`RMSE 0.271 m / 3.075 m` và `-2.01%`) → chỉ chú thích `†` ở đáy:*
> *"Đây là bảng đối chiếu tổng hợp độ chính xác của toàn nhóm đến hiện tại *(riêng tốc độ FPS và VRAM nhóm sẽ đo chuẩn hóa trên cùng 1 GPU ở bước chốt)*. Thứ hạng phân tầng rất rõ ràng: dẫn đầu là Baseline **`Depth-Anything-V2-Base`**, bám cực sát là cặp 1-step Diffusion **`Lotus-G` và `Lotus-D`** của bạn Hương (`δ₁` đạt `94.8–95.0%` trên NYU và `92.2–92.8%` trên KITTI — giảm `AbsRel` gấp `3.3×` đến `5.2×` so với Pix2Pix).*
>
> *Một phát hiện rất thú vị trên bảng chứng minh trực tiếp lý do phải đo cả `AbsRel` lẫn `RMSE`: `Lotus-G` gần như ngang bằng `DA-V2` về `AbsRel` KITTI (`0.0851` vs `0.0847`), nhưng **`Lotus-D` lại vô địch toàn bảng về `RMSE`** (`0.271 m` NYU và **`3.075 m`** KITTI — thấp hơn cả `DA-V2`) và bền chuyển miền nhất (**`-2.01%`**). Nguyên nhân toán học là `Lotus-D` hồi quy trực tiếp trên không gian `depth` nên rất ít ngoại lai vùng xa, còn không gian `disparity` ($1/d$) của `Lotus-G` khi nghịch đảo ở tầm `40–80 m` sẽ khuếch đại nhiễu lên `RMSE`. Tiếp theo là **`Marigold`** (số liệu KITTI đang ghi chú chạy trên `1,000` ảnh và Mạnh sẽ chuẩn hóa lại đúng `652` ảnh), **`DepthFM`** và **`Pix2Pix`** học từ đầu."*

---

## SLIDE 16: TÀI LIỆU THAM KHẢO *(5 giây — chuyển lướt)*

### 1. Trên màn chiếu
- **Cột trái:** Đúng 5 bài báo mô hình nhóm trực tiếp triển khai (`Pix2Pix CVPR'17`, `Marigold CVPR'24`, `DepthFM AAAI'25`, `Lotus ICLR'25`, `Depth Anything V2 NeurIPS'24`).
- **Cột phải:** 5 bài báo nền tảng về bộ dữ liệu và chuẩn đánh giá (`NYU Depth v2 ECCV'12`, `KITTI IJRR'13`, `Eigen Split/Crop NeurIPS'14`, `Garg Crop ECCV'16`, `MiDaS Scale/Shift & Disparity TPAMI'22`).

### 2. Nên nói như thế nào?
> *"Đây là danh mục các bài báo mô hình, bộ dữ liệu và chuẩn đánh giá chính thức mà nhóm đã tham khảo và triển khai."*

---

## SLIDE 17: THANK YOU & Q&A *(10 giây)*

### 1. Nên nói như thế nào?
> *"Trên đây là toàn bộ báo cáo tiến độ của Nhóm 2. Nhóm em rất mong nhận được góp ý và sẵn sàng trả lời câu hỏi của Thầy/Cô và các bạn. Em xin cảm ơn!"*

---

## PHỤ LỤC Q&A (BACKUP SLIDES — CHỈ BẤM MỞ KHI GIẢNG VIÊN HỎI SÂU)

### SLIDE 18 (`Phụ lục A1`): BẢNG ĐỦ 5 CHỈ SỐ ($\delta_1, \delta_2, \delta_3$) & THỐNG KÊ `2,101` ẢNH
- **Khi nào mở:** Khi giảng viên hỏi *"Chỉ số `δ₂, δ₃` đâu?"*, *"Tập `ablation_100` có đại diện cho `654` ảnh test không?"*, hoặc *"Cho xem phân vị `p95` và độ lệch chuẩn của NYU & KITTI?"*.
- **Cách trả lời nhanh:** *"Dạ bảng trên có đủ `δ₁, δ₂, δ₃` của cả 6 mô hình; còn bảng dưới là thống kê thực đo trên toàn bộ `2,101` ảnh — đặc biệt tập `nyu_ablation_100` có mean `2.695 m` so với `2.740 m` của toàn bộ `654` test (độ lệch dưới `1.6%`), đảm bảo tính đại diện cao cho các thí nghiệm ablation."*

### SLIDE 19 (`Phụ lục A2`): BẢNG 6 CẤU HÌNH ABLATION MARIGOLD (`nyu_ablation_100`, Tesla T4)
- **Khi nào mở:** Khi giảng viên hỏi *"Cơ sở nào khẳng định Marigold sụp ở 1 bước (`47.2%`) và chậm ở ensemble lớn?"*.
- **Cách trả lời nhanh:** *"Dạ bảng này trích nguyên bản từ thực nghiệm ablation 6 cấu hình của bạn Mạnh trên Tesla T4: ở `s1_e1` (1 bước), Marigold sụp xuống `AbsRel = 0.3448`, `δ₁ = 47.24%`; tăng lên `s4_e1` mới phục hồi về `91.79%`; còn tăng từ `s10_e1` (`2.14 s`) lên `s10_e10` (`23.27 s`, chậm gấp `10.9×`) chỉ cải thiện thêm `+0.60%` $\delta_1$ — cho thấy lợi ích giảm dần và chi phí tính toán rất lớn của multi-step Diffusion so với 1-step Lotus."*
