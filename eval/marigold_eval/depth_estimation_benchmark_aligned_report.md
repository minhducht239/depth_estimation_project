# BÁO CÁO KẾT QUẢ BENCHMARK CÁC MÔ HÌNH ƯỚC LƯỢNG ĐỘ SÂU

## 1. Mục tiêu thực nghiệm

Thực nghiệm nhằm đánh giá và so sánh ba mô hình ước lượng độ sâu gồm
**Lotus-G**, **Lotus-D** và **Depth Anything V2 Base** trên hai bộ dữ
liệu **NYU Depth V2** và **KITTI**. Các khía cạnh được đánh giá gồm chất
lượng dự đoán độ sâu, tốc độ suy luận và mức tiêu thụ bộ nhớ GPU.

Báo cáo chỉ trình bày kết quả **Aligned Evaluation**; không bao gồm
Direct Evaluation.

## 2. Thiết lập thực nghiệm

### 2.1. Bộ dữ liệu

  Bộ dữ liệu       Số ảnh đánh giá Môi trường
  -------------- ----------------- ------------
  NYU Depth V2                 654 Indoor
  KITTI                        652 Outdoor

Quá trình đánh giá sử dụng tập test của từng bộ dữ liệu và vùng đánh giá
tương ứng:

-   **NYU:** Eigen crop `[45:471, 41:601]`; giới hạn độ sâu hợp lệ từ
    0.001 đến 10 m.
-   **KITTI:** Eigen evaluation crop; giới hạn độ sâu hợp lệ từ 0.001
    đến 80 m.

Các pixel không hợp lệ, giá trị NaN/Inf và những pixel nằm ngoài khoảng
độ sâu quy định được loại khỏi quá trình tính toán.

### 2.2. Phương pháp alignment

Do các mô hình có cách biểu diễn đầu ra khác nhau, phương pháp alignment
được lựa chọn tương ứng:

  -----------------------------------------------------------------------
  Mô hình                 Loại đầu ra             Alignment
  ----------------------- ----------------------- -----------------------
  Lotus-G                 Relative disparity      Disparity alignment

  Lotus-D                 Relative depth          Depth alignment

  Depth Anything V2 Base  Relative inverse        Disparity alignment
                          depth/disparity-like    
  -----------------------------------------------------------------------

Quá trình alignment sử dụng ground truth để ước lượng hệ số scale và
shift, sau đó chuyển đổi prediction về cùng hệ quy chiếu với ground
truth trước khi tính metric. Vì vậy, kết quả phản ánh khả năng khôi phục
cấu trúc độ sâu tương đối sau hiệu chỉnh, không phản ánh trực tiếp khả
năng dự đoán khoảng cách tuyệt đối theo mét mà không cần hiệu chỉnh.

### 2.3. Các chỉ số đánh giá

-   **AbsRel:** Sai số tương đối tuyệt đối trung bình; càng thấp càng
    tốt.
-   **RMSE:** Căn bậc hai của sai số bình phương trung bình; càng thấp
    càng tốt.
-   **δ1, δ2, δ3:** Tỷ lệ pixel có sai số tỷ lệ nhỏ hơn lần lượt (1.25),
    (1.25\^2), (1.25\^3); càng cao càng tốt.
-   **Inference Time:** Thời gian suy luận trung bình trên một ảnh; càng
    thấp càng tốt.
-   **FPS:** Số ảnh xử lý trung bình trong một giây; càng cao càng tốt.
-   **Peak VRAM:** Bộ nhớ GPU tối đa được cấp phát trong quá trình
    benchmark; càng thấp càng tốt.

Các metric chất lượng được tính trên từng ảnh hợp lệ, sau đó lấy trung
bình trên toàn bộ tập test. FPS được tính theo công thức:

\[ FPS = `\frac{1}{T_{avg}}`{=tex} \]

Trong đó (T\_{avg}) là thời gian suy luận trung bình trên một ảnh.

## 3. Kết quả benchmark

Bảng dưới đây tổng hợp toàn bộ chỉ số chất lượng, tốc độ suy luận và tài
nguyên GPU của ba mô hình trên hai bộ dữ liệu.

  ---------------------------------------------------------------------------------------------------------------------------------------------------
  Model      Dataset   Mode      Alignment     Images      AbsRel ↓    RMSE ↓          δ1 ↑      δ2 ↑      δ3 ↑ Avg. time (s)         FPS ↑ Peak VRAM
                                 type                                                                                       ↓                  (GB) ↓
  ---------- --------- --------- ----------- -------- ------------- --------- ------------- --------- --------- ------------- ------------- ---------
  Lotus-G    NYU       Aligned   Disparity        654       0.06415   0.31131       0.94989   0.98703   0.99577       0.31978        3.1272    6.5884

  Lotus-G    KITTI     Aligned   Disparity        652       0.08511   4.00559       0.92245   0.98393   0.99642       0.44458        2.2493    6.9798

  Lotus-D    NYU       Aligned   Depth            654       0.06536   0.27098       0.94821   0.98699   0.99652       0.33961        2.9446   11.4162

  Lotus-D    KITTI     Aligned   Depth            652       0.09334   3.07539       0.92813   0.98795   0.99664       0.46531        2.1491   11.8065

  Depth      NYU       Aligned   Disparity        654   **0.05759**   0.28617   **0.95893**   0.98792   0.99614   **0.06925**   **14.4413**   10.7136
  Anything                                                                                                                                  
  V2 Base                                                                                                                                   

  Depth      KITTI     Aligned   Disparity        652   **0.08474**   3.60482   **0.93465**   0.98866   0.99694   **0.26822**    **3.7283**   11.1905
  Anything                                                                                                                                  
  V2 Base                                                                                                                                   
  ---------------------------------------------------------------------------------------------------------------------------------------------------

*Ghi chú: Các giá trị tốt nhất trong từng dataset được in đậm ở những
chỉ số mà mô hình tương ứng dẫn đầu. Ký hiệu ↓ biểu thị càng thấp càng
tốt; ↑ biểu thị càng cao càng tốt.*

## 4. Nhận xét kết quả

### 4.1. Kết quả trên NYU Depth V2

Trên NYU, Depth Anything V2 Base đạt AbsRel thấp nhất (0.05759) và δ1
cao nhất (0.95893). Điều này cho thấy sau disparity alignment, mô hình
có khả năng khôi phục cấu trúc độ sâu tương đối tốt trên tập ảnh indoor.
Mô hình cũng có RMSE 0.28617 m, thấp hơn Lotus-G (0.31131 m) nhưng cao
hơn Lotus-D (0.27098 m).

Lotus-D đạt RMSE thấp nhất trên NYU, trong khi AbsRel và δ1 nhỉnh kém
hơn Lotus-G và Depth Anything V2. Lotus-G có kết quả chất lượng cạnh
tranh và sử dụng VRAM thấp hơn đáng kể so với hai mô hình còn lại.

### 4.2. Kết quả trên KITTI

Trên KITTI, Depth Anything V2 Base tiếp tục đạt AbsRel thấp nhất
(0.08474) và δ1 cao nhất (0.93465). Tuy nhiên, chênh lệch AbsRel giữa
Depth Anything V2 và Lotus-G (0.08511) rất nhỏ, nên chưa thể khẳng định
Depth Anything V2 vượt trội rõ rệt về chỉ số này.

Lotus-D đạt RMSE thấp nhất trên KITTI (3.07539 m), thấp hơn Depth
Anything V2 (3.60482 m) và Lotus-G (4.00559 m). Ngược lại, AbsRel của
Lotus-D cao nhất trong ba mô hình. Điều này cho thấy thứ hạng mô hình
phụ thuộc vào metric được sử dụng.

### 4.3. Tốc độ suy luận và tài nguyên GPU

Depth Anything V2 Base có tốc độ suy luận cao nhất trên cả hai bộ dữ
liệu: 14.44 FPS trên NYU và 3.73 FPS trên KITTI. Trên NYU, tốc độ của mô
hình cao hơn khoảng 4.6 lần Lotus-G và 4.9 lần Lotus-D. Trên KITTI, mô
hình nhanh hơn khoảng 1.7 lần so với hai mô hình Lotus.

Lotus-G có mức tiêu thụ VRAM thấp nhất, khoảng 6.59 GB trên NYU và 6.98
GB trên KITTI. Đây là lợi thế đáng kể nếu triển khai trên GPU có dung
lượng bộ nhớ hạn chế. Lotus-D có mức tiêu thụ VRAM cao nhất, khoảng
11.42--11.81 GB. Depth Anything V2 nằm giữa hai mô hình Lotus về mức sử
dụng bộ nhớ.

### 4.4. So sánh giữa NYU và KITTI

Cả ba mô hình đều có AbsRel cao hơn trên KITTI so với NYU. Cụ thể,
AbsRel của Lotus-G tăng từ 0.06415 lên 0.08511; Lotus-D tăng từ 0.06536
lên 0.09334; Depth Anything V2 tăng từ 0.05759 lên 0.08474.

Kết quả này cho thấy bài toán trên KITTI khó hơn trong thiết lập thực
nghiệm hiện tại. Một số nguyên nhân có thể bao gồm khác biệt giữa môi
trường indoor và outdoor, phạm vi độ sâu lớn hơn, vật thể ở xa và sự
thay đổi về điều kiện ánh sáng. Tuy nhiên, không nên so sánh trực tiếp
RMSE giữa hai dataset để kết luận khả năng tổng quát hóa, vì phân phối
và phạm vi độ sâu của chúng khác nhau.

## 5. Hạn chế của thực nghiệm

1.  **Có sử dụng ground truth để alignment:** Các chỉ số chất lượng là
    kết quả sau khi hiệu chỉnh scale/shift bằng ground truth. Vì vậy,
    không thể xem đây là hiệu năng metric depth nguyên bản của mô hình.
2.  **Khác biệt về phương pháp alignment:** Lotus-G và Depth Anything V2
    sử dụng disparity alignment, trong khi Lotus-D sử dụng depth
    alignment. Việc so sánh cần được diễn giải trong phạm vi thiết lập
    đánh giá đã chọn, không phải phép so sánh hoàn toàn đồng nhất về
    biểu diễn đầu ra.
3.  **Khác biệt giữa hai bộ dữ liệu:** NYU và KITTI có môi trường, kích
    thước ảnh và phạm vi độ sâu khác nhau. Không nên dùng RMSE giữa hai
    dataset để xếp hạng khả năng tổng quát hóa.
4.  **Hiệu năng phụ thuộc môi trường chạy:** FPS và Peak VRAM có thể
    thay đổi theo GPU, phiên bản CUDA, PyTorch, quy trình tiền xử lý và
    cấu hình inference.
5.  **Chưa đánh giá độ ổn định thống kê:** Báo cáo sử dụng giá trị trung
    bình trên toàn bộ tập test; chưa có độ lệch chuẩn hoặc khoảng tin
    cậy của metric theo từng ảnh.

## 6. Kết luận

Kết quả benchmark cho thấy không có một mô hình tốt nhất trên tất cả các
tiêu chí:

-   **Depth Anything V2 Base** đạt AbsRel và δ1 tốt nhất trên cả NYU và
    KITTI, đồng thời có tốc độ suy luận cao nhất. Đây là mô hình nổi bật
    khi ưu tiên chất lượng tương đối và tốc độ xử lý.
-   **Lotus-G** có chất lượng cạnh tranh, đặc biệt trên NYU, và có mức
    tiêu thụ VRAM thấp nhất. Đây là lợi thế khi triển khai trên phần
    cứng có giới hạn bộ nhớ GPU.
-   **Lotus-D** đạt RMSE thấp nhất trên cả hai bộ dữ liệu, nhưng AbsRel
    cao hơn và tốc độ suy luận thấp hơn. Mô hình đáng chú ý khi xem xét
    riêng chỉ số RMSE.

Nhìn chung, Depth Anything V2 Base thể hiện sự cân bằng tốt giữa chất
lượng dự đoán tương đối và tốc độ suy luận trong thí nghiệm này. Lotus-G
có ưu thế về hiệu quả sử dụng tài nguyên, còn Lotus-D có lợi thế về
RMSE.

**Lưu ý khi diễn giải:** Đây là kết quả relative-depth evaluation sau
alignment. Không nên diễn giải các chỉ số trên như khả năng dự đoán
khoảng cách tuyệt đối theo mét mà không cần hiệu chỉnh.
