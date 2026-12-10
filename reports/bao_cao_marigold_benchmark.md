# BÁO CÁO KẾT QUẢ BENCHMARK & ABLATION — MÔ HÌNH MARIGOLD (`v1.0`)

## 1. Mục tiêu thực nghiệm

Thực nghiệm nhằm đánh giá hiệu năng của mô hình tạo sinh dựa trên khuếch tán đa bước **Marigold (`prs-eth/marigold-depth-v1-0`)** trên hai bộ dữ liệu **NYU Depth V2** (môi trường trong nhà) và **KITTI Eigen Test** (môi trường ngoài trời), đồng thời thực hiện **Ablation Study** để khảo sát tác động của số bước khử nhiễu (`steps`) và kích thước tổng hợp (`ensemble`). Báo cáo cũng đối chiếu kết quả của Marigold với các mô hình khác trong nhóm gồm **Lotus-G**, **Lotus-D**, **Depth Anything V2 Base**, **DepthFM** và **Pix2Pix-256**.

Báo cáo trình bày kết quả **Aligned Evaluation** (`depth` alignment); không bao gồm Direct Evaluation vì Marigold dự đoán độ sâu tương đối (affine-invariant depth).

---

## 2. Thiết lập thực nghiệm

### 2.1. Bộ dữ liệu

| Bộ dữ liệu | Tập đánh giá | Số ảnh | Môi trường | Vùng & ngưỡng đánh giá |
| :--- | :--- | ---: | :--- | :--- |
| **NYU Depth V2** | `nyu_test` | 654 | Indoor | Eigen crop `[45:471, 41:601]`; $0.001 < d \le 10.0\text{ m}$ |
| **NYU Ablation** | `nyu_ablation_100` | 100 | Indoor | Trích cố định từ `nyu_test` (`seed=42`), cùng vùng đánh giá NYU |
| **KITTI** | `kitti_test` (Eigen Test) | 652 | Outdoor | Garg crop `[0.4081H:0.9919H, 0.0359W:0.9641W]`; $0.001 < d < 80.0\text{ m}$ |

Các pixel khuyết dữ liệu (LiDAR thưa trên KITTI), giá trị `NaN`/`Inf` và các pixel ngoài khoảng độ sâu hợp lệ được loại khỏi quá trình tính toán.

### 2.2. Cấu hình suy luận & Phương pháp alignment

- **Phần cứng & Cấu hình:** NVIDIA **Tesla T4** (Kaggle), `precision = fp16`, `seed = 42`, `processing_resolution = 768`.
- **Cấu hình chuẩn (Benchmark chính):** `marigold_s10_e5` (`steps=10`, `ensemble=5`).
- **Alignment:** `output_space = "depth"`. Với mỗi ảnh, ước lượng hệ số $(s, t)$ với $s > 0$ bằng bình phương tối thiểu sao cho $s \cdot \hat{y} + t \approx d_{gt}$ trên tập pixel hợp lệ, sau đó cắt ngưỡng về $[d_{\min}, d_{\max}]$ trước khi tính metric.

### 2.3. Các chỉ số đánh giá

- **AbsRel:** Sai số tương đối tuyệt đối trung bình; càng thấp càng tốt (↓).
- **RMSE:** Căn bậc hai sai số bình phương trung bình (đơn vị mét); càng thấp càng tốt (↓).
- **δ1, δ2, δ3:** Tỷ lệ pixel có $\max(\hat{d}/d, d/\hat{d}) < 1.25^k$ ($k \in \{1, 2, 3\}$); càng cao càng tốt (↑).
- **Avg. time (s) & FPS:** Thời gian suy luận trung bình trên một ảnh và tốc độ khung hình ($\text{FPS} = 1 / T_{\text{avg}}$).
- **Peak VRAM (GB):** Bộ nhớ GPU tối đa được cấp phát trong quá trình suy luận (`peak_vram_mb / 1024`).

---

## 3. Kết quả thực nghiệm

### 3.1. Benchmark chính của Marigold (`marigold_s10_e5`)

| Config | Dataset | Images | AbsRel ↓ | RMSE ↓ | δ1 ↑ | δ2 ↑ | δ3 ↑ | Avg. time (s) ↓ | FPS ↑ | Peak VRAM (GB) ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `marigold_s10_e5` | NYU (`nyu_test`) | 654 | 0.06959 | 0.28285 | 0.93955 | 0.98541 | 0.99629 | 12.05485 | 0.0830 | 3.4366 |
| `marigold_s10_e5` | KITTI (`kitti_test`) | 652 | 0.11363 | 3.67285 | 0.87137 | 0.97480 | 0.99148 | 6.09206 | 0.1641 | 5.3677 |

### 3.2. Kết quả Ablation Study trên `nyu_ablation_100` (100 ảnh cố định)

| Config | Steps | Ensemble | AbsRel ↓ | RMSE ↓ | δ1 ↑ | δ2 ↑ | δ3 ↑ | Avg. time (s) ↓ | FPS ↑ | Peak VRAM (GB) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `marigold_s1_e1` | 1 | 1 | 0.34484 | 0.93535 | 0.47241 | 0.78405 | 0.91339 | **0.75583** | **1.3230** | **3.4331** |
| `marigold_s4_e1` | 4 | 1 | 0.07773 | 0.29862 | 0.91793 | 0.98212 | 0.99486 | 1.21064 | 0.8260 | **3.4331** |
| `marigold_s10_e1` | 10 | 1 | 0.07304 | 0.28641 | 0.92450 | 0.98563 | 0.99667 | 2.14455 | 0.4663 | **3.4331** |
| `marigold_s50_e1` | 50 | 1 | 0.07153 | 0.28385 | 0.92951 | 0.98618 | 0.99665 | 8.32872 | 0.1201 | **3.4331** |
| `marigold_s10_e5` | 10 | 5 | 0.06991 | 0.27410 | 0.92862 | 0.98730 | **0.99749** | 12.56264 | 0.0796 | 3.4366 |
| `marigold_s10_e10` | 10 | 10 | **0.06904** | **0.27193** | **0.93052** | **0.98793** | **0.99749** | 23.27145 | 0.0430 | 3.4410 |

### 3.3. Đối chiếu với các mô hình khác trong nhóm (cùng tập 654 NYU & 652 KITTI, Aligned)

| Model | Dataset | Images | Alignment | AbsRel ↓ | RMSE ↓ | δ1 ↑ | Avg. time (s) ↓ | FPS ↑ | Peak VRAM (GB) ↓ |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Depth Anything V2 Base** | NYU | 654 | Disparity | **0.05759** | 0.28617 | **0.95893** | **0.06925** | **14.4413** | 10.7136 |
| **Lotus-G** | NYU | 654 | Disparity | 0.06415 | 0.31131 | 0.94989 | 0.31978 | 3.1272 | 6.5884 |
| **Lotus-D** | NYU | 654 | Depth | 0.06536 | **0.27098** | 0.94821 | 0.33961 | 2.9446 | 11.4162 |
| **Marigold (`s10_e5`)** | NYU | 654 | Depth | 0.06959 | 0.28285 | 0.93955 | 12.05485 | 0.0830 | **3.4366** |
| **DepthFM** | NYU | 654 | Depth | 0.09856 | 0.35958 | 0.90140 | 3.23626 | 0.3090 | 9.7470 |
| **Pix2Pix-256** *(L4)* | NYU | 654 | Depth (aligned) | 0.21204 | 0.66005 | 0.68724 | 0.01697 | 58.93 | 1.0194 |
| **Depth Anything V2 Base** | KITTI | 652 | Disparity | **0.08474** | 3.60482 | **0.93465** | **0.26822** | **3.7283** | 11.1905 |
| **Lotus-G** | KITTI | 652 | Disparity | 0.08511 | 4.00559 | 0.92245 | 0.44458 | 2.2493 | 6.9798 |
| **Lotus-D** | KITTI | 652 | Depth | 0.09334 | **3.07539** | 0.92813 | 0.46531 | 2.1491 | 11.8065 |
| **Marigold (`s10_e5`)** | KITTI | 652 | Depth | 0.11363 | 3.67285 | 0.87137 | 6.09206 | 0.1641 | **5.3677** |
| **DepthFM** | KITTI | 652 | Depth | 0.18302 | 4.10117 | 0.69805 | 4.80880 | 0.2080 | 11.6200 |
| **Pix2Pix-256** *(L4)* | KITTI | 652 | Depth (aligned) | 0.44180 | 9.14426 | 0.35181 | 0.01697 | 58.93 | 1.0194 |

---

## 4. Nhận xét kết quả

### 4.1. Phân tích Ablation: Tác động của `steps` (`ensemble = 1`)
- **`steps=1` không phù hợp cho Marigold v1.0:** `AbsRel` đạt `0.34484` và `δ1` chỉ đạt `0.47241`, do bộ lập lịch khử nhiễu đa bước (DDIM) của Marigold không được chưng cất cho suy luận 1 bước như Lotus.
- **Bước nhảy quyết định tại `1 → 4` bước:** Chỉ cần tăng lên 4 bước, `AbsRel` giảm mạnh `77.5%` (từ `0.34484` xuống `0.07773`) và `δ1` tăng từ `0.47241` lên `0.91793`, với độ trễ chỉ `1.21064 s`.
- **Hội tụ và bão hòa từ `10 → 50` bước:** Từ `4 → 10` bước, `AbsRel` giảm thêm `0.00469` (`0.07773 → 0.07304`) ở mức `2.14455 s`. Khi tăng tiếp gấp 5 lần lên `50` bước, `AbsRel` chỉ cải thiện thêm `0.00151` (`0.07304 → 0.07153`) và `δ1` tăng `0.00501`, nhưng thời gian chạy tăng **3.88 lần** (`8.32872 s`).
- **Peak VRAM không đổi theo `steps`:** Giữ cố định ở mức `3515.49 MB` (`3.4331 GB`).

### 4.2. Phân tích Ablation: Tác động của `ensemble` (`steps = 10`)
- **Giảm phương sai nhưng chi phí tăng tuyến tính:** Tăng `ensemble` từ `1 → 5` giúp `AbsRel` giảm từ `0.07304` xuống `0.06991` và `RMSE` giảm từ `0.28641 m` xuống `0.27410 m`, đổi lại độ trễ tăng **5.86 lần** (`2.14455 s → 12.56264 s`).
- **Bão hòa rõ rệt ở `ens=10`:** Tăng tiếp từ `5 → 10` chỉ cải thiện thêm `0.00087` ở `AbsRel` (`0.06991 → 0.06904`) nhưng làm độ trễ tăng gần gấp đôi lên `23.27145 s/ảnh`.
- **`s10_e5` vượt `s50_e1` về chất lượng:** `marigold_s10_e5` (`AbsRel=0.06991, RMSE=0.27410 m`) tốt hơn `marigold_s50_e1` (`0.07153 / 0.28385 m`), cho thấy việc tổng hợp nhiều mẫu nhiễu khởi tạo giúp khử nhiễu ngẫu nhiên hiệu quả hơn việc kéo dài số bước trên một mẫu đơn lẻ.
- **Lựa chọn thực tế:** Nếu ưu tiên tốc độ, **`s4_e1`** (`1.21 s`, `δ1=0.918`) hoặc **`s10_e1`** (`2.14 s`, `δ1=0.925`) tối ưu nhất về đánh đổi chất lượng/thời gian; **`s10_e5`** là điểm dừng hợp lý khi ưu tiên độ chính xác.

### 4.3. So sánh giữa NYU (`654`) và KITTI (`652`)
- `AbsRel` tăng từ `0.06959` (NYU) lên `0.11363` (KITTI) và `δ1` giảm từ `0.93955` xuống `0.87137`. Điều này phản ánh độ khó lớn hơn của môi trường ngoài trời: phạm vi độ sâu lớn gấp 8 lần (`80 m` so với `10 m`), nhiều vật thể ở xa và phân bố LiDAR thưa.
- **Không so sánh trực tiếp RMSE giữa NYU (`0.28285 m`) và KITTI (`3.67285 m`):** Vì RMSE mang đơn vị mét tuyệt đối và bình phương sai số, giá trị RMSE tự nhiên tăng tỉ lệ theo khoảng cách cực đại của cảnh.
- **Tốc độ & VRAM trên KITTI:** Ảnh KITTI (`~1242×375`) khi co cạnh dài về `processing_resolution=768` có số pixel xử lý nhỏ hơn NYU (`768×576`), nên thời gian suy luận giảm gần một nửa (`6.09 s` so với `12.05 s`). Peak VRAM trên KITTI (`5.37 GB`) cao hơn NYU (`3.44 GB`) do ảnh gốc trước khi resize và quá trình xử lý ảnh rộng cấp phát thêm bộ nhớ tạm trên phiên chạy KITTI.

### 4.4. Vị trí của Marigold trong nhóm mô hình
- **Trên NYU (`654` ảnh):** `Marigold (s10_e5)` đạt `AbsRel=0.06959, δ1=0.93955`, vượt trội so với `Pix2Pix-256` (`0.21204 / 0.68724`) và `DepthFM` (`0.09856 / 0.90140`), đồng thời có `RMSE` (`0.28285 m`) thấp hơn `Lotus-G` (`0.31131 m`) và `Depth Anything V2 Base` (`0.28617 m`), chỉ xếp sau `Lotus-D` (`0.27098 m`). Tuy nhiên, về `AbsRel` và `δ1`, Marigold đứng sau `Depth Anything V2 Base`, `Lotus-G` và `Lotus-D`.
- **Trên KITTI (`652` ảnh):** Marigold (`AbsRel=0.11363, RMSE=3.67285 m, δ1=0.87137`) tiếp tục vượt xa `DepthFM` (`0.18302 / 4.10117 m / 0.69805`) và `Pix2Pix-256` (`0.44180 / 9.14426 m / 0.35181`), đồng thời có `RMSE` (`3.67285 m`) thấp hơn `Lotus-G` (`4.00559 m`) và tiệm cận `Depth Anything V2 Base` (`3.60482 m`).
- **Tài nguyên & Tốc độ:** Marigold là mô hình **tiết kiệm VRAM nhất trong nhóm các mô hình tạo sinh/foundation** (`3.44 GB` trên NYU và `5.37 GB` trên KITTI ở `fp16`), thấp hơn rõ rệt so với `Lotus-G` (`6.59–6.98 GB`), `DepthFM` (`9.75–11.62 GB`), `Depth Anything V2` (`10.71–11.19 GB`) và `Lotus-D` (`11.42–11.81 GB`). Ngược lại, điểm yếu lớn nhất của Marigold là **tốc độ chậm** (`12.05 s/ảnh` NYU, `6.09 s/ảnh` KITTI ở `s10_e5`), chậm hơn `Lotus-G/D` khoảng `14–38` lần và chậm hơn `Depth Anything V2` khoảng `23–174` lần.

---

## 5. Hạn chế của thực nghiệm

1. **Sử dụng ground truth để alignment:** Các chỉ số đánh giá phản ánh chất lượng khôi phục cấu trúc độ sâu tương đối sau hiệu chỉnh scale/shift, không phải khả năng dự đoán khoảng cách tuyệt đối theo mét.
2. **Khác biệt phương pháp alignment khi so sánh liên mô hình:** Marigold, Lotus-D và DepthFM dùng `depth alignment`, trong khi Lotus-G và Depth Anything V2 dùng `disparity alignment`.
3. **Khác biệt phần cứng đo hiệu năng:** Marigold đo trên **Tesla T4** (`fp16`), Pix2Pix đo trên **NVIDIA L4**; vì vậy chỉ số `Latency`/`FPS` và `Peak VRAM` mang tính tham chiếu theo từng cấu hình phần cứng.
4. **Chưa đánh giá độ lệch chuẩn:** Báo cáo mới ghi nhận giá trị trung bình trên toàn tập test/ablation, chưa tính độ lệch chuẩn theo từng ảnh.

---

## 6. Kết luận

- **Marigold (`v1.0`, `s10_e5`)** cho thấy khả năng tổng quát hóa zero-shot tốt trên cả NYU (`AbsRel=0.06959, δ1=0.93955`) và KITTI (`AbsRel=0.11363, δ1=0.87137`), vượt rõ rệt `Pix2Pix` và `DepthFM`, đồng thời tiêu thụ **VRAM rất thấp (`3.44–5.37 GB`)**.
- Nhược điểm lớn nhất là **độ trễ suy luận cao** do cơ chế khuếch tán đa bước kết hợp ensemble. Qua Ablation trên `nyu_ablation_100`, **`s4_e1` (`1.21 s`)** và **`s10_e1` (`2.14 s`)** là các cấu hình tối ưu cho bài toán cần tốc độ, còn **`s10_e5`** là cấu hình cân bằng hợp lý cho đánh giá chuẩn do tăng lên `s10_e10` hầu như không cải thiện thêm độ chính xác (`ΔAbsRel = 0.00087`) nhưng tốn thời gian gần gấp đôi.
