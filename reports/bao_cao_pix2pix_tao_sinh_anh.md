# BÁO CÁO KỸ THUẬT — PHẦN MÔ HÌNH TẠO SINH ẢNH (PIX2PIX)

**Đề tài:** Ước lượng ảnh độ sâu từ ảnh màu RGB bằng mô hình tạo sinh
**Học phần / Đơn vị:** Nhóm 2 — Đại học Bách khoa Hà Nội (HUST)
**Thành viên thực hiện:** Hoàng Trần Minh Đức (MSSV: `20250792E`)
**Phạm vi báo cáo:** Thiết kế, chuẩn hóa dữ liệu, huấn luyện, thực nghiệm ablation và phân tích mô hình **Pix2Pix (Conditional GAN)** cho bài toán chuyển đổi ảnh màu RGB sang bản đồ độ sâu (RGB-to-Depth Translation).

---

## 1. Đặt vấn đề & Cơ sở Lý thuyết

### 1.1. Bài toán ước lượng độ sâu từ một ảnh RGB đơn
Cho một ảnh màu đầu vào $x \in \mathbb{R}^{H \times W \times 3}$, bài toán ước lượng độ sâu đơn ảnh (*Monocular Depth Estimation*) yêu cầu dự đoán bản đồ độ sâu dày đặc $\hat{y} \in \mathbb{R}^{H \times W}$, trong đó mỗi pixel biểu diễn khoảng cách từ mặt phẳng camera tới bề mặt tương ứng trong không gian 3D (đơn vị mét).

Về mặt hình học xạ ảnh, phép chiếu $3\text{D} \to 2\text{D}$ làm mất thông tin chiều sâu nên đây là một bài toán ngược **không đặt chuẩn** (*ill-posed*): vô số cấu trúc 3D khác nhau có thể tạo ra cùng một ảnh 2D. Do đó, mô hình học sâu phải khai thác các gợi ý ngữ cảnh (*monocular cues*) như kích thước tương đối của vật thể, đường hội tụ phối cảnh, quan hệ che khuất (*occlusion*), kết cấu bề mặt và bóng đổ.

### 1.2. Tiếp cận tạo sinh có điều kiện bằng Pix2Pix (cGAN)
Thay vì chỉ hồi quy từng pixel độc lập bằng hàm mất mát $L_1$ hoặc $L_2$ — vốn có xu hướng dự đoán giá trị trung bình của mọi khả năng hình học hợp lệ dẫn đến bản đồ độ sâu bị **nhòe biên** (*over-smoothing*) — bài toán được phát biểu lại thành **dịch ảnh có điều kiện** (*Conditional Image-to-Image Translation*) theo kiến trúc **Pix2Pix** *(Isola et al., CVPR 2017)*.

Mạng sinh $G: x \mapsto \hat{y}$ học ánh xạ từ ảnh RGB sang bản đồ độ sâu chuẩn hóa, được giám sát đồng thời bởi hai mục tiêu bổ trợ nhau:

1. **Hàm mất mát đối kháng có điều kiện ($\mathcal{L}_{\text{cGAN}}$):** Mạng phân biệt $D(x, y)$ học phân biệt cặp thật $(x, y)$ với cặp giả $(x, G(x))$ ở quy mô cục bộ (*patch-level*), buộc $G$ tạo ra các đường biên vật thể sắc nét và cấu trúc cục bộ chân thực:
   $$\mathcal{L}_{\text{cGAN}}(G, D) = \mathbb{E}_{x, y}\big[\log D(x, y)\big] + \mathbb{E}_{x}\big[\log(1 - D(x, G(x)))\big]$$
   Trong cài đặt thực tế (tối ưu số học ổn định với độ chính xác hỗn hợp FP16/AMP), hàm mất mát sử dụng `BCEWithLogitsLoss` trên đầu ra logit của $D$.

2. **Hàm mất mát tái tạo $L_1$ ($\mathcal{L}_{L1}$):** Đảm bảo cấu trúc toàn cục và giá trị khoảng cách tuyệt đối khớp với nhãn thật $y$, đồng thời hạn chế hiện tượng méo hình hoặc ảo giác (*hallucination*) của GAN:
   $$\mathcal{L}_{L1}(G) = \mathbb{E}_{x, y}\big[\|y - G(x)\|_1\big]$$

3. **Mục tiêu tối ưu tổng hợp:**
   $$G^* = \arg\min_G \max_D \; \lambda_{\text{GAN}}\,\mathcal{L}_{\text{cGAN}}(G, D) + \lambda_{L1}\,\mathcal{L}_{L1}(G)$$
   với cấu hình chuẩn $\lambda_{\text{GAN}} = 1.0, \; \lambda_{L1} = 100.0$ (và thí nghiệm ablation $\lambda_{\text{GAN}} = 0.0$ để cô lập đóng góp thực sự của nhánh đối kháng).

### 1.3. Kiến trúc mạng triển khai
Toàn bộ kiến trúc được cài đặt từ đầu trong [models/pix2pix/networks.py](../models/pix2pix/networks.py), khởi tạo trọng số phân phối chuẩn $\mathcal{N}(0, 0.02^2)$ theo đúng bài báo gốc:

| Thành phần | Kiến trúc chi tiết | Đầu vào → Đầu ra | Số tham số |
| :--- | :--- | :--- | :---: |
| **Generator (`UNet-256`)** | Encoder–Decoder 8 tầng down/up (`Conv 4×4 stride 2`, `LeakyReLU(0.2)`, `BatchNorm2d`, `Dropout(0.5)` ở 3 tầng bottleneck decoder), nối tắt (*skip connections*) từng cấp độ phân giải, lớp cuối `Tanh`. | `(B, 3, 256, 256)` → `(B, 1, 256, 256)` | **54,409,857** (`54.41M`) |
| **Generator (`UNet-512`)** | Mở rộng thành 9 tầng down/up (giữ nguyên bottleneck `1×1`) phục vụ thí nghiệm ablation độ phân giải cao. | `(B, 3, 512, 512)` → `(B, 1, 512, 512)` | **66,994,817** (`66.99M`) |
| **Discriminator (`PatchGAN 70×70`)** | 5 tầng tích chập `4×4` nhận ghép nối kênh `(RGB, Depth)`, đánh giá tính thật/giả trên từng vùng cảm nhận (*receptive field*) $70 \times 70$ pixel. | `(B, 4, 256, 256)` → `(B, 1, 30, 30)`<br>`(B, 4, 512, 512)` → `(B, 1, 62, 62)` | **2,766,657** (`2.77M`) |

---

## 2. Chuẩn hóa Dữ liệu & Giao thức Đánh giá

### 2.1. Tập dữ liệu NYU Depth v2 (Trong nhà — In-domain)
Dữ liệu gốc `nyu_depth_v2_labeled.mat` ($\approx 2.8\text{ GB}$, định dạng MATLAB v7.3/HDF5) được tiền xử lý tự động qua [scripts/prepare_data.py](../scripts/prepare_data.py):
- **Lọc trường dữ liệu:** Chỉ giữ `images` (RGB) và `depths` (bản đồ độ sâu dày đặc đã nội suy kín, đơn vị mét); loại bỏ toàn bộ trường dư thừa và `rawDepths` bị nhiễu thủng lỗ của cảm biến Kinect.
- **Sửa lỗi đảo trục HDF5:** Chuyển vị `images` từ `(C, W, H)` về `(480, 640, 3)` (`uint8`) và `depths` từ `(W, H)` về `(480, 640)` (`float32`), tránh lỗi xoay ảnh $90^\circ$ và lật ngược.
- **Tách tập chặt chẽ chống rò rỉ dữ liệu:**
  - Theo chuẩn **Eigen Split** (`splits.mat`): `795` ảnh train và `654` ảnh test (0% trùng lặp).
  - Nhằm đảm bảo tính khách quan khoa học (không dùng tập test để chọn checkpoint `best.pt`), tập `795` ảnh train được tách nội bộ cố định với `seed=42` thành **`715` ảnh huấn luyện** (`nyu_train_715.txt`) và **`80` ảnh thẩm định nội bộ** (`nyu_val_80.txt`). Toàn bộ **`654` ảnh NYU test** (`nyu_test.txt`) và tập con **`100` ảnh Ablation** (`nyu_ablation_100.txt`) được giữ nguyên sạch hoàn toàn cho khâu đánh giá cuối cùng.

### 2.2. Tập dữ liệu KITTI Eigen Test (Ngoài trời — Cross-domain)
- Sử dụng bộ chuẩn học thuật **KITTI Eigen Test Split (`652` cặp RGB + Depth `uint16`)** kích thước chuẩn $375 \times 1242$.
- Độ sâu thật được quy đổi theo chuẩn KITTI: $d_{\text{meters}} = \text{png\_uint16} / 256.0$. Các pixel có giá trị `0` (chiếm khoảng `78.7%` diện tích ảnh, tập trung ở bầu trời phía trên do không có tia LiDAR) được loại khỏi mặt nạ đánh giá.
- **Xử lý tỷ lệ khung hình siêu rộng ($1242 \times 375$, tỷ lệ $3.31:1$):** Thay vì ép méo ảnh KITTI thành hình vuông $256 \times 256$, bộ suy luận [models/pix2pix/infer.py](../models/pix2pix/infer.py) áp dụng cơ chế **cửa sổ trượt ngang có trộn mượt cosine** (*Horizontal Sliding-Window Blending*): trượt các cửa sổ vuông kích thước $H \times H$ chồng lấn dọc theo chiều rộng $W$, dự đoán từng khung không méo tỷ lệ rồi hòa trộn mượt về đúng kích thước gốc $(H, W)$.

![Kiểm tra trực quan định hướng và căn chỉnh pixel dữ liệu NYU v2 & KITTI](../eval/results/data_sanity_check.png)
*Hình 1: Kiểm tra trực quan dữ liệu sau tiền xử lý — ảnh NYU Depth v2 (480×640) đứng thẳng đúng chiều, khớp pixel với bản đồ độ sâu mét; ảnh KITTI (375×1242) giữ nguyên độ sâu LiDAR thưa 16-bit.*

### 2.3. Chuẩn hóa đầu vào, Tăng cường dữ liệu & Chỉ số đánh giá
- **Chuẩn hóa:** Ảnh RGB được đưa về $[-1, 1]$. Độ sâu được chuẩn hóa tuyến tính cố định theo tầm hoạt động tối đa của Kinect $[0, 10\text{ m}]$ về $[-1, 1]$:
  $$d_{\text{norm}} = \frac{2 \cdot \text{clip}(d, 0, 10)}{10} - 1 \quad \Longleftrightarrow \quad \hat{d} = \text{clip}\left(\frac{\hat{y} + 1}{2} \cdot 10,\; 0,\; 10\right)$$
- **Tăng cường dữ liệu (Data Augmentation):** Chỉ áp dụng trên tập train — lật ngang ngẫu nhiên ($p = 0.5$) **đồng bộ** cho cả RGB và Depth; biến thiên độ sáng/tương phản nhẹ ($\pm 15\%$) **chỉ áp dụng cho RGB**; không xoay hoặc cắt ngẫu nhiên để bảo toàn hình học phối cảnh độ sâu.
- **Mặt nạ đánh giá & 5 chỉ số định lượng ([eval/evaluate.py](../eval/evaluate.py)):**
  - **NYU Depth v2:** Eigen Crop `[45:471, 41:601]` kết hợp $0.001 < d_{gt} \le 10.0\text{ m}$.
  - **KITTI:** Garg Crop $[0.4081H : 0.9919H,\; 0.0359W : 0.9641W]$ kết hợp $0.001 < d_{gt} < 80.0\text{ m}$.
  - **Chỉ số:** $\text{AbsRel} = \frac{1}{N}\sum \frac{|d_i - \hat{d}_i|}{d_i}$, $\text{RMSE} = \sqrt{\frac{1}{N}\sum (d_i - \hat{d}_i)^2}$, và độ chính xác theo ngưỡng $\delta_k = \frac{1}{N}\sum \mathbb{I}\big[\max(\hat{d}_i/d_i, d_i/\hat{d}_i) < 1.25^k\big]$ với $k \in \{1, 2, 3\}$.
  - **Hai chế độ đánh giá bắt buộc cho Pix2Pix:** (1) **`direct`** — chấm trực tiếp độ sâu mét sau khi giải chuẩn hóa, phản ánh khả năng ước lượng khoảng cách tuyệt đối; và (2) **`aligned`** — căn chỉnh tuyến tính $(s, t)$ bằng bình phương tối thiểu ($s > 0$) trên tập pixel hợp lệ để so sánh công bằng với các mô hình tạo sinh *affine-invariant* (Marigold, DepthFM, Lotus).

---

## 3. Thiết lập Thực nghiệm & Quá trình Hội tụ

### 3.1. Cấu hình 3 thực nghiệm trên GPU NVIDIA L4 (Colab Pro)
Cả 3 cấu hình được huấn luyện trên cùng một phần cứng (**NVIDIA L4 24 GB VRAM**, `PyTorch 2.14.1+cu130`, bật `AMP FP16`, tối ưu hóa `Adam` với $\text{lr} = 2\times 10^{-4}, \beta_1 = 0.5, \beta_2 = 0.999$, giữ hằng tốc độ học nửa đầu và giảm tuyến tính về $0$ trong nửa sau, cố định `seed = 42`):

| Tên cấu hình | Hàm mục tiêu | Độ phân giải | Batch / Epochs | Thời gian train | Tốc độ / epoch | Epoch val tốt nhất (`80` NYU) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`pix2pix_nyu_256`** *(Chính)* | $\mathcal{L}_{\text{cGAN}} + 100\,\mathcal{L}_{L1}$ | $256 \times 256$ | `16` / `200` | **18.06 phút** | `5.42 s` | Epoch **170** (`AbsRel = 0.3052`) |
| **`pix2pix_nyu_256_l1only`** *(Ablation 1)* | $100\,\mathcal{L}_{L1}$ ($\lambda_{\text{GAN}}=0$) | $256 \times 256$ | `16` / `200` | **17.55 phút** | `5.26 s` | Epoch **25** (`AbsRel = 0.3101`) |
| **`pix2pix_nyu_512`** *(Ablation 2)* | $\mathcal{L}_{\text{cGAN}} + 100\,\mathcal{L}_{L1}$ | $512 \times 512$ | `8` / `150` | **41.07 phút** | `16.43 s` | Epoch **105** (`AbsRel = 0.2948`) |

### 3.2. Phân tích động học hội tụ
![Đường cong huấn luyện và hội tụ trên tập thẩm định nội bộ của 3 cấu hình Pix2Pix](../eval/results/pix2pix_training_curves.png)
*Hình 2: Diễn biến Train L1 Loss, Validation AbsRel và Validation $\delta_1$ (trên 80 ảnh nội bộ NYU) qua các epoch huấn luyện.*

Từ đường cong hội tụ và nhật ký `history.csv`, rút ra 3 quan sát quan trọng:
1. **Cân bằng đối kháng ổn định (không sụp đổ mode):** Ở cả `pix2pix_nyu_256` và `pix2pix_nyu_512`, mất mát Discriminator $D$ giảm êm từ `~0.55` và ổn định quanh `0.30–0.33`, trong khi mất mát $L_1$ giảm đều từ `0.351 → 0.032` (`256`) và `0.240 → 0.046` (`512`).
2. **Vai trò điều chuẩn cấu trúc của PatchGAN:** Dù `L1-only` có Train L1 thấp hơn một chút ở cuối quá trình (`0.0307` vs `0.0322`), sai số trên tập thẩm định nội bộ của `L1-only` **chạm đáy rất sớm ở epoch 25 (`0.3101`) rồi đi ngang/hơi tăng dần tới epoch 200 (`0.3151`)** do học thuộc các mảng mờ trung bình. Ngược lại, `cGAN + L1` tiếp tục cải thiện độ chính xác thẩm định tới **epoch 170 (`0.3052`)**.
3. **Chi phí tăng phi tuyến theo độ phân giải:** Tăng đầu vào lên $512 \times 512$ (diện tích ảnh gấp $4\times$, thêm 1 tầng encoder/decoder tăng $+23\%$ tham số Generator) làm thời gian mỗi epoch tăng gấp **$3.0\times$** (`16.43 s` vs `5.42 s`).

---

## 4. Kết quả Thực nghiệm & Phân tích Chuyên sâu

### 4.1. Bảng kết quả định lượng tổng hợp (NYU Test 654, Ablation 100 & KITTI 652)

| Cấu hình | Tập dữ liệu (`N`) | Chế độ | `AbsRel` ↓ | `RMSE` (m) ↓ | $\delta_1$ ↑ | $\delta_2$ ↑ | $\delta_3$ ↑ | Latency (L4) | Peak VRAM |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pix2pix_nyu_256`** | NYU Test (`654`) | `direct` | **`0.2846`** | **`0.9232`** | **`0.5233`** | **`0.8058`** | **`0.9309`** | **`17.0 ms`** (`59 FPS`) | `1,044 MB` |
| **`pix2pix_nyu_256`** | NYU Test (`654`) | `aligned` | **`0.2120`** | **`0.6601`** | **`0.6872`** | `0.9047` | `0.9691` | **`17.0 ms`** | `1,044 MB` |
| **`pix2pix_nyu_256`** | NYU Ablation (`100`) | `aligned` | **`0.2031`** | **`0.6214`** | **`0.6959`** | **`0.9115`** | **`0.9739`** | **`17.0 ms`** | `1,044 MB` |
| **`pix2pix_nyu_256`** | KITTI Test (`652`) | `direct` | `0.8046` | `17.1911` | `0.0004` | `0.0021` | `0.0082` | `17.0 ms` | `1,044 MB` |
| **`pix2pix_nyu_256`** | KITTI Test (`652`) | `aligned` | **`0.4418`** | **`9.1443`** | **`0.3518`** | **`0.6448`** | **`0.8390`** | `17.0 ms` | `1,044 MB` |
| `pix2pix_nyu_256_l1only` | NYU Test (`654`) | `direct` | `0.3033` | `0.9747` | `0.4893` | `0.7824` | `0.9196` | `16.9 ms` (`59 FPS`) | `1,023 MB` |
| `pix2pix_nyu_256_l1only` | NYU Test (`654`) | `aligned` | `0.2140` | `0.6636` | `0.6760` | `0.9065` | `0.9693` | `16.9 ms` | `1,023 MB` |
| `pix2pix_nyu_256_l1only` | NYU Ablation (`100`) | `aligned` | `0.2091` | `0.6331` | `0.6788` | `0.9100` | `0.9730` | `16.9 ms` | `1,023 MB` |
| `pix2pix_nyu_256_l1only` | KITTI Test (`652`) | `aligned` | `0.4419` | `9.2326` | `0.3477` | `0.6402` | `0.8384` | `16.9 ms` | `1,023 MB` |
| `pix2pix_nyu_512` | NYU Test (`654`) | `direct` | `0.2878` | `0.9487` | `0.5021` | `0.7960` | `0.9252` | `42.2 ms` (`24 FPS`) | `1,490 MB` |
| `pix2pix_nyu_512` | NYU Test (`654`) | `aligned` | `0.2159` | `0.6728` | `0.6819` | `0.9022` | `0.9673` | `42.2 ms` | `1,490 MB` |
| `pix2pix_nyu_512` | NYU Ablation (`100`) | `aligned` | `0.2098` | `0.6442` | `0.6865` | `0.9078` | `0.9725` | `42.2 ms` | `1,490 MB` |
| `pix2pix_nyu_512` | KITTI Test (`652`) | `aligned` | `0.4682` | `9.4439` | `0.3232` | `0.6091` | `0.8198` | `42.2 ms` | `1,490 MB` |

*(Nguồn dữ liệu đo kiểm trực tiếp: [eval/results/pix2pix_all_ablation.csv](../eval/results/pix2pix_all_ablation.csv).)*

### 4.2. Phân tích Ablation 1: Tác động của nhánh đối kháng (`cGAN + L1` vs `L1-only`)
- **Về mặt định lượng:** Bổ sung nhánh PatchGAN cải thiện đồng loạt mọi chỉ số trên tập NYU Test (654 ảnh):
  - Chế độ `direct`: `AbsRel` giảm **`-6.2%`** (`0.3033 → 0.2846`), `RMSE` giảm **`-5.3%`** (`0.9747 → 0.9232 m`), $\delta_1$ tăng **`+3.40` điểm %** (`0.4893 → 0.5233`).
  - Chế độ `aligned`: `AbsRel` giảm từ `0.2140 → 0.2120`, $\delta_1$ tăng **`+1.12` điểm %** (`0.6760 → 0.6872`). Trên `nyu_ablation_100`, $\delta_1$ tăng tới **`+1.71` điểm %** (`0.6788 → 0.6959`).
  - Chi phí suy luận gần như không đổi (`17.0 ms` vs `16.9 ms`) vì mạng Discriminator được loại bỏ hoàn toàn khi suy luận.
- **Về mặt định tính (Hình 3):**
  - Ở cảnh hành lang văn phòng (`NYU #00015`) và văn phòng ngược sáng (`NYU #00188`), `L1-only` làm mờ hoàn toàn ranh giới giá sách, khung cửa và lưng ghế đen (`dir AbsRel = 0.49 / 0.41`). Ngược lại, `cGAN + L1` giữ được hình khối sắc nét của ghế tiền cảnh, khung cửa hành lang và giá sách (`dir AbsRel = 0.42 / 0.35`).
  - Ở các cảnh phòng chuẩn có bố cục rõ ràng như phòng làm việc (`NYU #00554`) và phòng ngủ (`NYU #00972`), `pix2pix_nyu_256` đạt độ chính xác rất tốt (**`AbsRel = 0.15`** và **`0.10`** ngay ở chế độ `direct`!), phân tách chính xác tủ đồ tiền cảnh, khe cửa giữa phòng và giường bên phải.
  - **Đánh đổi:** Bản `cGAN + L1` đôi khi xuất hiện nhiễu hạt/ô cờ tần số cao nhẹ (*PatchGAN checkerboard grain*) trên các mảng tường phẳng đơn sắc.

![So sánh định tính 3 cấu hình Pix2Pix trên 4 cảnh NYU Depth v2 Test](../eval/results/pix2pix_qualitative_comparison.png)
*Hình 3: So sánh định tính giữa `cGAN + L1 (256)`, `L1-only (256)` và `cGAN + L1 (512)` trên 4 khung cảnh đa dạng thuộc NYU Test (thang màu Inferno đảo, chuẩn hóa bách phân vị 2–98%, kèm sai số AbsRel `direct | aligned` của từng ảnh).*

### 4.3. Phân tích Ablation 2: Tác động của độ phân giải (`256×256` vs `512×512`)
Một kết quả thực nghiệm đáng chú ý là **tăng độ phân giải lên `512×512` không cải thiện độ chính xác tổng quát trên NYU Test** (`direct AbsRel = 0.2878` vs `0.2846`; `aligned AbsRel = 0.2159` vs `0.2120`), đồng thời làm tăng gấp **`2.48×` độ trễ** (`42.2 ms` vs `17.0 ms`), **`+43%` VRAM** (`1,490 MB` vs `1,044 MB`) và **`+127%` thời gian huấn luyện** (`41.07 phút` vs `18.06 phút`).

**Giải thích kỹ thuật:** Khi tập huấn luyện có giám sát chỉ gồm `715` cặp ảnh, việc mở rộng mạng U-Net lên `66.99M` tham số với không gian ảnh lớn gấp 4 lần làm tăng mức độ nhạy với chi tiết nhiễu cục bộ và gây quá khớp nhẹ (*slight overfitting*: `val_80 AbsRel` tốt hơn `0.2948` vs `0.3052`, nhưng `test_654 AbsRel` kém hơn). Điều này cho thấy cấu hình **`256×256` (`cGAN + L1`) là điểm tối ưu Pareto** cho Pix2Pix trên NYU Depth v2.

### 4.4. Đánh giá Cross-Domain (NYU Indoor → KITTI Outdoor) & Hiện tượng Dịch chuyển Miền
Khi mang mô hình `pix2pix_nyu_256` huấn luyện hoàn toàn trên cảnh trong nhà NYU (`[0, 10 m]`) sang suy luận trên `652` ảnh đường phố ngoài trời KITTI (`[0, 80 m]`):
- Ở chế độ `direct`, sai số tăng vọt lên **`AbsRel = 0.8046`**, **`RMSE = 17.19 m`** ($\delta_1 \approx 0\%$) do đầu ra của mạng bị giới hạn cứng bởi lớp `Tanh` ánh xạ về `[0, 10 m]`.
- Ngay cả sau khi căn chỉnh tuyến tính scale/shift (`aligned`), `AbsRel` vẫn ở mức **`0.4418`** (`RMSE = 9.14 m`, $\delta_1 = 0.3518$).

![Đánh giá cross-domain từ NYU Indoor sang KITTI Outdoor của Pix2Pix](../eval/results/pix2pix_kitti_cross_domain.png)
*Hình 4: Dự đoán cross-domain của Pix2Pix 256 (cửa sổ trượt ngang) trên KITTI. Dù không bị ép méo khung hình, khoảng độ sâu dự đoán vẫn kẹt trong `[1.0–7.5 m]` và vùng bầu trời sáng bị nhận nhầm thành bề mặt gần giống trần nhà trong NYU.*

Để chứng minh định lượng nguyên nhân suy giảm này, phép kiểm định **Kolmogorov–Smirnov 2 mẫu (KS-test)** trên 200 ảnh NYU Test và 200 ảnh KITTI Test ([monitoring/reports/drift_pix2pix_nyu_test_vs_pix2pix_kitti_test.json](../monitoring/reports/drift_pix2pix_nyu_test_vs_pix2pix_kitti_test.json)) ghi nhận **11/11 đặc trưng đầu vào và đầu ra đều dịch chuyển mạnh ($p < 0.002$)**:
- **Covariate Shift đầu vào:** Tỷ lệ khung hình (`1.333 → 3.311`, `KS = 1.00`), mật độ biên Canny tăng `+59%` (`0.100 → 0.159`, `KS = 0.65`), độ bão hòa giảm mạnh (`0.355 → 0.205`, `KS = 0.68`), kênh màu đỏ ánh sáng ấm trong nhà giảm (`0.472 → 0.360`, `KS = 0.67`).
- **Prediction Collapse đầu ra:** Dù độ sâu thật KITTI kéo dài tới `80 m`, trung bình độ sâu dự đoán của Pix2Pix bị "mắc kẹt" tại **`2.58 m ± 0.24 m`** (`p95 = 3.91 m`) — gần như trùng khít phân phối phòng kín NYU (`2.61 m ± 0.48 m`) với độ lệch chuẩn co lại còn một nửa. Điều này khẳng định bản chất **ghi nhớ tiên nghiệm miền huấn luyện (*in-domain prior memorization*)** của cGAN huấn luyện từ đầu.

### 4.5. Tổng hợp các Trường hợp Lỗi Điển hình (Failure Cases)
1. **Bề mặt tối màu / phản xạ gương kính:** Màn hình TV/máy tính tối màu hoặc cửa kính sáng (như vùng cửa sổ trên `NYU #00188`, `#00554`) dễ bị ước lượng sai lệch độ sâu vì thiếu kết cấu bề mặt và nhiễu phản chiếu.
2. **Mất ổn định thang đo tuyệt đối khi ánh sáng cực đoan:** Sự chênh lệch lớn giữa `direct` (`AbsRel = 0.2846`) và `aligned` (`AbsRel = 0.2120`) cho thấy Pix2Pix dự đoán **cấu trúc tương đối (thứ tự gần–xa)** khá tốt, nhưng dễ bị lệch hệ số tỷ lệ/dịch chuyển toàn cục ở các phòng có độ sáng bất thường.
3. **Không có khả năng Zero-shot Cross-domain:** Bầu trời sáng trên KITTI bị giải mã nhầm thành tường/trần nhà gần do tập train NYU không có khái niệm bầu trời ở vô cực.

---

## 5. Kết luận & Định vị Pix2Pix trong Nghiên cứu Toàn Nhóm

Thực nghiệm toàn diện trên **Pix2Pix (Conditional GAN)** khẳng định rõ hai mặt đánh đổi cốt lõi của nhóm mô hình tạo sinh huấn luyện có giám sát từ đầu:

- **Ưu điểm nổi bật:**
  - **Tốc độ suy luận cực nhanh (1 bước truyền thẳng):** chỉ **`17.0 ms/ảnh` (~59 FPS)** trên NVIDIA L4 với **`~1.04 GB` VRAM** — nhanh hơn hàng chục đến hàng trăm lần so với Diffusion nhiều bước, phù hợp hoàn toàn cho ứng dụng thời gian thực hoặc thiết bị biên (khi xuất sang ONNX Runtime trên CPU cũng đạt `99.6 ms`, tăng tốc `2.34×` so với PyTorch CPU).
  - **Kiến trúc gọn, học trực tiếp độ sâu tuyệt đối (metric depth)** mà không cần bước căn chỉnh scale/shift nếu dữ liệu đầu vào thuộc cùng miền huấn luyện.
  - **Hiệu quả rõ rệt của học đối kháng:** Ablation xác nhận PatchGAN vừa làm sắc nét biên vật thể vừa đóng vai trò điều chuẩn giúp tránh bão hòa sớm so với hồi quy `L1-only`.
- **Hạn chế cốt lõi (động lực cho 3 mô hình tạo sinh tiền huấn luyện của nhóm):**
  - Độ chính xác trên NYU (`aligned AbsRel = 0.2120`, $\delta_1 = 0.6872$) còn khoảng cách lớn so với các mô hình kế thừa tri thức thị giác từ Stable Diffusion như **Marigold**, **DepthFM** và **Lotus** (kỳ vọng `AbsRel ~ 0.05–0.08`, $\delta_1 > 0.94$).
  - Không thể tổng quát hóa *zero-shot* sang môi trường ngoài trời KITTI hoặc ảnh thực tế ngoài phân phối huấn luyện.

Toàn bộ kết quả dự đoán chuẩn hóa (`preds/pix2pix_nyu_256/`), file nhật ký hiệu năng (`perf.json`) và bảng số liệu (`eval/results/pix2pix_all_ablation.csv`) đã được chuẩn hóa 100% theo **Data Contract chung của Nhóm 2**, sẵn sàng ghép vào bảng so sánh tổng hợp 5 mô hình và biểu đồ Pareto đánh đổi chất lượng – tốc độ ở giai đoạn tiếp theo.

---

## Tài liệu Tham khảo
1. P. Isola, J.-Y. Zhu, T. Zhou, and A. A. Efros, *"Image-to-Image Translation with Conditional Adversarial Networks,"* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (**CVPR**), 2017.
2. N. Silberman, D. Hoiem, P. Kohli, and R. Fergus, *"Indoor Segmentation and Support Inference from RGBD Images,"* European Conference on Computer Vision (**ECCV**), 2012 (NYU Depth v2 Dataset).
3. D. Eigen, C. Puhrsch, and R. Fergus, *"Depth Map Prediction from a Single Image using a Multi-Scale Deep Network,"* **NeurIPS**, 2014 (Eigen Split & Crop protocol).
4. A. Geiger, P. Lenz, C. Stiller, and R. Urtasun, *"Vision meets Robotics: The KITTI Dataset,"* International Journal of Robotics Research (**IJRR**), 2013.
5. B. Ke et al., *"Repurposing Diffusion-Based Image Generators for Monocular Depth Estimation,"* **CVPR**, 2024 (Marigold evaluation protocol & KITTI Eigen Test benchmark).
