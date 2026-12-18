# TÀI LIỆU CHUYÊN SÂU: LÝ THUYẾT, MÔ TẢ DỮ LIỆU, QUÁ TRÌNH & PHƯƠNG PHÁP TRIỂN KHAI

**Đề tài:** Ước lượng ảnh độ sâu từ ảnh màu RGB bằng mô hình tạo sinh
**Đơn vị:** Nhóm 2 — Đại học Bách khoa Hà Nội (HUST)
**Phần việc phụ trách:** Hoàng Trần Minh Đức (MSSV: `20250792E`) — Pipeline dữ liệu chung, Hệ thống đánh giá thống nhất, Mô hình Pix2Pix (cGAN) và Hạ tầng MLOps
**Kho mã nguồn:** https://github.com/minhducht239/depth_estimation_project

---

## CHƯƠNG 1. CƠ SỞ LÝ THUYẾT NỀN TẢNG

### 1.1. Bản chất toán học của bài toán Ước lượng Độ sâu Đơn ảnh (Monocular Depth Estimation)
Theo mô hình **camera lỗ kim (Pinhole Camera Model)**, một điểm 3D $P = (X, Y, Z)^T$ trong hệ tọa độ camera được chiếu lên mặt phẳng ảnh 2D tại tọa độ pixel $(u, v)$ theo phép biến đổi xạ ảnh:
$$u = f_x \frac{X}{Z} + c_x, \qquad v = f_y \frac{Y}{Z} + c_y$$
trong đó $(f_x, f_y)$ là tiêu cự và $(c_x, c_y)$ là tâm quang học của ảnh.

Khi chỉ có **một ảnh màu đơn** $x \in \mathbb{R}^{H \times W \times 3}$, phép chiếu ngược từ $(u, v)$ về $(X, Y, Z)$ mất hoàn toàn thông tin chiều sâu $Z$: mọi điểm nằm dọc theo cùng một tia chiếu $(kX, kY, kZ)$ với $k > 0$ đều rơi vào cùng một pixel $(u, v)$. Hệ quả là:
1. **Bài toán ngược đặt không chuẩn (*ill-posed inverse problem*):** Không tồn tại nghiệm hình học duy nhất từ một ảnh 2D.
2. **Bất định thang đo toàn cục (*Global Scale Ambiguity*):** Nếu không biết kích thước vật thể hoặc tiêu cự camera, rất khó phân biệt một vật nhỏ ở gần với một vật lớn ở xa.
3. **Cơ chế học của mạng sâu:** Mô hình phải học phân bố xác suất có điều kiện $P(y \mid x)$ bằng cách khai thác đồng thời các **dấu hiệu đơn mắt (*monocular cues*)** như kích thước quen thuộc của đồ vật (bàn, ghế, cửa, ô tô), phối cảnh đường thẳng hội tụ, quan hệ che khuất (*occlusion*), độ dốc kết cấu (*texture gradient*), và ánh sáng/bóng đổ.

### 1.2. Lý thuyết Conditional GAN & Pix2Pix (Isola et al., CVPR 2017)

#### a) Từ GAN cổ điển tới Conditional GAN (cGAN)
- **GAN cổ điển (*Goodfellow et al., 2014*):** Học ánh xạ từ nhiễu ngẫu nhiên $z \sim p_z$ sang mẫu dữ liệu $\hat{y} = G(z)$ sao cho Discriminator $D$ không phân biệt được $\hat{y}$ với dữ liệu thật $y$.
- **Conditional GAN (*Mirza & Osindero, 2014*):** Cả mạng sinh $G$ và mạng phân biệt $D$ đều được **điều kiện hóa bởi ảnh đầu vào $x$** (ở đây là ảnh màu RGB). Trò chơi minimax trở thành:
  $$\mathcal{L}_{\text{cGAN}}(G, D) = \mathbb{E}_{x, y}\big[\log D(x, y)\big] + \mathbb{E}_{x, z}\big[\log\big(1 - D(x, G(x, z))\big)\big]$$
  Vì $D$ nhận đầu vào là **cặp ghép $(x, y)$ hoặc $(x, \hat{y})$**, mạng phân biệt không chỉ kiểm tra bản đồ độ sâu có "giống thật" hay không, mà còn kiểm tra **độ sâu sinh ra có khớp với cấu trúc cảnh RGB $x$ hay không**.

#### b) Tại sao kết hợp $\mathcal{L}_{\text{cGAN}}$ với $\mathcal{L}_{L1}$?
- Nếu chỉ tối ưu hàm mất mát tái tạo từng pixel $L_2$ hoặc $L_1$:
  $$\mathcal{L}_{L1}(G) = \mathbb{E}_{x, y}\big[\|y - G(x)\|_1\big]$$
  mô hình có xu hướng xuất giá trị trung bình ($L_2$) hoặc trung vị ($L_1$) của mọi cấu trúc độ sâu khả dĩ → đảm bảo đúng **tần số thấp** (bố cục phòng, khoảng cách tổng thể) nhưng làm **nhòe biên vật thể** (*over-smoothing*).
- Ngược lại, $\mathcal{L}_{\text{cGAN}}$ đóng vai trò một **hàm mất mát có cấu trúc học được** ở **tần số cao**, phạt nặng các vùng mờ và ép $G$ sinh ra biên sắc nét.
- **Mục tiêu tổng hợp của Pix2Pix:**
  $$G^* = \arg\min_G \max_D \; \lambda_{\text{GAN}}\,\mathcal{L}_{\text{cGAN}}(G, D) + \lambda_{L1}\,\mathcal{L}_{L1}(G)$$
  với $\lambda_{\text{GAN}} = 1.0, \; \lambda_{L1} = 100.0$ (chọn $L_1$ thay vì $L_2$ vì $L_1$ ít gây nhòe hơn và bền vững hơn với ngoại lai).
- Trong thực tế, Pix2Pix không ghép vector nhiễu $z$ tường minh vào đầu vào (vì mạng thường học cách bỏ qua $z$), mà đưa tính ngẫu nhiên qua các lớp **Dropout (`p = 0.5`)** ở các tầng bottleneck của decoder.

### 1.3. Lý thuyết Kiến trúc U-Net & PatchGAN $70 \times 70$

#### a) U-Net Generator với Skip Connections
Trong kiến trúc Encoder–Decoder cổ điển, toàn bộ thông tin ảnh phải đi qua nút thắt cổ chai (*bottleneck*) kích thước $1 \times 1$, làm mất mạnh thông tin vị trí biên độ phân giải cao. Bài toán RGB → Depth có tính chất **căn chỉnh không gian 1-1** (cạnh bàn/khung cửa ở RGB trùng chính xác tọa độ với đường nhảy bậc độ sâu ở Depth). Kiến trúc **U-Net** giải quyết bằng các **kết nối tắt (*skip connections*)** nối trực tiếp tensor đầu ra tầng encoder thứ $i$ với đầu vào tầng decoder thứ $n - i$ theo chiều kênh:
$$h_{\text{dec}}^{(n-i)} = \text{Concat}\!\left(h_{\text{enc}}^{(i)},\; \text{UpBlock}\big(h_{\text{dec}}^{(n-i-1)}\big)\right)$$
Nhờ đó, decoder vừa có ngữ cảnh toàn cục từ bottleneck (hiểu đây là phòng ngủ hay hành lang), vừa giữ được tọa độ biên sắc nét ở độ phân giải gốc.

#### b) PatchGAN $70 \times 70$ Discriminator & Công thức Trường cảm nhận (Receptive Field)
Thay vì phân loại thật/giả trên toàn bộ ảnh (tốn nhiều tham số, khó hội tụ), PatchGAN áp dụng mạng tích chập hoàn toàn (FCN) xuất ra một bản đồ đặc trưng 2D mà mỗi phần tử đánh giá một vùng ảnh kích thước $70 \times 70$ pixel (giả định độc lập Markov ngoài bán kính patch).

Với kiến trúc 5 lớp `Conv2d` (`kernel_size = 4`, `stride = [2, 2, 2, 1, 1]`), kích thước trường cảm nhận tính ngược từ lớp đầu ra $r_5 = 1$ theo công thức hồi quy $r_{l-1} = s_l \cdot r_l + (k_l - s_l)$:
- Lớp 5 ($k=4, s=1$): $r_4 = 1 \cdot 1 + (4 - 1) = 4$
- Lớp 4 ($k=4, s=1$): $r_3 = 1 \cdot 4 + (4 - 1) = 7$
- Lớp 3 ($k=4, s=2$): $r_2 = 2 \cdot 7 + (4 - 2) = 16$
- Lớp 2 ($k=4, s=2$): $r_1 = 2 \cdot 16 + (4 - 2) = 34$
- Lớp 1 ($k=4, s=2$): $r_0 = 2 \cdot 34 + (4 - 2) = \mathbf{70\text{ pixel}}$

→ Chính xác là **PatchGAN $70 \times 70$**, tạo lưới logit đầu ra kích thước `30 × 30` với ảnh `256 × 256` và `62 × 62` với ảnh `512 × 512`, chỉ tiêu tốn **`2.77M`** tham số.

### 1.4. Lý thuyết Đánh giá: Không gian Đầu ra, Căn chỉnh Scale/Shift & Metrics
Các mô hình ước lượng độ sâu thuộc 3 không gian đầu ra khác nhau:
1. **`metric_depth`** *(Pix2Pix)*: Dự đoán trực tiếp khoảng cách tuyệt đối theo mét.
2. **`depth`** *(Marigold, DepthFM, Lotus v1)*: Dự đoán độ sâu *affine-invariant* (gần nhỏ, xa lớn, vô định tỷ lệ $s$ và độ dịch $t$).
3. **`disparity`** *(Depth Anything V2, Lotus v2)*: Dự đoán nghịch đảo độ sâu $z \propto 1/d$ (gần lớn, xa nhỏ).

#### Nghiệm đóng Bình phương Tối thiểu (Closed-form OLS) cho Căn chỉnh Scale/Shift
Trên tập $N$ pixel hợp lệ $\mathcal{M}$ của mỗi ảnh, đặt $\hat{y}_i$ là giá trị dự đoán và $t_i$ là đích ($t_i = d_i$ cho không gian `depth`/`metric_depth`; $t_i = 1/d_i$ cho không gian `disparity`). Ta tìm $(s, b)$ tối thiểu hóa:
$$\min_{s, b} \sum_{i \in \mathcal{M}} (s\,\hat{y}_i + b - t_i)^2$$
Giải hệ phương trình chuẩn $\nabla_{s, b} = 0$ thu được nghiệm đóng:
$$\begin{bmatrix} \sum \hat{y}_i^2 & \sum \hat{y}_i \\ \sum \hat{y}_i & N \end{bmatrix} \begin{bmatrix} s \\ b \end{bmatrix} = \begin{bmatrix} \sum \hat{y}_i t_i \\ \sum t_i \end{bmatrix} \quad \Longrightarrow \quad s = \frac{N\sum \hat{y}_i t_i - (\sum \hat{y}_i)(\sum t_i)}{N\sum \hat{y}_i^2 - (\sum \hat{y}_i)^2}, \quad b = \bar{t} - s\bar{\hat{y}}$$
kèm ràng buộc vật lý **$s > 0$** (nếu $s \le 0$ hoặc định thức suy biến, kẹp $s = 10^{-6}$ để tuyệt đối không lật ngược chiều gần–xa). Sau đó kẹp độ sâu về miền hợp lệ $[d_{\min}, d_{\max}]$ (`[0.001, 10]` cho NYU; `[0.001, 80]` cho KITTI).

#### 5 chỉ số định lượng chuẩn học thuật (Eigen et al., NeurIPS 2014)
$$\text{AbsRel} = \frac{1}{N}\sum_{i=1}^{N} \frac{|d_i - \hat{d}_i|}{d_i}, \qquad \text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} (d_i - \hat{d}_i)^2}$$
$$\delta_k = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}\!\left[\max\!\left(\frac{\hat{d}_i}{d_i},\; \frac{d_i}{\hat{d}_i}\right) < 1.25^k\right], \qquad k \in \{1, 2, 3\}$$

### 1.5. Lý thuyết MLOps: Dịch chuyển Phân phối Dữ liệu & Kiểm định KS 2 mẫu
Trong hệ thống học máy thực tế, hiệu năng mô hình thường suy giảm khi phân phối dữ liệu vận hành $P_{\text{cur}}(X, Y)$ lệch khỏi phân phối huấn luyện $P_{\text{ref}}(X, Y)$:
- **Covariate Shift:** $P_{\text{cur}}(X) \neq P_{\text{ref}}(X)$ trong khi quy luật vật lý $P(Y \mid X)$ vẫn tương đồng (ví dụ chuyển từ ảnh phòng kín NYU sang ảnh đường phố KITTI).
- **Prediction Drift:** Phân phối đầu ra $P(\hat{Y})$ co cụm hoặc lệch bất thường khi gặp dữ liệu ngoài phân phối (*out-of-distribution*).

Để kiểm định định lượng mà **không cần giả định phân phối chuẩn (phi tham số)**, ta dùng **kiểm định Kolmogorov–Smirnov 2 mẫu (Two-sample KS test)** trên từng đặc trưng $f$:
$$D_{n, m} = \sup_{x} \big|F_{\text{ref}, n}(x) - F_{\text{cur}, m}(x)\big| \in [0, 1]$$
với $F_{\text{ref}, n}, F_{\text{cur}, m}$ là hàm phân phối tích lũy thực nghiệm (ECDF). Theo nguyên lý thực hành giám sát (*"Not all shifts are equal"*), một đặc trưng chỉ được đánh dấu `DRIFT` khi thỏa đồng thời **ý nghĩa thống kê** ($p < \alpha = 0.05$) **và độ lớn hiệu ứng thực tế** ($D_{n, m} \ge 0.15$) để tránh báo động giả khi cỡ mẫu lớn.

---

## CHƯƠNG 2. MÔ TẢ CHI TIẾT HAI BỘ DỮ LIỆU & THỐNG KÊ THỰC ĐO

Toàn bộ thống kê dưới đây được đo trực tiếp trên `1,449` ảnh **NYU Depth v2** và `652` ảnh **KITTI Eigen Test** đã giải nén tại thư mục `data/` của dự án.

### 2.1. Tập dữ liệu NYU Depth v2 (Khung cảnh trong nhà — In-domain)
- **Nguồn gốc & Cảm biến:** Thu thập bởi Silberman et al. (ECCV 2012) tại Đại học New York bằng cảm biến **Microsoft Kinect v1** (camera RGB kết hợp cảm biến độ sâu ánh sáng cấu trúc hồng ngoại, dải hoạt động tin cậy tối đa ~`10 m`).
- **Tệp gốc:** `nyu_depth_v2_labeled.mat` (`2,972,037,809` bytes $\approx 2.77\text{ GiB}$, định dạng MATLAB v7.3/HDF5) đi kèm tệp chia chuẩn `splits.mat` (`2,626` bytes).
- **Cấu trúc các trường trong tệp gốc & xử lý lọc trường:**
  - *Loại bỏ:* `labels`, `instances`, `names`, `scenes`, `rawRgbFilenames`, `accelData` (không dùng cho bài toán ước lượng độ sâu) và `rawDepths` (nhiễu thủng lỗ của Kinect).
  - *Giữ lại:* `images` (RGB `uint8`) và `depths` (bản đồ độ sâu dày đặc đã nội suy lấp lỗ bằng phương pháp Colorization của Levin et al., đơn vị mét `float32`).
- **Độ phân giải & cấu trúc lưu chuẩn hóa:** 100% ảnh có kích thước đồng nhất **`480 × 640`** (`H × W`, tỷ lệ `1.333:1`), lưu thành cặp `<id>.png` (RGB) + `<id>.npy` (`float32`, mét).
- **Phân chia tập theo Eigen Split + tách nội bộ chống rò rỉ dữ liệu:**

| Tập con (Split File) | Số ảnh ($N$) | Min (m) | Max (m) | Mean ± Std (m) | Median (m) | p95 (m) | Tỷ lệ pixel hợp lệ (Eigen Crop) | Vai trò trong thực nghiệm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`nyu_train_715.txt`** | `715` | `0.713` | `9.991` | `2.819 ± 0.838` | `2.753` | `4.447` | `100.00%` | Huấn luyện Pix2Pix |
| **`nyu_val_80.txt`** | `80` | `0.713` | `9.995` | `3.048 ± 0.983` | `2.926` | `5.054` | `100.00%` | Thẩm định nội bộ chọn `best.pt` (`seed=42`) |
| **`nyu_test.txt`** | `654` | `0.713` | `9.987` | `2.740 ± 0.768` | `2.660` | `4.408` | `100.00%` | Tập đánh giá chính chung toàn nhóm |
| **`nyu_ablation_100.txt`** | `100` | `0.713` | `9.977` | `2.695 ± 0.730` | `2.625` | `4.281` | `100.00%` | Tập cố định 100 ảnh cho Ablation (`seed=42`) |

> **Nhận xét thống kê:** Tập con `nyu_ablation_100` có trung bình (`2.695 m`), trung vị (`2.625 m`) và `p95` (`4.281 m`) lệch chưa tới `1.6%` so với toàn bộ `654` ảnh `nyu_test` (`2.740 m / 2.660 m / 4.408 m`), xác nhận tính đại diện rất cao.

### 2.2. Tập dữ liệu KITTI Eigen Test Split (Khung cảnh ngoài trời — Cross-domain)
- **Nguồn gốc & Cảm biến:** Geiger et al. (IJRR 2013), thu thập từ xe tự hành gắn camera stereo màu Point Grey Flea2 đồng bộ với máy quét laser 3D **Velodyne HDL-64E LiDAR** quét khoảng cách ngoài trời lên đến `80–120 m`.
- **Phạm vi lựa chọn:** Sử dụng gói benchmark học thuật chuẩn **KITTI Eigen Test Split** (`kitti_eigen_split_test.tar`, `677.9 MB` từ kho đánh giá chính thức của Marigold / ETH Zurich) thay vì tải bộ thô `~190 GB`. Trong file nén có `697` ảnh RGB Eigen-raw và **`652` ảnh có nhãn LiDAR chuẩn** → pipeline tự động ghép khớp chính xác **`652/652`** cặp RGB & Depth.
- **Định dạng lưu trữ 16-bit & Độ thưa cực cao:**
  - Ảnh depth lưu ở dạng PNG 16-bit không dấu (`uint16`) với quy ước $d_{\text{meters}} = \text{uint16} / 256.0$ (độ phân giải bước nhảy `3.9 mm`).
  - **Độ thưa LiDAR đo thực tế trên toàn bộ 652 ảnh:** Chỉ **`15.28%`** pixel trên toàn ảnh có điểm đo LiDAR hợp lệ (**`84.72%` pixel là giá trị `0` — khuyết dữ liệu**); ngay cả khi đã cắt xuống vùng **Garg Crop** (`[0.4081H:0.9919H, 0.0359W:0.9641W]`), tỷ lệ pixel hợp lệ cũng chỉ là **`26.79%`**.
- **Biến thể độ phân giải thực tế của 652 ảnh (do hiệu chỉnh camera theo từng ngày ghi hình):**
  - `375 × 1242`: `487` ảnh (`74.7%`)
  - `370 × 1226`: `71` ảnh (`10.9%`)
  - `376 × 1241`: `48` ảnh (`7.4%`)
  - `370 × 1224`: `23` ảnh (`3.5%`)
  - `374 × 1238`: `23` ảnh (`3.5%`)
  - *Hệ quả kỹ thuật:* Mọi mô hình suy luận và script `evaluate.py` **không được hardcode kích thước `(375, 1242)`**, mà phải nội suy đầu ra về đúng `(H, W)` riêng của từng ảnh và tính vùng Garg Crop theo tỷ lệ phần trăm của $(H, W)$.

### 2.3. Đối chiếu Trực tiếp Phân phối Hai Miền Dữ liệu (NYU vs KITTI)

| Thuộc tính | NYU Depth v2 (Test `654`) | KITTI Eigen Test (`652`) | Mức chênh lệch miền |
| :--- | :---: | :---: | :--- |
| **Môi trường & Cảm biến** | Trong nhà — Kinect v1 (hồng ngoại) | Ngoài trời — Velodyne 64-beam LiDAR | Khác hoàn toàn vật lý & ngữ cảnh |
| **Mật độ nhãn độ sâu** | Dày đặc (`100.00%` hợp lệ) | Rất thưa (`15.28%` toàn ảnh / `26.79%` Garg) | Chênh lệch mật độ `~6.5×` |
| **Dải khoảng cách thực tế** | `0.713 m – 9.987 m` | `2.012 m – 79.996 m` | Tầm đo xa hơn **`8×`** |
| **Độ sâu trung bình / `p95`** | `2.740 m` / `4.408 m` | `15.672 m` / `39.620 m` | Trung bình xa hơn **`5.7×`**, `p95` xa hơn **`9.0×`** |
| **Tỷ lệ khung hình ($W/H$)** | `1.333` (`4:3`) | `3.311` (~`10:3` siêu rộng) | Rộng hơn **`2.48×`** (`KS = 1.00`) |

---

## CHƯƠNG 3. QUÁ TRÌNH & PHƯƠNG PHÁP TRIỂN KHAI CHI TIẾT

### 3.1. Giai đoạn 1 — Tiền xử lý, Sửa trục HDF5 & Khóa Data Contract (`scripts/prepare_data.py`)
1. **Xử lý lỗi đảo trục HDF5:** MATLAB v7.3 lưu mảng theo cột (*column-major*), khi đọc bằng `h5py` trong Python (*row-major*) chiều mảng bị đảo ngược:
   ```python
   img = np.transpose(f["images"][idx], (2, 1, 0))   # (3, 640, 480) -> (480, 640, 3) uint8
   depth = np.transpose(f["depths"][idx], (1, 0)).astype(np.float32)  # (640, 480) -> (480, 640)
   ```
2. **Đánh chỉ số 0-based & Chống rò rỉ:** Chuyển chỉ số 1-based của MATLAB (`trainNdxs`, `testNdxs`) sang 0-based, kiểm tra `assert len(set(train) & set(test)) == 0`, lưu `<idx:05d>.png` + `<idx:05d>.npy` và cố định bộ split vào `data/splits/`.
3. **Chuẩn hóa Data Contract toàn nhóm:** Mọi mô hình xuất ra `preds/<config_tag>/<split>/<image_id>.npy` (`np.float32`, kích thước gốc $H \times W$) kèm tệp `perf.json` chứa `"output_space"`, `"gpu_name"`, `"latency_mean_sec"`, `"peak_vram_mb"`.

### 3.2. Giai đoạn 2 — Cài đặt Kiến trúc Pix2Pix & Tiền xử lý Huấn luyện (`models/pix2pix/`)

#### a) Luồng kích thước tensor của U-Net Generator (`networks.py`)
Với đầu vào `256 × 256` (`ngf = 64`, `num_downs = 8`, tổng **`54.41M`** tham số):
- **Encoder (8 tầng `Conv2d(k=4, s=2, p=1)` + `BatchNorm2d` + `LeakyReLU(0.2)`):**
  `(3, 256, 256)` → `(64, 128, 128)` → `(128, 64, 64)` → `(256, 32, 32)` → `(512, 16, 16)` → `(512, 8, 8)` → `(512, 4, 4)` → `(512, 2, 2)` → **`(512, 1, 1)`** *(bottleneck)*.
- **Decoder (8 tầng `ConvTranspose2d(k=4, s=2, p=1)` + `BatchNorm2d` + `ReLU`, có `Dropout(0.5)` ở 3 tầng đầu, ghép nối skip connection `×2` số kênh):**
  `(512, 1, 1)` → `(1024, 2, 2)` → `(1024, 4, 4)` → `(1024, 8, 8)` → `(1024, 16, 16)` → `(512, 32, 32)` → `(256, 64, 64)` → `(128, 128, 128)` → `Tanh` → **`(1, 256, 256)`**.
- Phiên bản **`512 × 512`** (`num_downs = 9`, **`66.99M`** tham số) tự động chèn thêm 1 tầng bottleneck `512 → 512` để giữ nguyên kích thước nút thắt `1 × 1`.
- **Khởi tạo trọng số:** Theo đúng bài báo gốc Isola et al., mọi lớp `Conv` và `BatchNorm` được khởi tạo bằng phân phối chuẩn `N(0, 0.02)` (riêng `BatchNorm.weight ~ N(1.0, 0.02)`, `bias = 0`).

#### b) Chuẩn hóa & Tăng cường dữ liệu bảo toàn hình học (`dataset.py`)
- **Ảnh RGB:** Resize song tuyến (`BILINEAR`) về `(S, S)` và chuẩn hóa về `[-1, 1]` bằng `arr / 127.5 - 1.0`.
- **Bản đồ Depth:** Resize song tuyến (`cv2.INTER_LINEAR`, giữ liên tục kiểu `float32`) và chuẩn hóa tuyến tính cố định theo tầm Kinect `[0, 10 m]` về `[-1, 1]`.
- **Tăng cường dữ liệu (chỉ bật ở tập train):**
  - *Lật ngang ngẫu nhiên ($p = 0.5$):* Áp dụng đồng thời trên cả RGB và Depth (bảo toàn đối xứng gương 3D).
  - *Biến đổi độ sáng/tương phản ($\pm 15\%$):* Áp dụng **duy nhất trên RGB** (thay đổi chiếu sáng không làm đổi khoảng cách vật lý).
  - *Cấm xoay / zoom / random resized crop:* Tránh làm thay đổi tiêu cự ảo khiến cặp `(RGB, Depth)` mất nhất quán vật lý.

### 3.3. Giai đoạn 3 — Quy trình Huấn luyện & Ổn định GAN (`train.py`, `configs/`)
Tại mỗi bước lặp mini-batch trên GPU NVIDIA L4 (`AMP FP16` với 2 `GradScaler` tách riêng cho $G$ và $D$):
1. **Lan truyền thuận Generator:** $\hat{y} = G(x)$.
2. **Cập nhật Discriminator $D$** *(tự động bỏ qua khi chạy ablation `L1-only` với $\lambda_{\text{GAN}} = 0$)*:
   - Mở `requires_grad = True` cho $D$, tính dự đoán thật $D(x, y)$ và giả $D(x, \hat{y}.\text{detach}())$ (cắt đồ thị đạo hàm để không lan truyền ngược vào $G$).
   - Mất mát: $\mathcal{L}_D = \frac{1}{2}\big[\text{BCEWithLogits}(D(x, y), \mathbf{1}) + \text{BCEWithLogits}(D(x, \hat{y}), \mathbf{0})\big]$.
3. **Cập nhật Generator $G$:**
   - Khóa `requires_grad = False` cho $D$ (tránh cập nhật trọng số $D$ và tiết kiệm bộ nhớ tính gradient).
   - Mất mát: $\mathcal{L}_G = \lambda_{\text{GAN}}\,\text{BCEWithLogits}(D(x, \hat{y}), \mathbf{1}) + \lambda_{L1}\,\|\hat{y} - y\|_1$.
4. **Lịch tối ưu hóa:** Optimizer `Adam` ($\text{lr} = 2\times 10^{-4}, \beta_1 = 0.5, \beta_2 = 0.999$ — $\beta_1 = 0.5$ thấp hơn mặc định $0.9$ giúp ổn định dao động huấn luyện GAN); giữ nguyên `lr` nửa đầu số epoch và giảm tuyến tính về `0` ở nửa sau (`100 → 200` cho bản `256`; `75 → 150` cho bản `512`).
5. **Thẩm định & lưu checkpoint:** Cứ mỗi 5 epoch đánh giá trên **`80` ảnh val nội bộ** ở kích thước gốc `480 × 640` (theo đúng Eigen Crop), lưu `best.pt` khi `val_AbsRel` đạt giá trị nhỏ nhất, đồng thời xuất lưới ảnh đối chiếu `samples/epoch_XXX.png`.

### 3.4. Giai đoạn 4 — Suy luận Chuẩn hóa & Thuật toán Cửa sổ Trượt Ngang (`infer.py`)
Khi gặp ảnh siêu rộng ($W / H > 1.8$, cụ thể KITTI có $W/H \approx 3.31$), thay vì resize làm méo hình:
1. Chia chiều rộng $W$ thành $K = \max(2, \lceil W / (0.5 H) \rceil)$ cửa sổ vuông kích thước $H \times H$ chồng lấn 50% (tọa độ bắt đầu $x_0$ rải đều từ $0$ tới $W - H$).
2. Đưa tất cả $K$ mảnh vuông vào 1 batch chạy song song qua $G$, giải chuẩn hóa về mét rồi resize từng mảnh về $(H, H)$.
3. Ghép mượt theo phương ngang bằng hàm trọng số **cosine nâng (*raised-cosine window*)** để triệt tiêu hoàn toàn đường nối giữa các cửa sổ:
   $$w(u) = \max\!\left(0.5 - 0.5\cos\!\left(\frac{2\pi u}{H - 1}\right),\; 0.05\right), \qquad \hat{D}(v, x) = \frac{\sum_{k} w(x - x_{0,k})\,\hat{D}_k(v, x - x_{0,k})}{\sum_{k} w(x - x_{0,k})}$$
4. Trước khi đo latency, chạy 1 bước warmup và đồng bộ `torch.cuda.synchronize()` trước/sau mỗi ảnh, ghi nhận `peak_vram_mb = torch.cuda.max_memory_allocated() / 1024²` vào `perf.json`.

---

## CHƯƠNG 4. QUÁ TRÌNH TRIỂN KHAI HẠ TẦNG MLOPS & TỰ ĐỘNG HÓA COLAB PRO

Toàn bộ dự án được chuẩn hóa theo các thực hành MLOps hiện đại nhằm đảm bảo **tái lập 100%**, **kiểm thử tự động**, **tối ưu suy luận** và **giám sát dịch chuyển dữ liệu**:

1. **Quản lý cấu hình phân cấp (Hydra + OmegaConf — `configs/`):**
   - Tách riêng `configs/data/nyu_v2.yaml`, `configs/model/pix2pix_{256,512}.yaml`, `configs/training/default.yaml`, `configs/tracking/wandb_tb.yaml` và 3 preset thí nghiệm (`experiment=cgan_l1`, `l1_only`, `cgan_l1_512`). Mọi lần chạy tự động lưu bản chụp `train_config.yaml` cạnh checkpoint.
2. **Tự động hóa điều phối Cloud GPU Colab Pro (`scripts/colab_sync.py`):**
   - Tạo môi trường ảo `.venv` (Python `3.12.16`) cài `google-colab-cli 0.8.1`.
   - Viết CLI `colab_sync.py` tự động đóng gói đúng mã nguồn + `configs/` + `splits/` (`~168 KB`, bỏ qua dữ liệu nặng), cấp phát GPU **NVIDIA L4**, đồng bộ chạy 3 thực nghiệm Hydra, tải toàn bộ checkpoint/CSV/ảnh mẫu về local, xuất lịch sử thành [colab_pro_run_log.ipynb](../models/pix2pix/colab_pro_run_log.ipynb) và **tự động `colab stop`** ngay khi xong (tổng chi phí cả 3 lần train + chuẩn bị dữ liệu + suy luận chỉ hết **`5.63` Compute Units**).
3. **Theo dõi thí nghiệm & Soi hiệu năng (`train.py`):**
   - Tích hợp **Weights & Biases** + **TensorBoard** (có cơ chế tự fallback an toàn sang `offline` + TensorBoard khi không có API key) và **PyTorch Profiler** (`profiler.enabled=true` xuất trace tại `profiler_logs/pix2pix_nyu_256/`).
4. **Quản lý Pipeline DAG (`dvc.yaml`):**
   - Khai báo đầy đủ 5 giai đoạn phụ thuộc: `prepare_data` → `train_pix2pix` → `infer_pix2pix` → `evaluate_pix2pix` → `monitor_drift`.
5. **Kiểm thử tự động & CI/CD (`tests/`, `.pre-commit-config.yaml`, `.github/workflows/`):**
   - Bộ `17` unit tests bằng `pytest` kiểm tra kiến trúc U-Net 128/256/512, PatchGAN, chuẩn hóa depth, sliding-window KITTI, toán học Scale/Shift cho 3 `output_space`, API FastAPI, parity ONNX và KS-test Drift (**`17/17 PASSED`**, độ phủ **`74%`**).
   - `pre-commit` kiểm tra `ruff`, `ruff-format`, YAML/JSON và chặn file `> 2 MB` (đã giúp phát hiện và nén ảnh báo cáo từ `4.07 MB` xuống `836 KB`).
   - 3 workflow GitHub Actions tự động: **CI** (Python 3.10 & 3.12), **Continuous Docker Build** (kèm kiểm tra `/health` thực tế của container), và **CML** (tự động xuất bảng metric CSV & Drift JSON ra GitHub Step Summary).
6. **Triển khai Online Serving & Tối ưu hóa ONNX (`api/app.py`, `Dockerfile`, `export_onnx.py`):**
   - Dịch vụ **FastAPI + Pydantic** (`/health`, `/predict`, `/metrics`) hỗ trợ nạp đồng thời `.pt` và `.onnx`, tự gắn cảnh báo domain-shift trực tuyến (ảnh rộng $>1.8$, thiếu sáng/quá sáng).
   - Xuất U-Net sang **ONNX** và benchmark trên CPU: PyTorch FP32 `232.9 ms` (`4.29 FPS`) → **ONNX Runtime FP32 `99.6 ms` (`10.04 FPS`, tăng tốc `2.34×`, sai lệch tối đa `0.000002 m`)** → **ONNX INT8 Dynamic Quantization `102.9 ms` (`2.26×`, sai số trung bình `2.7 mm`)**.
7. **Giám sát Covariate Shift & Prediction Drift (`monitoring/drift_monitor.py`):**
   - Trích xuất 8 đặc trưng RGB + 3 đặc trưng phân phối độ sâu dự đoán có xác thực schema bằng **Pydantic**, chạy **KS-test 2 mẫu** trên 200 ảnh NYU Test vs 200 ảnh KITTI Test → ghi nhận **`11/11` đặc trưng dịch chuyển mạnh ($p < 0.002$)**, chứng minh độ sâu dự đoán của Pix2Pix bị kẹt tại `2.58 m ± 0.24 m` trên KITTI.

---

## CHƯƠNG 5. TỔNG HỢP KẾT QUẢ & HÌNH MINH HỌA LIÊN KẾT

| Cấu hình Pix2Pix | Tham số G (+D) | Train time (L4) | Best Val Ep | NYU `direct` (`AbsRel`/`RMSE`/`δ₁`) | NYU `aligned` (`AbsRel`/`RMSE`/`δ₁`) | KITTI `aligned` (`AbsRel`/`δ₁`) | Latency / VRAM (L4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pix2pix_nyu_256`** *(cGAN+L1)* | `54.41M (+2.77M)` | `18.06 phút` | `170` | **`0.2846`** / **`0.923`** / **`0.523`** | **`0.2120`** / **`0.660`** / **`0.687`** | **`0.4418`** / **`0.352`** | **`17.0 ms`** / `1,044 MB` |
| `pix2pix_nyu_256_l1only` *(L1-only)* | `54.41M` | `17.55 phút` | `25` | `0.3033` / `0.975` / `0.489` | `0.2140` / `0.664` / `0.676` | `0.4419` / `0.348` | `16.9 ms` / `1,023 MB` |
| `pix2pix_nyu_512` *(cGAN+L1)* | `66.99M (+2.77M)` | `41.07 phút` | `105` | `0.2878` / `0.949` / `0.502` | `0.2159` / `0.673` / `0.682` | `0.4682` / `0.323` | `42.2 ms` / `1,490 MB` |

**Hệ thống tài liệu & hình ảnh đi kèm trong dự án:**
- Kiểm chứng tiền xử lý dữ liệu: [eval/results/data_sanity_check.png](../eval/results/data_sanity_check.png)
- Đường cong hội tụ & điều chuẩn PatchGAN: [eval/results/pix2pix_training_curves.png](../eval/results/pix2pix_training_curves.png)
- So sánh định tính 3 cấu hình trên NYU Test: [eval/results/pix2pix_qualitative_comparison.png](../eval/results/pix2pix_qualitative_comparison.png)
- Đánh giá Cross-domain KITTI: [eval/results/pix2pix_kitti_cross_domain.png](../eval/results/pix2pix_kitti_cross_domain.png)
- Biểu đồ kiểm định KS-test Covariate & Prediction Drift: [monitoring/reports/drift_pix2pix_nyu_test_vs_pix2pix_kitti_test.png](../monitoring/reports/drift_pix2pix_nyu_test_vs_pix2pix_kitti_test.png)
- Bảng số liệu gốc & ONNX benchmark: [pix2pix_all_ablation.csv](../eval/results/pix2pix_all_ablation.csv), [onnx_benchmark.json](../eval/results/onnx_benchmark.json)
