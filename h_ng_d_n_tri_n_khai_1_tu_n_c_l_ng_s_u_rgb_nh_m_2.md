# Kế hoạch & Hướng dẫn Triển khai Chi tiết (1 Tuần)
**Đề tài:** Ước lượng ảnh độ sâu từ ảnh màu RGB bằng mô hình tạo sinh  
**Đơn vị:** Nhóm 2 — Đại học Bách khoa Hà Nội (HUST)  
**Môi trường thực thi:** Python, PyTorch, Hugging Face `diffusers`, Google Colab / Kaggle (GPU T4 / P100)

---

## 1. Tổng quan Phạm vi & Chuẩn Giao diện Dữ liệu (Data Contract)

Để cả 4 thành viên có thể chạy độc lập trên các notebook Colab/Kaggle khác nhau (tránh xung đột phiên bản thư viện) nhưng vẫn đánh giá được trên cùng một chuẩn công bằng, toàn nhóm bắt buộc tuân thủ cấu trúc lưu trữ và định dạng đầu ra chung trên Google Drive / GitHub.

### 1.1. Cấu trúc Thư mục Chung
~~~text
depth_estimation_project/
├── data/
│   ├── nyu_v2/
│   │   ├── train/              # 795 ảnh RGB (.png) + Depth (.npy, float32, mét)
│   │   └── test/               # 654 ảnh RGB (.png) + Depth (.npy, float32, mét)
│   ├── kitti_eigen_test/       # 652 ảnh RGB (.png) + Depth (.png uint16 gốc)
│   ├── splits/
│   │   ├── nyu_ablation_100.txt # Danh sách cố định 100 ảnh NYU test cho Ablation
│   │   ├── nyu_test.txt
│   │   └── kitti_test.txt
│   └── real_photos/            # 10-15 ảnh tự chụp thực tế (trong nhà, ngoài trời, kính, thiếu sáng)
├── models/
│   ├── pix2pix/                # Code train & inference (Đức)
│   ├── marigold/               # Notebook inference & ablation (Mạnh)
│   ├── depthfm/                # Notebook inference & ablation (Quang)
│   ├── lotus/                  # Notebook inference & ablation Lotus-G/D (Hương)
│   └── depth_anything_v2/      # Notebook inference baseline (Hương)
├── preds/                      # Đầu ra chuẩn hóa từ các thành viên
│   └── <model_config>/         # VD: marigold_s10_e5, lotus_g_v1, pix2pix_nyu
│       ├── nyu_test/           # <image_id>.npy (float32, kích thước gốc H x W)
│       ├── kitti_test/         # <image_id>.npy (float32, kích thước gốc H x W)
│       ├── real_photos/        # <image_id>.npy
│       └── perf.json           # Thông số hiệu năng & metadata
├── eval/
│   ├── evaluate.py             # Script chấm điểm chung (Scale/Shift + Metrics)
│   ├── visualize.py            # Vẽ lưới so sánh định tính & biểu đồ Pareto/Ablation
│   └── results/                # Bảng CSV tổng hợp và biểu đồ xuất ra
└── demo/
    └── app.py                  # Ứng dụng Gradio dự đoán depth + dựng 3D Point Cloud
~~~

### 1.2. Quy chuẩn Đầu ra Bắt buộc (`preds/`)
Mọi mô hình sau khi suy luận phải xuất ra đúng 2 thành phần:
1. **Bản đồ dự đoán:** File `<image_id>.npy` kiểu `np.float32`, **đã nội suy (resize) về đúng kích thước gốc $(H, W)$ của ảnh đầu vào** (không lưu ảnh `.jpg` hay ảnh colormap để chấm điểm).
2. **File nhật ký hiệu năng (`perf.json`):**
~~~json
{
  "model_name": "marigold_v1_0",
  "config_tag": "steps10_ens5",
  "output_space": "depth",
  "gpu_name": "Tesla T4 16GB",
  "precision": "fp16",
  "steps": 10,
  "ensemble": 5,
  "seed": 42,
  "latency_mean_sec": 3.42,
  "peak_vram_mb": 6850.5
}
~~~
> **Lưu ý quan trọng về `output_space`:** Chỉ nhận 1 trong 3 giá trị: `"depth"` (affine-invariant depth: gần nhỏ, xa lớn), `"disparity"` (affine-invariant disparity $1/d$: gần lớn, xa nhỏ), hoặc `"metric_depth"` (độ sâu tuyệt đối theo mét, dùng cho Pix2Pix).

---

## 2. Hướng dẫn Tiền xử lý Dataset & Xử lý Trường Dữ liệu

### 2.1. NYU Depth v2 (Cảnh trong nhà)
File gốc `nyu_depth_v2_labeled.mat` ($\approx 2.8\text{ GB}$, định dạng HDF5/MATLAB v7.3) chứa nhiều trường dư thừa.

* **Các trường cần loại bỏ:** `labels`, `instances`, `names`, `scenes`, `rawRgbFilenames`, `accelData`, `rawDepths` (nhiễu thủng lỗ của cảm biến Kinect).
* **Các trường cần giữ:** `images` (RGB) và `depths` (bản đồ độ sâu đã nội suy kín, đơn vị mét).
* **Các bước xử lý bắt buộc:**
  1. **Sửa lỗi xoay trục ma trận (`h5py`):** Khi đọc bằng `h5py`, chiều mảng bị đảo thành $(N, C, W, H)$ cho ảnh và $(N, W, H)$ cho depth. Bắt buộc transpose lại trước khi lưu, nếu không ảnh sẽ bị xoay $90^\circ$ và lật ngược.
  2. **Tách tập theo chuẩn Eigen Split:** Chia đúng $1449$ mẫu thành **$795$ ảnh train** (dùng để huấn luyện Pix2Pix) và **$654$ ảnh test** (dùng để đánh giá chung cho tất cả mô hình). Tuyệt đối không để rò rỉ dữ liệu test sang train.
  3. **Mặt nạ đánh giá (Eigen Crop + Valid Mask):** Trên ảnh gốc kích thước $480 \times 640$, chỉ tính metric trong vùng cắt `[45:471, 41:601]` và các pixel thỏa mãn $0.001 < d_{gt} \le 10.0$ mét.

~~~python
import h5py
import numpy as np

with h5py.File("nyu_depth_v2_labeled.mat", "r") as f:
    # Ảnh gốc bị đảo trục -> transpose về (H, W, C) và (H, W)
    img = np.transpose(f["images"][idx], (2, 1, 0))      # uint8, (480, 640, 3)
    depth = np.transpose(f["depths"][idx], (1, 0))       # float32, (480, 640), đơn vị mét
~~~

### 2.2. KITTI Depth Prediction (Cảnh ngoài trời)
Không tải toàn bộ tập gốc ($14\text{ GB}$ depth + $\approx 175\text{ GB}$ raw RGB) vì vượt quá dung lượng và thời gian 1 tuần trên Colab/Kaggle.

* **Nguồn tải khuyến nghị:** Dùng tập chuẩn **KITTI Eigen Test Split ($652$ ảnh, $\approx 1\text{--}2\text{ GB}$)** thông qua bộ script chuẩn hóa dữ liệu đánh giá của repo chính thức Marigold / Lotus.
* **Các bước xử lý bắt buộc:**
  1. **Chuyển đổi đơn vị `uint16` sang mét:** Ảnh depth KITTI lưu dạng PNG 16-bit. Phải chia cho $256.0$:
     $$d_{\text{meters}} = \frac{\text{png\_uint16}}{256.0}$$
  2. **Xử lý pixel khuyết (Sparse LiDAR):** Giá trị $0$ chiếm $85\%\text{--}95\%$ ảnh (đặc biệt phần bầu trời phía trên không có điểm LiDAR). Giá trị $0$ là **khuyết dữ liệu**, không phải khoảng cách $0$ mét.
  3. **Mặt nạ đánh giá (Garg Crop + Valid Mask):** Trên ảnh kích thước chuẩn khoảng $375 \times 1242$, chỉ tính metric trên vùng cắt $[0.4081 H : 0.9919 H, \; 0.0359 W : 0.9641 W]$ kết hợp điều kiện $0.001 < d_{gt} < 80.0$ mét.
  4. **Xử lý tỷ lệ khung hình siêu rộng ($1242 \times 375$):**
     * Marigold, DepthFM, Lotus: Giữ nguyên tỷ lệ khung hình khi resize cạnh dài (VD: $768$), sau đó resize dự đoán về đúng kích thước ảnh gốc $(H, W)$.
     * Pix2Pix: Không ép méo ảnh $1242 \times 375$ thành hình vuông $256 \times 256$. Thực hiện đánh giá cross-domain từ model train trên NYU (có ghi chú rõ ràng), hoặc nếu train thêm subset KITTI thì bắt buộc dùng **Masked L1 Loss** (chỉ tính loss trên pixel $d_{gt} > 0$) kết hợp crop vuông.

### 2.3. Căn chỉnh Scale/Shift Thống nhất (`evaluate.py`)
Các mô hình tạo sinh tiền huấn luyện (Marigold, DepthFM, Lotus) dự đoán độ sâu tương đối (affine-invariant). Để tính `AbsRel`, `RMSE`, và $\delta_1$, ta căn chỉnh tuyến tính bằng bình phương tối thiểu (Least Squares) trên tập pixel hợp lệ $\mathcal{M}$:

* **Trường hợp 1 (`output_space == "depth"`):** Tìm $(s, t)$ với $s > 0$ tối thiểu hóa:
  $$\min_{s, t} \sum_{i \in \mathcal{M}} \left( s \cdot \hat{y}_i + t - d_i \right)^2 \quad \Rightarrow \quad \hat{d}_i = \text{clip}(s \cdot \hat{y}_i + t, \; d_{\min}, \; d_{\max})$$
* **Trường hợp 2 (`output_space == "disparity"` — VD: Lotus v2, Depth Anything V2):** Khớp trong không gian nghịch đảo độ sâu $z_i = 1 / d_i$:
  $$\min_{s, t} \sum_{i \in \mathcal{M}} \left( s \cdot \hat{y}_i + t - \frac{1}{d_i} \right)^2 \quad \Rightarrow \quad \hat{d}_i = \text{clip}\left(\frac{1}{\max(s \cdot \hat{y}_i + t, \; \epsilon)}, \; d_{\min}, \; d_{\max}\right)$$
* **Kiểm tra nhanh (Sanity Check):** Trước khi chạy toàn bộ tập test, kiểm tra 1 ảnh mẫu xem giá trị pixel tại vật gần nhỏ hơn hay lớn hơn vật xa để khai báo chính xác `output_space`.

---

## 3. Hướng dẫn Triển khai Chi tiết 4 Phương án & Baseline

### 3.1. Phương án 1: Pix2Pix (Conditional GAN) — *Phụ trách: Hoàng Trần Minh Đức*
* **Đặc điểm triển khai:** Huấn luyện có giám sát trực tiếp (*in-domain supervised*) trên $795$ cặp train của NYU Depth v2.
* **Kiến trúc & Hàm mất mát:**
  * Generator: U-Net (đầu vào 3 kênh RGB, đầu ra 1 kênh depth với hàm kích hoạt `Tanh`).
  * Discriminator: PatchGAN $70 \times 70$ nhận đầu vào ghép nối 4 kênh `(RGB, Depth)`.
  * Loss: $\mathcal{L}_{G} = \mathcal{L}_{\text{cGAN}}(G, D) + \lambda_{L1} \mathcal{L}_{L1}(G)$ với $\lambda_{L1} = 100$.
* **Chuẩn hóa dữ liệu train:**
  * RGB chuẩn hóa về $[-1, 1]$.
  * Depth chuẩn hóa tuyến tính cố định theo dải Kinect $[0, 10\text{m}]$ về $[-1, 1]$: $d_{\text{norm}} = \frac{2 \cdot \text{clip}(d, 0, 10)}{10} - 1$.
  * Tăng cường dữ liệu (Data Augmentation): Lật ngang ngẫu nhiên (áp dụng đồng thời cho cả RGB và Depth), đổi độ sáng/tương phản nhẹ (chỉ áp dụng cho RGB). Không dùng cắt xoay làm thay đổi phối cảnh độ sâu.
* **Cấu hình huấn luyện:** Resolution $256 \times 256$ (hoặc $512 \times 512$ cho Ablation), Optimizer Adam ($\text{lr} = 2 \times 10^{-4}$, $\beta_1 = 0.5, \beta_2 = 0.999$), Batch size $8\text{--}16$, $150\text{--}200$ epochs ($\approx 2\text{--}3$ giờ trên T4/P100).
* **Ablation đề xuất:** So sánh chỉ dùng L1 Loss ($\lambda_{\text{cGAN}} = 0$) với Pix2Pix đầy đủ ($\text{cGAN} + L1$) để phân tích độ sắc nét biên so với nhiễu hạt GAN.
* **Lưu ý báo cáo:** Đánh giá cả 2 chế độ: (1) Metric trực tiếp sau khi giải chuẩn hóa, và (2) Sau khi căn chỉnh scale/shift để so ngang hàng với 3 mô hình tạo sinh zero-shot. Ghi rõ tính chất *in-domain* trên NYU và *domain shift* khi chạy trên KITTI / ảnh tự chụp.

### 3.2. Phương án 2: Marigold (Multi-step Diffusion) — *Phụ trách: Phạm Đức Mạnh*
* **Nguồn chính thức:** Hugging Face `diffusers` (`MarigoldDepthPipeline`) với checkpoint `prs-eth/marigold-depth-v1-0` (hoặc `prs-eth/marigold-depth-v1-1`).
* **Tối ưu tài nguyên Colab/Kaggle:** Bắt buộc bật `torch_dtype=torch.float16` và đặt `seed=42`.
* **Chiến lược chạy tránh quá tải GPU:**
  * Chạy benchmark toàn bộ NYU ($654$ ảnh) và KITTI ($652$ ảnh) với cấu hình cân bằng: `num_inference_steps=10`, `ensemble_size=5` (thay vì mặc định $50 \times 10$ sẽ mất hàng chục giờ).
  * Nếu chạy KITTI trên T4 vượt quá giới hạn phiên Colab, chia danh sách ảnh làm 2 phần (`0:326` và `326:652`) chạy song song trên 2 tài khoản/phiên rồi gộp kết quả `.npy`.
* **Thí nghiệm Ablation (trên `nyu_ablation_100.txt`):**
  * Khảo sát số bước khử nhiễu (`ensemble_size=1`): `steps` $\in \{1, 4, 10, 50\}$.
  * Khảo sát kích thước ensemble (`steps=10`): `ensemble_size` $\in \{1, 5, 10\}$.
* **Không gian đầu ra:** `output_space = "depth"`.

### 3.3. Phương án 3: DepthFM (Flow Matching) — *Phụ trách: Nguyễn Đức Quang*
* **Nguồn chính thức:** Repo `github.com/CompVis/depth-fm` kèm checkpoint pretrained chính thức.
* **Lưu ý môi trường:** Cài đặt trong một notebook/môi trường tách biệt để tránh xung đột phiên bản `diffusers`/`torchdiffeq` với Marigold và Lotus.
* **Cấu hình Benchmark chính (NYU $654$ ảnh + KITTI $652$ ảnh):** `num_steps=2` (hoặc `4`), `ensemble_size=4`, `fp16`.
* **Thí nghiệm Ablation (trên `nyu_ablation_100.txt`):**
  * So sánh 1 bước với nhiều bước (`ensemble_size=1`): `steps` $\in \{1, 2, 4, 10\}$.
  * So sánh ảnh hưởng của ensemble (`steps=2`): `ensemble_size` $\in \{1, 4, 10\}$.
* **Không gian đầu ra:** `output_space = "depth"` (kiểm tra lại trên 1 ảnh mẫu để xác nhận chiều gần-xa).

### 3.4. Phương án 4: Lotus (1-step Diffusion) & Baseline Depth Anything V2 — *Phụ trách: Phạm Đặng Mai Hương*
* **Nguồn Lotus:** Repo `github.com/EnVision-Research/Lotus` / Hugging Face `jingheya/lotus-depth-g-v1-0` (Lotus-G: chế độ tạo sinh có nhiễu đầu vào) và `jingheya/lotus-depth-d-v1-0` (Lotus-D: chế độ hồi quy trực tiếp).
  * *Lưu ý quan trọng:* Khuyến nghị dùng bản `v1-0` để giữ `output_space = "depth"` đồng nhất. Nếu dùng bản `v2-0` / `v2-1` (`-disparity`), **bắt buộc** khai báo `output_space = "disparity"` trong `perf.json`.
* **Cấu hình Benchmark chính (NYU + KITTI):** Chạy cả **Lotus-G** (`steps=1`, `ensemble=1`) và **Lotus-D** (`steps=1`). Do chỉ cần 1 bước, thời gian chạy toàn tập rất nhanh ($\approx 10\text{--}15$ phút/tập).
* **Thí nghiệm Ablation (trên `nyu_ablation_100.txt`):**
  * So sánh trực tiếp **Lotus-G (`ensemble=1`)**, **Lotus-G (`ensemble=5`)** và **Lotus-D** về độ chính xác, độ sắc nét biên và thời gian suy luận.
* **Baseline đối chiếu (Depth Anything V2):**
  * Sử dụng `transformers` pipeline (`depth-anything/Depth-Anything-V2-Base-hf` hoặc `Large-hf`).
  * Chạy inference trên toàn bộ NYU test, KITTI test và `real_photos/` ($\approx 15\text{--}20$ phút).
  * **Lưu ý:** Đầu ra của Depth Anything V2 là `output_space = "disparity"`.

---

## 4. Bảng Phân công Công việc (Task Matrix)

| Thành viên (MSSV) | Mô hình Phụ trách | Nhiệm vụ Kỹ thuật Chung | Đầu ra Chính (Deliverables) |
| :--- | :--- | :--- | :--- |
| **Hoàng Trần Minh Đức** *(20250792E)* | **Pix2Pix** *(cGAN)* | • Xây dựng Pipeline tiền xử lý NYU & KITTI<br>• Viết `evaluate.py` (Scale/Shift + Metrics)<br>• Xây dựng Demo Gradio + 3D Point Cloud | • Bộ dữ liệu sạch trên Drive<br>• Script `evaluate.py` đã kiểm thử<br>• Checkpoint + preds Pix2Pix<br>• App Demo + Video quay màn hình |
| **Phạm Đức Mạnh** *(20225361)* | **Marigold** *(Multi-step Diffusion)* | • Quản lý bộ ảnh tự chụp `real_photos/`<br>• Tổng hợp biểu đồ Trade-off (Pareto) & Ablation<br>• Đóng gói GitHub Repo chung | • Preds Marigold (NYU, KITTI, Real)<br>• Dữ liệu Ablation (steps & ensemble)<br>• Biểu đồ báo cáo & `README.md` |
| **Nguyễn Đức Quang** *(20250756E)* | **DepthFM** *(Flow Matching)* | • Đo đạc & chuẩn hóa bảng hiệu năng (Latency, VRAM, FPS trên cùng loại GPU T4)<br>• Phân tích định tính biên vật thể (Zoom-in crop) | • Preds DepthFM (NYU, KITTI, Real)<br>• Dữ liệu Ablation (1-step vs multi-step)<br>• Lưới hình ảnh so sánh trực quan & phân tích lỗi |
| **Phạm Đặng Mai Hương** *(20251084E)* | **Lotus (G & D)** *(1-step Diffusion)* + **Depth Anything V2** *(Baseline)* | • Cập nhật & sửa lỗi bộ Slide HUST<br>• Biên tập bảng tổng hợp định lượng & câu hỏi phản biện | • Preds Lotus-G, Lotus-D & DA-V2<br>• Dữ liệu Ablation (Lotus-G vs Lotus-D)<br>• Bộ Slide hoàn chỉnh sẵn sàng báo cáo |

---

## 5. Lộ trình Triển khai & Bảng Checkpoint 7 Ngày

| Ngày | Mục tiêu Trọng tâm | Đầu việc Chi tiết theo Thành viên | Tiêu chí Nghiệm thu (Checkpoint Pass/Fail) |
| :--- | :--- | :--- | :--- |
| **Ngày 1** | **Khóa dữ liệu & Chạy thử nghiệm 5 ảnh** | • **Đức:** Giải nén NYU v2 (fix transpose, tách 795/654), tải KITTI Eigen test (652), tạo `nyu_ablation_100.txt`, chia sẻ lên Drive.<br>• **Mạnh:** Chụp & gom 10–15 ảnh `real_photos/`; dựng env Marigold.<br>• **Quang, Hương:** Dựng env DepthFM, Lotus, DA-V2.<br>• **Cả nhóm:** Chạy thử inference trên 5 ảnh mẫu NYU. | - [ ] Ảnh NYU đã đúng chiều (không xoay $90^\circ$).<br>- [ ] Đủ 795 train / 654 test NYU và 652 test KITTI.<br>- [ ] 4/4 thành viên xuất được `.npy` + `perf.json` cho 5 ảnh mẫu và kiểm tra đúng chiều depth/disparity. |
| **Ngày 2** | **Code chấm điểm & Chạy Benchmark đợt 1** | • **Đức:** Hoàn thiện `evaluate.py`; bắt đầu train Pix2Pix trên 795 ảnh NYU train ($150\text{--}200$ epochs).<br>• **Mạnh:** Chạy Marigold (`steps=10, ens=5`) toàn bộ NYU test (654 ảnh).<br>• **Quang:** Chạy DepthFM toàn bộ NYU test + KITTI test.<br>• **Hương:** Chạy Lotus-G và Lotus-D toàn bộ NYU test + KITTI test. | - [ ] `evaluate.py` chạy thành công trên 5 ảnh mẫu (không NaN, không sai crop).<br>- [ ] Pix2Pix loss hội tụ ổn định, ảnh sinh ra nhận diện được cấu trúc phòng.<br>- [ ] DepthFM & Lotus hoàn tất ít nhất 100% NYU test. |
| **Ngày 3** | **Hoàn tất Benchmark chính & Baseline (Mid-week Sync)** | • **Đức:** Chọn checkpoint Pix2Pix tốt nhất, xuất preds NYU test (+ KITTI cross-domain).<br>• **Mạnh:** Hoàn tất Marigold trên KITTI test (652 ảnh).<br>• **Quang:** Hoàn tất toàn bộ preds DepthFM + đo chuẩn Latency/VRAM trên T4.<br>• **Hương:** Chạy xong baseline **Depth Anything V2** trên NYU + KITTI.<br>• **Cả nhóm (21h00):** Chạy `evaluate.py` gom bảng số liệu đầu tiên. | - [ ] **CHECKPOINT GIỮA TUẦN:** Có đủ bảng định lượng (`AbsRel`, `RMSE`, $\delta_1, \delta_2, \delta_3$) cho **5 mô hình** (Pix2Pix, Marigold, DepthFM, Lotus-G/D, DA-V2) trên NYU & KITTI.<br>- [ ] Metric hợp lý (VD: Marigold/Lotus/DepthFM có `AbsRel` NYU khoảng $0.05\text{--}0.08$, $\delta_1 > 0.94$). Nếu bất thường phải debug ngay trong đêm. |
| **Ngày 4** | **Thí nghiệm Ablation (trên 100 ảnh cố định)** | • **Mạnh:** Ablation Marigold (`steps` $\in \{1,4,10,50\}$, `ens` $\in \{1,5,10\}$).<br>• **Quang:** Ablation DepthFM (`steps` $\in \{1,2,4,10\}$, `ens` $\in \{1,4,10\}$).<br>• **Hương:** Ablation Lotus-G (`ens=1` vs `5`) vs Lotus-D.<br>• **Đức:** Ablation Pix2Pix (`L1 only` vs `cGAN + L1` hoặc resolution `256` vs `512`). | - [ ] Toàn bộ cấu hình Ablation được chấm điểm trên cùng tập `nyu_ablation_100.txt` với `seed=42`.<br>- [ ] Ghi nhận đầy đủ cả chất lượng (`AbsRel`, $\delta_1$) và chi phí (`Latency`, `VRAM`) vào bảng CSV. |
| **Ngày 5** | **Ảnh thực tế, Phân tích định tính & Demo 3D** | • **Cả nhóm:** Suy luận 5 mô hình trên `real_photos/` (10–15 ảnh).<br>• **Quang:** Viết `visualize.py` xuất lưới so sánh định tính (cùng colormap, zoom-in vùng biên mỏng, gương/kính, thiếu sáng).<br>• **Đức (Hương hỗ trợ):** Hoàn thiện app Gradio (`demo/app.py`) cho upload ảnh $\rightarrow$ hiển thị Depth Map + xoay 3D Point Cloud (Plotly/Open3D). | - [ ] Có ít nhất 4–6 bộ hình so sánh trực quan sắc nét, cùng thang màu.<br>- [ ] App Demo chạy mượt trên ảnh tự chụp thực tế, dựng được khối 3D rõ ràng. |
| **Ngày 6** | **Vẽ Biểu đồ & Hoàn thiện Slide Báo cáo** | • **Mạnh:** Vẽ biểu đồ Pareto (Latency trục log vs $\delta_1$/AbsRel) và các đường cong Ablation.<br>• **Hương:** Cập nhật toàn bộ kết quả, biểu đồ, hình ảnh định tính vào Slide HUST; sửa các lỗi kỹ thuật trên slide cũ.<br>• **Đức & Quang:** Rà soát số liệu, viết phân tích rút ra kết luận (đánh đổi tốc độ – chất lượng – khả năng tổng quát hóa). | - [ ] Hoàn thiện 100% nội dung Slide báo cáo.<br>- [ ] Toàn bộ số liệu trong bảng, biểu đồ và nhận xét khớp nhau tuyệt đối. |
| **Ngày 7** | **Đóng gói, Quay Video Dự phòng & Tổng duyệt** | • **Mạnh & Đức:** Đẩy toàn bộ code sạch lên GitHub Repo chung kèm `README.md` hướng dẫn chạy lại.<br>• **Đức:** Quay video backup Demo ứng dụng 3D (30–60 giây, độ phân giải cao).<br>• **Cả nhóm:** Thuyết trình thử (dry-run), bấm giờ và luyện bộ câu hỏi Q&A phản biện. | - [ ] Link GitHub truy cập công khai, có cấu trúc rõ ràng.<br>- [ ] Có video dự phòng nhúng sẵn vào slide.<br>- [ ] Hoàn thành ít nhất 1 lượt tổng duyệt toàn nhóm. |

---

## 6. Tiêu chuẩn Đánh giá, Trực quan hóa & Demo 3D

### 6.1. Công thức Chỉ số Định lượng (`evaluate.py`)
Trên tập $N$ pixel hợp lệ trong vùng crop, với $d_i$ là độ sâu thật và $\hat{d}_i$ là độ sâu dự đoán đã căn chỉnh:
* **Absolute Relative Error (AbsRel — càng nhỏ càng tốt):**
  $$\text{AbsRel} = \frac{1}{N} \sum_{i=1}^{N} \frac{|d_i - \hat{d}_i|}{d_i}$$
* **Root Mean Squared Error (RMSE — càng nhỏ càng tốt):**
  $$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (d_i - \hat{d}_i)^2}$$
* **Threshold Accuracy ($\delta_k$ — càng gần $1$ càng tốt):** Tỷ lệ pixel thỏa mãn:
  $$\max\left(\frac{\hat{d}_i}{d_i}, \; \frac{d_i}{\hat{d}_i}\right) < 1.25^k, \quad k \in \{1, 2, 3\}$$

### 6.2. Quy tắc Trực quan hóa Bản đồ Độ sâu (`visualize.py`)
Để ảnh độ sâu giữa các mô hình dễ so sánh bằng mắt thường:
* Chuyển toàn bộ đầu ra về cùng một chiều hiển thị (ví dụ **gần sáng/ấm, xa tối/lạnh** bằng cách trực quan hóa nghịch đảo độ sâu hoặc dùng `Spectral` / `Inferno`).
* Chuẩn hóa hiển thị bằng bách phân vị $2\%$ và $98\%$ (`np.percentile(vis, [2, 98])`) để tránh một vài pixel ngoại lai làm bệt màu toàn ảnh.

### 6.3. Công thức Chiếu ngược 3D cho Demo (`demo/app.py`)
Với ảnh RGB kích thước $(H, W)$ và bản đồ độ sâu đã căn chỉnh $\hat{d}(u, v)$, tọa độ 3D $(X, Y, Z)$ của từng pixel được tính bằng mô hình camera lỗ kim (pinhole camera) với tiêu cự giả định $f \approx 0.8 \cdot \max(H, W)$ và tâm ảnh $(c_x, c_y) = (W/2, H/2)$:
$$Z = \hat{d}(u, v), \qquad X = \frac{(u - c_x) \cdot Z}{f}, \qquad Y = \frac{(v - c_y) \cdot Z}{f}$$
Gán màu $(R, G, B)$ tương ứng từ ảnh gốc và hiển thị tương tác bằng `plotly.graph_objects.Scatter3d` (lấy mẫu thưa stride $2\text{--}4$ để xoay mượt trên trình duyệt) hoặc xuất file `.ply` cho `gr.Model3D`.

---

## 7. Danh sách Các Điểm cần Sửa trên Slide Hiện tại (Trước Ngày 6)

- [ ] **Slide 4 vs. Slide 6:** Thống nhất cách phân nhóm thành **4 cơ chế tạo sinh** (*Conditional GAN — Pix2Pix*, *Multi-step Diffusion — Marigold*, *Flow Matching — DepthFM*, *1-step Diffusion — Lotus*) để làm rõ lý do chọn cả Marigold và Lotus.
- [ ] **Slide 9 (Lotus):** Thay hình minh họa hiện tại (đang là sơ đồ *baseline multi-step $\epsilon$-prediction*) bằng sơ đồ kiến trúc chính thức của Lotus (*1-step $x_0$-prediction* kèm *detail preserver*).
- [ ] **Slide 13 (Pix2Pix):** Sửa lỗi gõ nhầm `"depth math"` thành `"depth map"` ở cả 2 gạch đầu dòng phần Discriminator.
- [ ] **Slide 18 (KITTI):** Bổ sung ghi chú phạm vi thực nghiệm thực tế sử dụng **KITTI Eigen Test Split (652 ảnh)** chuẩn học thuật thay vì tải toàn bộ 93 nghìn mẫu thô.
- [ ] **Slide 22 (Phân công):** Bổ sung rõ người phụ trách chạy baseline **Depth Anything V2** (Phạm Đặng Mai Hương) để khớp với Slide 21 và Slide 23.