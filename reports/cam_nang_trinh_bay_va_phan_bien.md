# CẨM NANG HIỂU SÂU KỸ THUẬT, TRÌNH BÀY & TRẢ LỜI PHẢN BIỆN

**Người sử dụng:** Hoàng Trần Minh Đức (MSSV: `20250792E`) — Nhóm 2 HUST
**Mục tiêu:** Hiểu tận gốc *vì sao làm từng bước* trong mã nguồn, nắm chắc mọi con số thực nghiệm, và trả lời tự tin mọi câu hỏi phản biện từ giảng viên về cả **Mô hình Tạo sinh (Pix2Pix)** lẫn **Kỹ thuật MLOps**.

---

## PHẦN 1: BỨC TRANH LỚN — LUỒNG HOẠT ĐỘNG END-TO-END (NHỚ TRONG 30 GIÂY)

Nếu giảng viên hỏi *"Em hãy tóm tắt ngắn gọn toàn bộ hệ thống em đã làm"*, hãy nhớ đúng **6 mắt xích** sau:

```text
[1. Dữ liệu thô]       nyu_depth_v2_labeled.mat (2.8GB) + kitti_eigen_split_test.tar (646MB)
        ↓  (scripts/prepare_data.py — fix xoay trục h5py, tách 715/80/654, bảo toàn uint16 KITTI)
[2. Huấn luyện]        models/pix2pix/train.py + configs/ (Hydra) + Colab Pro GPU NVIDIA L4
                       → Train 3 cấu hình: cGAN+L1 (256), L1-only (256), cGAN+L1 (512)
                       → Log W&B/TensorBoard + PyTorch Profiler + chọn best.pt trên 80 val nội bộ
        ↓
[3. Suy luận chuẩn]    models/pix2pix/infer.py (cửa sổ trượt ngang cosine cho KITTI 1242x375)
                       → Xuất Data Contract chung: preds/<config>/*.npy (float32, HxW gốc) + perf.json
        ↓
[4. Đánh giá chung]    eval/evaluate.py (Eigen/Garg Crop + Scale/Shift alignment cho 3 output_space)
                       → Tính AbsRel, RMSE, δ1, δ2, δ3 (cả direct & aligned cho Pix2Pix) → CSV
        ↓
[5. Kiểm định & Tối ưu] monitoring/drift_monitor.py (KS-test 2 mẫu: NYU vs KITTI → 11/11 drift)
                       + models/pix2pix/export_onnx.py (ONNX tăng tốc 2.34× CPU, INT8 sai số 2.7mm)
        ↓
[6. Đóng gói & CI/CD]  api/app.py (FastAPI) + Dockerfile + 17/17 Pytest (74%) + GitHub Actions (CI/Docker/CML)
```

---

## PHẦN 2: GIẢI THÍCH TẬN GỐC TỪNG PHẦN ĐÃ LÀM ("VÌ SAO LÀM NHƯ VẬY?")

### 2.1. Tiền xử lý Dữ liệu (`scripts/prepare_data.py`)
1. **Tại sao đọc `nyu_depth_v2_labeled.mat` bằng `h5py` phải `transpose`?**
   - MATLAB lưu mảng theo thứ tự cột (*column-major / Fortran order*), còn Python/NumPy/h5py đọc theo thứ tự hàng (*row-major / C order*).
   - Vì vậy khi mở bằng `h5py`, ảnh RGB bị đảo thành `(C, W, H) = (3, 640, 480)` và depth thành `(W, H) = (640, 480)`. Nếu không `np.transpose(img, (2, 1, 0))` và `np.transpose(depth, (1, 0))` thì toàn bộ ảnh bị **xoay $90^\circ$ và lật ngược**.
   - Nhóm đã tạo ảnh đối chiếu `eval/results/data_sanity_check.png` để xác minh trực quan ảnh đứng thẳng và khớp từng pixel với depth map.
2. **Tại sao bỏ `rawDepths` và giữ `depths`?**
   - Cảm biến Kinect v1 bị mất tia hồng ngoại trên bề mặt tối, gương kính hoặc góc nghiêng → `rawDepths` có nhiều "lỗ đen" giá trị `0`. Trường `depths` là bản đồ độ sâu đã được nội suy lấp kín (*inpainted dense depth*), đơn vị mét, sạch và liên tục cho huấn luyện U-Net.
3. **Tại sao tách `715` train / `80` val nội bộ từ `795` ảnh Eigen Train?**
   - Chuẩn Eigen Split chỉ chia `795` train / `654` test (không có tập val riêng). Nếu dùng `654` ảnh test để chọn checkpoint `best.pt` thì bị lỗi **rò rỉ tập test (test leakage)**.
   - Tách cố định `715 / 80` với `seed=42` (`nyu_train_715.txt`, `nyu_val_80.txt`) giữ `654` ảnh NYU test **hoàn toàn chưa từng chạm tới** trong lúc huấn luyện.
4. **Tại sao KITTI depth lại chia `256.0` và có ~78.7% pixel bằng `0`?**
   - Ảnh depth KITTI lưu dạng **PNG 16-bit không dấu (`uint16`)** với quy ước $v = \text{round}(d_{\text{meters}} \times 256)$, cho độ chính xác $1/256 \approx 3.9\text{ mm}$ trong khi dung lượng nhẹ hơn float32. Khi đánh giá bắt buộc đọc `cv2.IMREAD_UNCHANGED` (giữ 16-bit) rồi chia `256.0`.
   - Cảm biến LiDAR 64 tia gắn trên nóc ô tô chỉ quét phần đường và vật thể phía dưới, **không có tia nào chiếu lên trời** → `78.7%` pixel có giá trị `0`. Giá trị `0` nghĩa là **khuyết dữ liệu (missing)** chứ không phải khoảng cách 0 mét, nên phải loại hoàn toàn bằng mặt nạ `gt > 0.001`.

---

### 2.2. Kiến trúc & Cơ chế Huấn luyện Pix2Pix (`models/pix2pix/`)
1. **Generator — U-Net (`UNetGenerator`, `54.41M` tham số ở `256`, `66.99M` ở `512`):**
   - Gồm 8 tầng downsampling/upsampling (ở `256×256`) đi xuống bottleneck `1×1` rồi giải mã ngược lại, **có kết nối tắt (skip connections)** ghép feature map từ tầng encoder sang tầng decoder tương ứng.
   - *Vì sao cần skip connections?* Với bài toán dịch ảnh RGB → Depth, ranh giới vật thể (cạnh bàn, khung cửa, tường) nằm cùng tọa độ pixel ở cả đầu vào lẫn đầu ra. Skip connections truyền thẳng biên độ phân giải cao sang decoder để không bị mờ sau bottleneck.
   - *Vì sao lớp cuối là `Tanh`?* Đầu ra bị chặn trong `[-1, 1]`, khớp đúng với công thức chuẩn hóa độ sâu tuyến tính trên tầm đo tối đa của Kinect `[0, 10 m]`:
     $$d_{\text{norm}} = \frac{2 \cdot \text{clip}(d, 0, 10)}{10} - 1 \quad \Longleftrightarrow \quad \hat{d} = \frac{\hat{y} + 1}{2} \cdot 10$$
2. **Discriminator — PatchGAN $70 \times 70$ (`PatchGANDiscriminator`, `2.77M` tham số):**
   - Nhận đầu vào ghép nối **4 kênh `(RGB 3 kênh, Depth 1 kênh)`** — đây chính là chữ **"Conditional"** trong cGAN: Discriminator không chỉ hỏi *"bản đồ depth này có giống thật không?"* mà hỏi *"bản đồ depth này có **khớp với đúng ảnh RGB này** không?"*.
   - Thay vì xuất 1 con số duy nhất cho cả ảnh, PatchGAN xuất một **lưới `30×30` logit** (ở `256×256`), mỗi ô tương ứng một vùng cảm nhận (*receptive field*) `70×70` pixel → ép mô hình sắc nét cục bộ trên toàn ảnh với số tham số rất nhỏ (`2.77M`).
3. **Hàm mất mát $\mathcal{L}_G = \lambda_{\text{GAN}}\mathcal{L}_{\text{cGAN}} + \lambda_{L1}\mathcal{L}_{L1}$ ($\lambda_{\text{GAN}} = 1, \lambda_{L1} = 100$):**
   - $\mathcal{L}_{L1}$ (trung bình sai số tuyệt đối pixel) đảm bảo **đúng cấu trúc toàn cục và khoảng cách mét**, nhưng nếu đứng một mình sẽ gây **nhòe biên** (vì L1 tối ưu bằng trung vị của các khả năng).
   - $\mathcal{L}_{\text{cGAN}}$ đóng vai trò **hàm mất mát biên/cấu trúc học được**, phạt các vùng bị mờ và ép sinh ra cạnh sắc nét.
   - Hệ số $\lambda_{L1} = 100$ (theo bài báo gốc Isola et al.) để cân bằng độ lớn giữa `L1` (~`0.03–0.35`) và `BCE` (~`0.5–1.0`), tránh để GAN lấn át và "bịa" chi tiết hình học sai lệch.
   - Dùng `BCEWithLogitsLoss` (gộp Sigmoid + BCE) thay vì Sigmoid rời để **ổn định số học khi bật AMP FP16** trên GPU L4.
4. **Data Augmentation — Tại sao chỉ lật ngang & đổi sáng nhẹ?**
   - **Lật ngang ngẫu nhiên ($p=0.5$):** Áp dụng **đồng bộ** lên cả RGB và Depth → hợp lệ 100% về mặt hình học 3D.
   - **Đổi sáng/tương phản ($\pm 15\%$):** Chỉ áp dụng lên **RGB** (ánh sáng thay đổi không làm thay đổi khoảng cách vật lý tới camera) → giúp mô hình chống nhạy ánh sáng.
   - **Tuyệt đối KHÔNG dùng random zoom/crop hoặc xoay ảnh:** Phóng to/cắt lệch tâm làm thay đổi tiêu cự ảo, khiến cùng một ảnh cắt có vẻ "gần hơn" dù nhãn depth không đổi → làm hỏng tính nhất quán vật lý!
5. **Suy luận ảnh siêu rộng KITTI (`1242×375`) bằng cửa sổ trượt ngang (`infer.py`):**
   - Tỷ lệ khung hình KITTI là `3.31:1` (so với NYU `1.33:1`). Nếu resize thẳng `1242×375 → 256×256`, ảnh bị nén dẹt theo chiều ngang hơn 3 lần, làm méo hoàn toàn phối cảnh.
   - Giải pháp đã cài: cắt các cửa sổ vuông `375×375` trượt dọc theo chiều rộng `1242` (chồng lấn 50%), chạy U-Net từng khung vuông rồi **hòa trộn bằng trọng số cosine** (cao ở tâm cửa sổ, giảm mượt về hai mép) để ghép lại đúng kích thước `(375, 1242)` không bị vệt nối.

---

### 2.3. Hệ thống Đánh giá Thống nhất (`eval/evaluate.py`)
1. **Tại sao phải có `output_space` (3 loại) và căn chỉnh Scale/Shift?**
   - Marigold, DepthFM, Lotus v1 xuất **affine-invariant depth** (`"depth"`: gần nhỏ, xa lớn, nhưng không có đơn vị mét).
   - Depth Anything V2, Lotus v2 xuất **affine-invariant disparity** (`"disparity"`: tỷ lệ với $1/d$, gần lớn, xa nhỏ).
   - Pix2Pix xuất **metric depth** (`"metric_depth"`: đơn vị mét trực tiếp).
   - Để so sánh công bằng về chất lượng hình học 3D, `evaluate.py` giải bài toán bình phương tối thiểu đóng (*closed-form OLS*) tìm $(s, t)$ với ràng buộc $s > 0$ (chống lật ngược gần–xa):
     - Với `depth`: $\min_{s>0, t} \sum (s\hat{y}_i + t - d_i)^2$
     - Với `disparity`: $\min_{s>0, t} \sum (s\hat{y}_i + t - 1/d_i)^2$, sau đó lấy $1/\max(s\hat{y}_i + t, \epsilon)$.
   - Với **Pix2Pix**, script tự động báo cáo **cả 2 dòng**: `direct` (không căn chỉnh, đo năng lực ước lượng mét thật) và `aligned` (căn chỉnh Scale/Shift để so ngang hàng với 3 mô hình tạo sinh zero-shot).
2. **Ý nghĩa trực quan 5 chỉ số đánh giá (nói ngắn gọn dễ hiểu khi trình bày):**
   - **`AbsRel` (càng nhỏ càng tốt):** Sai số tương đối trung bình theo tỷ lệ khoảng cách. Ví dụ `AbsRel = 0.212` nghĩa là trung bình dự đoán sai lệch `21.2%` so với khoảng cách thật.
   - **`RMSE` (càng nhỏ càng tốt, đơn vị mét):** Căn bậc hai trung bình bình phương sai số — nhạy và phạt rất nặng các điểm dự đoán sai lệch lớn (*outliers*).
   - **$\delta_1, \delta_2, \delta_3$ (càng gần `1.0` càng tốt):** Tỷ lệ % số pixel mà tỷ số giữa dự đoán và thật nhỏ hơn $1.25^1$ (sai dưới 25%), $1.25^2$ (~56%), $1.25^3$ (~95%).

---

### 2.4. Lý giải 3 Kết quả Thực nghiệm Nổi bật của Pix2Pix (Thuộc lòng số liệu!)

| Câu chuyện thực nghiệm | Con số cốt lõi | Giải thích khoa học sâu sắc |
| :--- | :--- | :--- |
| **1. `cGAN + L1` thắng `L1-only` toàn diện** | NYU Test `direct`: `AbsRel` `0.2846` vs `0.3033` (**-6.2%**), `δ₁` `0.523` vs `0.489` (**+3.4%**).<br>Best val epoch: **`170`** vs **`25`**. | Không chỉ làm biên sắc nét hơn trên ảnh trực quan, **PatchGAN còn đóng vai trò bộ điều chuẩn cấu trúc**: `L1-only` sớm chạm đáy ở epoch 25 rồi học thuộc mảng mờ trung bình, còn `cGAN+L1` tiếp tục học tốt đến epoch 170 mà **không tốn thêm latency lúc suy luận** (`17.0 ms` vì bỏ D khi infer). |
| **2. `256×256` tốt hơn `512×512` trên 715 ảnh train** | `256`: `aligned AbsRel = 0.2120`, `17.0 ms` (`59 FPS`), `1,044 MB` VRAM.<br>`512`: `aligned AbsRel = 0.2159`, `42.2 ms` (`24 FPS`, chậm **2.5×**), `1,490 MB` (+43%). | Dữ liệu có giám sát chỉ có **715 ảnh train**. Tăng độ phân giải gấp 4× diện tích & tăng Generator lên `66.99M` tham số gây **quá khớp nhẹ** (`val 80` tốt hơn `0.2948` nhưng `test 654` lại kém hơn) và tăng chi phí mạnh → **`256×256` là điểm tối ưu Pareto**. |
| **3. Cross-domain `NYU → KITTI` suy giảm mạnh** | KITTI `direct AbsRel = 0.8046` (`RMSE 17.19m`), `aligned = 0.4418`.<br>**KS-test:** `11/11` đặc trưng drift ($p < 0.002$), `pred_depth_mean` kẹt tại **`2.58 m ± 0.24 m`**. | Do Pix2Pix học từ đầu hoàn toàn trên phòng kín NYU (`[0, 10m]`), nó ghi nhớ tiên nghiệm phòng kín (*indoor prior memorization*): không thể xuất >10m, phân phối dự đoán bị co hẹp, và nhận nhầm bầu trời sáng trên KITTI thành trần nhà gần. Đây chính là lý do nhóm phải nghiên cứu các mô hình tạo sinh tiền huấn luyện (*Marigold, DepthFM, Lotus*). |

---

### 2.5. Giải thích Nhanh Ngăn xếp MLOps (Khi Giảng viên Hỏi về Kỹ thuật Hệ thống)
- **Hydra + OmegaConf (`configs/`):** Tách toàn bộ siêu tham số ra YAML phân cấp → đổi cấu hình ablation chỉ bằng 1 dòng `experiment=l1_only`, không sửa code tay, tự lưu `train_config.yaml` đảm bảo **tái lập 100%**.
- **W&B + TensorBoard + PyTorch Profiler (`train.py`):** Theo dõi loss/metric/ảnh theo thời gian thực; có cơ chế tự động fallback sang offline/TensorBoard nên không bao giờ crash khi thiếu mạng/key; PyTorch Profiler giúp soi nút thắt cổ chai giữa CPU DataLoader và GPU.
- **DVC (`dvc.yaml`):** Định nghĩa đồ thị phụ thuộc DAG 5 bước (`prepare_data → train → infer → evaluate → monitor_drift`) để chạy lại đúng phần thay đổi.
- **Colab Pro Automation CLI (`scripts/colab_sync.py` + `google-colab-cli` trong `.venv`):** Tự đóng gói source (`~168 KB`), cấp phát GPU L4, chạy train/infer/pull, xuất log thành notebook `colab_pro_run_log.ipynb` và **tự động tắt VM** (cả 3 lần train full + data chỉ hết **5.63 Compute Units**).
- **Pytest + Ruff + Pre-commit + GitHub Actions (CI / Docker / CML):**
  - `17/17` unit tests pass, độ phủ **74%** (`api/app.py` 93%, `networks.py` 95%) dùng dữ liệu tổng hợp nhẹ nên chạy CI trên GitHub không cần tải 3.4 GB dataset.
  - Pre-commit đã chứng minh hiệu quả thực tế: tự chặn file ảnh `4 MB > 2 MB` trước khi commit, giữ repo nhẹ và sạch.
  - Docker CI từng bắt lỗi thật thiếu `tqdm` trong image serving → sửa ngay bằng AST check & thêm retry `/health` 40s.
  - CML tự đọc CSV & Drift JSON để render bảng Markdown trực tiếp lên GitHub Actions Summary.
- **FastAPI + ONNX (`api/app.py`, `export_onnx.py`):** Phục vụ dự đoán HTTP với Pydantic validation, hỗ trợ nạp cả `.pt` và `.onnx`; tối ưu ONNX Runtime trên CPU đạt **tăng tốc `2.34×`** (`232.9 ms → 99.6 ms`, sai lệch tối đa `0.000002 m`) và INT8 quantization đạt **`2.26×`** (sai số trung bình chỉ `2.7 mm`).
- **KS-test Drift Monitor (`monitoring/drift_monitor.py`):** Áp dụng kiểm định phi tham số Kolmogorov–Smirnov 2 mẫu kết hợp ngưỡng kích thước hiệu ứng (`KS >= 0.15` & `p < 0.05` để tránh báo động giả khi $N$ lớn) nhằm chứng minh định lượng Covariate Shift và Prediction Drift giữa NYU và KITTI.

---

## PHẦN 3: 15 CÂU HỎI PHẢN BIỆN "KHÓ NHẰN" NHẤT & CÁCH TRẢ LỜI

### Nhóm A — Lý thuyết & Thiết kế Mô hình Pix2Pix

**Câu 1: *Tại sao nhóm chọn Pix2Pix (ra đời từ 2017) khi đã có Marigold, DepthFM, Lotus rất mạnh?***
> **Trả lời:** Nhóm chọn Pix2Pix làm đại diện cho họ **Conditional GAN huấn luyện có giám sát từ đầu** để tạo đối chiếu trọn vẹn 4 cơ chế tạo sinh (*cGAN* vs *Multi-step Diffusion* vs *Flow Matching* vs *1-step Diffusion*). Pix2Pix chứng minh rõ hai mặt đánh đổi quan trọng: **(1)** tốc độ suy luận cực nhanh chỉ **`17 ms/ảnh` (~59 FPS, ~1 GB VRAM)** và dự đoán trực tiếp được độ sâu mét trong miền đã học; nhưng **(2)** lộ rõ hạn chế về độ chính xác khi dữ liệu nhỏ (`715` ảnh) và thất bại khi cross-domain sang KITTI — từ đó làm nổi bật giá trị tri thức thị giác tiền huấn luyện của Stable Diffusion trong Marigold/DepthFM/Lotus.

**Câu 2: *Trong Pix2Pix của em, đầu vào Generator có vector nhiễu ngẫu nhiên $z$ như GAN truyền thống không?***
> **Trả lời:** Theo đúng thiết kế bài báo gốc Isola et al. (CVPR 2017), tác giả đã chứng minh mạng thường phớt lờ nhiễu $z$ gắn thêm vào đầu vào; thay vào đó, tính ngẫu nhiên nhẹ được đưa vào qua các lớp **`Dropout(0.5)` ở các tầng decoder bottleneck** của U-Net. Với bài toán ước lượng độ sâu, mục tiêu là bản đồ hình học ổn định nhất quán theo ảnh RGB nên trong suy luận em đặt `net_g.eval()` để kết quả tất định và tái lập được.

**Câu 3: *Tại sao Discriminator PatchGAN nhận 4 kênh chứ không phải 1 kênh Depth?***
> **Trả lời:** Nếu chỉ đưa 1 kênh Depth vào Discriminator (unconditional GAN), mạng $D$ chỉ học phân biệt "ảnh depth này có giống một căn phòng bất kỳ không", khiến $G$ có thể sinh ra một căn phòng đẹp nhưng **không khớp với ảnh RGB đầu vào**. Ghép 4 kênh `(RGB 3ch, Depth 1ch)` ép $D$ phải đánh giá tính nhất quán giữa cảnh RGB và cấu trúc độ sâu tương ứng trên từng patch `70×70`.

**Câu 4: *Tại sao em chọn chuẩn hóa độ sâu tuyến tính `[0, 10m] → [-1, 1]` thay vì chuẩn hóa min-max theo từng ảnh?***
> **Trả lời:** Nếu chuẩn hóa min-max theo từng ảnh, mô hình sẽ mất hoàn toàn thông tin khoảng cách tuyệt đối (một phòng rộng 8m và một góc bàn sâu 2m đều bị kéo về `[-1, 1]`). Dùng dải cố định `[0, 10m]` đúng theo tầm hoạt động tối đa của cảm biến Kinect trên NYU Depth v2 giúp Pix2Pix học trực tiếp **độ sâu mét tuyệt đối (`metric_depth`)**, sau đó vẫn chấm thêm chế độ `aligned` để so công bằng với các mô hình tạo sinh *affine-invariant*.

**Câu 5: *Tại sao `L1-only` lại có Train L1 thấp hơn (`0.0307` vs `0.0322`) nhưng kết quả Validation và Test lại kém hơn `cGAN + L1`?***
> **Trả lời:** Vì `L1-only` chỉ tối ưu trực tiếp một mục tiêu duy nhất là sai số $L_1$ trên tập train nên dễ hạ Train L1 xuống sâu hơn, nhưng lại hội tụ sớm vào nghiệm trung bình mờ (*over-smoothing*) và bắt đầu quá khớp từ **epoch 25** (`val AbsRel = 0.3101`, tới epoch 200 tăng thành `0.3151`). Trong khi đó, nhánh PatchGAN ép biên vật thể phải sắc nét và chân thực cục bộ, đóng vai trò như một **thành phần điều chuẩn (regularizer)** giúp `cGAN + L1` tiếp tục cải thiện tổng quát hóa đến **epoch 170** và thắng `L1-only` trên cả NYU Test (`direct AbsRel`: `0.2846` vs `0.3033`) lẫn chất lượng biên trực quan.

**Câu 6: *Tại sao tăng độ phân giải lên `512×512` lại cho kết quả test hơi kém hơn `256×256`? Có phải do train ít epoch hơn (`150` vs `200`) không?***
> **Trả lời:** Có 2 nguyên nhân kết hợp, nhưng nguyên nhân chính là **nút thắt dữ liệu có giám sát (`715` ảnh train)**: khi nhìn vào đường cong hội tụ (`pix2pix_training_curves.png`), bản `512×512` đã chạm đáy trên tập validation nội bộ từ **epoch 105** (`val AbsRel = 0.2948`) rồi bắt đầu tăng nhẹ đến epoch 150 (`0.3037`) — tức là nó **đã hội tụ và bắt đầu quá khớp nhẹ**, chứ không phải chưa kịp học. Vì `UNet-512` có tới `66.99M` tham số (+23%) trên không gian điểm ảnh gấp 4 lần nên cần nhiều dữ liệu hơn để phát huy ưu thế; trên 715 ảnh NYU, `256×256` đạt cân bằng tốt nhất giữa tổng quát hóa, tốc độ (`2.5×` nhanh hơn) và VRAM (`-30%`).

---

### Nhóm B — Dữ liệu, Giao thức Đánh giá & Kết quả Thực nghiệm

**Câu 7: *Làm sao nhóm đảm bảo không bị rò rỉ dữ liệu test (data leakage) khi huấn luyện Pix2Pix?***
> **Trả lời:** Thứ nhất, script `prepare_data.py` có câu lệnh `assert` kiểm tra giao giữa `trainNdxs` (795) và `testNdxs` (654) của Eigen Split bằng rỗng (`0` ảnh trùng). Thứ hai, thay vì dùng tập test để theo dõi chọn `best.pt`, em đã tách nội bộ tập train thành **`715` ảnh train / `80` ảnh val** cố định với `seed=42`, đồng thời có `assert` chống trùng trong `train.py`. Toàn bộ `654` ảnh NYU test chỉ được dùng duy nhất 1 lần lúc chấm điểm cuối bằng `eval/evaluate.py`.

**Câu 8: *Tại sao trên NYU Test, `direct AbsRel = 0.2846` nhưng sau khi `aligned` lại giảm mạnh xuống `0.2120` (và $\delta_1$ tăng từ `52.3%` lên `68.7%`)?***
> **Trả lời:** Sự chênh lệch `~0.07` AbsRel này cho thấy một đặc điểm rất rõ của bài toán ước lượng độ sâu từ một ảnh đơn: Pix2Pix dự đoán **cấu trúc tương đối (vật nào gần hơn, vật nào xa hơn)** khá tốt, nhưng khó xác định chính xác tuyệt đối hệ số phóng đại toàn cục (*global scale ambiguity*) khi ánh sáng hoặc góc rộng camera thay đổi giữa các phòng. Phép căn chỉnh Scale/Shift loại bỏ sai số thang đo toàn cục đó và giúp so sánh công bằng với Marigold, DepthFM, Lotus.

**Câu 9: *Trên ảnh KITTI có 78.7% pixel bằng 0, nếu quên lọc pixel 0 thì chuyện gì xảy ra?***
> **Trả lời:** Trong công thức $\text{AbsRel} = \frac{1}{N}\sum \frac{|d_i - \hat{d}_i|}{d_i}$, nếu không lọc $d_i > 0.001$, phép chia cho `0` sẽ lập tức sinh ra **`inf` / `NaN`** phá hỏng toàn bộ metric, còn `RMSE` sẽ phạt sai vì coi bầu trời cách camera 0 mét. Trong `eval/evaluate.py`, em luôn kết hợp đồng thời vùng cắt chuẩn **Garg Crop** và điều kiện $0.001 < d_{gt} < 80.0\text{ m}$ (cộng `np.isfinite`), và đã viết unit test kiểm chứng riêng cho trường hợp ảnh KITTI thưa có bầu trời bằng `0`.

**Câu 10: *Tại sao em dùng cửa sổ trượt ngang (sliding window) cho KITTI thay vì resize thẳng, và nó có khắc phục được domain shift không?***
> **Trả lời:** Cửa sổ trượt vuông `375×375` với trộn mượt cosine giải quyết triệt để **biến dạng hình học tỷ lệ khung hình** (tránh ép ảnh `3.31:1` thành hình vuông `1:1`), nhưng **không thể giải quyết bản chất domain shift** về ngữ nghĩa cảnh (từ phòng kín 1–10m sang đường phố 5–80m có bầu trời). Chính vì đã loại bỏ được lỗi ép méo khung hình mà kết quả `aligned AbsRel = 0.4418` phản ánh trung thực hạn chế nội tại của supervised cGAN khi chuyển miền.

**Câu 11: *Bộ dữ liệu `nyu_ablation_100.txt` được chọn thế nào? Có đại diện cho tập 654 test không?***
> **Trả lời:** Tập `100` ảnh được lấy mẫu ngẫu nhiên không lặp từ `654` ảnh NYU Test với `seed=42` cố định và lưu vào Git để cả 4 thành viên đánh giá ablation trên đúng cùng 100 ảnh đó. Kết quả thực nghiệm cho thấy độ đại diện rất sát: trên `pix2pix_nyu_256`, `aligned AbsRel` trên 100 ảnh là **`0.2031`** so với **`0.2120`** trên toàn bộ 654 ảnh (`δ₁`: `0.6959` vs `0.6872`).

---

### Nhóm C — Kỹ thuật MLOps & Triển khai Hệ thống

**Câu 12: *Tại sao dự án môn học 1 tuần mà em tích hợp nhiều công cụ MLOps như Hydra, Pytest, Docker, ONNX, Drift Monitor vậy? Có bị dư thừa không?***
> **Trả lời:** Mọi thành phần đều giải quyết một vấn đề thực tế trực tiếp của đồ án chứ không làm hình thức:
> - **Hydra + `colab_sync.py`:** Giúp chạy tái lập 3 thí nghiệm trên Colab Pro chỉ bằng 1 dòng lệnh và tự tắt VM (chỉ tốn `5.63` Compute Units).
> - **Pytest + CI/Docker:** Đã bắt được lỗi thật trước khi bàn giao (lỗi thiếu thư viện `tqdm` làm crash container serving và lỗi file ảnh vượt `2 MB` qua `pre-commit`).
> - **ONNX Runtime:** Biến mô hình Pix2Pix chạy được `~10 FPS` ngay trên CPU laptop bình thường (tăng tốc `2.34×`) phục vụ trực tiếp cho ứng dụng Demo.
> - **KS-test Drift Monitor:** Cung cấp bằng chứng thống kê định lượng (`11/11` đặc trưng drift) giải thích khoa học cho hiện tượng giảm chất lượng trên KITTI ngay trong báo cáo chuyên môn.

**Câu 13: *Tại sao ONNX INT8 Quantization (`102.9 ms`) trên CPU máy em không nhanh hơn ONNX FP32 (`99.6 ms`)?***
> **Trả lời:** Một nhận xét thực tế rất hay: kiến trúc Pix2Pix U-Net sử dụng nhiều lớp `ConvTranspose2d` (tích chập chuyển vị) và chuẩn hóa `BatchNorm`, trong khi `quantize_dynamic` của ONNX Runtime chủ yếu lượng tử hóa động các toán tử `MatMul`/`Conv` nhất định và phải chèn thêm các bước `QuantizeLinear / DequantizeLinear` giữa các tầng. Do đó trên CPU x86 không tối ưu riêng VNNI cho `ConvTranspose2d`, chi phí chuyển đổi INT8↔FP32 bù trừ phần tăng tốc tính toán; tuy nhiên nó vẫn nhanh hơn PyTorch FP32 **`2.26×`** với sai số trung bình chỉ **`2.7 mm`**. Để tối ưu INT8 sâu hơn cần dùng **Static Quantization** (hiệu chuẩn trên tập calibration NYU) hoặc chạy trên TensorRT GPU.

**Câu 14: *Trong `drift_monitor.py`, tại sao em dùng kiểm định KS 2 mẫu kết hợp cả `p < 0.05` VÀ `KS >= 0.15`?***
> **Trả lời:** Theo lý thuyết giám sát dữ liệu (Bài giảng 7 — *"Not all shifts are equal"*), khi cỡ mẫu lớn ($n = 200$ hoặc hàng nghìn ảnh), một sai khác cực nhỏ không đáng kể về mặt thực tế vẫn có thể cho `p-value < 0.05`. Việc kết hợp thêm ngưỡng kích thước hiệu ứng (`ks_threshold = 0.15`) giúp tránh báo động giả (*false alarm*), chỉ cảnh báo khi phân phối thực sự dịch chuyển có ý nghĩa — ví dụ giữa NYU và KITTI, các giá trị `KS` đạt từ `0.38` đến `1.00`, khẳng định dịch chuyển miền rất mạnh.

**Câu 15: *Làm sao nhóm đảm bảo công bằng tốc độ (Latency/VRAM) khi em train trên Colab Pro GPU `L4` còn các bạn khác có thể chạy trên `T4`?***
> **Trả lời:** File `perf.json` bắt buộc ghi rõ trường `"gpu_name"` (ví dụ `"NVIDIA L4"`). Em đã lưu rõ thông số này trong bảng CSV và thống nhất trong kế hoạch nhóm: ở bước tổng hợp cuối kỳ trước khi vẽ biểu đồ Pareto, nhóm sẽ chạy lại đo tốc độ suy luận trên `nyu_ablation_100` của cả 5 mô hình trên **cùng một loại GPU duy nhất** (ví dụ cùng trên `L4` hoặc cùng trên `T4`) để so sánh công bằng tuyệt đối.

---

## PHẦN 4: KỊCH BẢN NÓI 3 PHÚT (PHẦN TRÌNH BÀY CÁ NHÂN CỦA ĐỨC)

> *"Em là Hoàng Trần Minh Đức, phụ trách 4 đầu việc chính trong Nhóm 2: xây dựng pipeline dữ liệu chuẩn dùng chung, viết hệ thống đánh giá thống nhất, trực tiếp triển khai Phương án 1 Pix2Pix và thiết lập hạ tầng kỹ thuật MLOps cho repo nhóm.*
>
> *Về dữ liệu và đánh giá, em đã hoàn tất tiền xử lý NYU Depth v2 (fix lỗi đảo trục HDF5 `h5py`, tách chặt nội bộ 715 train / 80 val để giữ sạch 654 ảnh Eigen Test) và KITTI Eigen Test 652 ảnh uint16 gốc, kèm script `evaluate.py` thống nhất cho cả 3 không gian đầu ra `depth`, `disparity` và `metric_depth`.*
>
> *Về mô hình Pix2Pix, em đã cài đặt đầy đủ U-Net Generator và PatchGAN 70×70, huấn luyện trọn vẹn 3 cấu hình trên GPU NVIDIA L4 gồm bản chính `cGAN+L1 256×256` và 2 bản ablation `L1-only` và `512×512`. Kết quả cho thấy 3 phát hiện rõ rệt: (1) nhánh PatchGAN vừa làm biên vật thể sắc nét hơn vừa giúp tránh quá khớp sớm (giảm 6.2% AbsRel direct so với L1-only); (2) trên 715 ảnh train, `256×256` tối ưu hơn `512×512` cả về độ chính xác lẫn tốc độ — chỉ mất `17 ms/ảnh` (~59 FPS) và `1 GB VRAM`; và (3) khi chạy cross-domain sang KITTI, dù đã dùng cửa sổ trượt ngang chống méo ảnh, sai số vẫn tăng cao (`aligned AbsRel = 0.44`) do dịch chuyển miền mạnh — được em chứng minh định lượng bằng kiểm định KS-test (11/11 đặc trưng dịch chuyển, độ sâu dự đoán bị kẹt quanh 2.58m).*
>
> *Cuối cùng, toàn bộ mã nguồn đã được chuẩn hóa MLOps trên GitHub với Hydra configs, 17/17 unit tests (độ phủ 74%), GitHub Actions CI/Docker/CML, FastAPI và xuất ONNX tăng tốc 2.34× trên CPU. Bước tiếp theo em sẽ hoàn thiện Demo Gradio + 3D Point Cloud và tổng hợp bảng so sánh cuối cùng khi 3 bạn còn lại hoàn tất xuất dự đoán Marigold, DepthFM, Lotus và Depth Anything V2."*
