# BẢNG ĐỐI SOÁT SỐ LIỆU THỰC ĐO (EVIDENCE INDEX) — NHÓM 6 MLOPS

Toàn bộ các tệp trong thư mục này đều là **tệp kết quả đo trực tiếp từ hệ thống (không còn bất kỳ con số ngoại suy/ước lượng nào)** để bạn rà soát nhanh từng bảng biểu và hình ảnh khi hoàn thiện báo cáo & slide MLOps.

---

## 1. Bảng ánh xạ Từng Nhóm Số liệu → Tệp Bằng chứng Gốc

| STT | Tệp bằng chứng trong `evidence/` | Số liệu cốt lõi xác thực bên trong |
| :-: | :--- | :--- |
| `01` | [01_training_summary_all_runs.json](01_training_summary_all_runs.json) | Trích trực tiếp từ 3 tệp `checkpoints/*/history.csv`:<br>• `pix2pix_nyu_256`: `batch=16`, `200 ep`, **`18.06 phút`**, best ep **`170`** (`val_abs_rel=0.30521`)<br>• `pix2pix_nyu_256_l1only`: `batch=16`, `200 ep`, **`17.55 phút`**, best ep **`25`** (`val_abs_rel=0.31005`)<br>• `pix2pix_nyu_512`: `batch=8`, **`150 ep`**, **`41.07 phút`**, best ep **`105`** (`val_abs_rel=0.29480`) |
| `02` | [02_colab_finops_l4.json](02_colab_finops_l4.json) | Trích sạch từ `colab.log` & `colab_pro_run_log.ipynb`: **NVIDIA L4 (24 GB)**, **PyTorch `2.14.1+cu130`**, phiên 06/12/2026: `195.0805 → 189.4512 CU` = **`5.63 CU`** |
| `03` | [03_pix2pix_all_ablation.csv](03_pix2pix_all_ablation.csv) | Toàn bộ 18 dòng metric trên **NYU `654`**, **Ablation `100`**, **KITTI `652`** (`direct` & `aligned`) + GPU L4 Latency & Peak VRAM:<br>• `256 cGAN+L1`: NYU aligned `0.2120 / 0.6601 m / 68.72%`, KITTI aligned `0.4418 / 9.1443 m / 35.18%`, `16.97 ms`, `1,043.90 MB`<br>• `256 L1-only`: NYU aligned `0.2140 / 0.6636 m / 67.60%`, `16.92 ms`, `1,022.79 MB`<br>• `512 cGAN+L1`: NYU aligned `0.2159 / 0.6728 m / 68.19%`, `42.20 ms`, `1,490.33 MB` |
| `04` | [04_onnx_benchmark_parity.json](04_onnx_benchmark_parity.json) | Kết quả gốc của `export_onnx.py` kiểm chứng sai số số học khi xuất ONNX:<br>• PyTorch FP32 `232.91 ms` (`4.29 FPS`) → ONNX FP32 **`99.58 ms`** (**`10.04 FPS`**, **`2.34×`**, **`max diff = 2 × 10⁻⁶ m` = `2 µm`**)<br>• ONNX INT8 Dyn. `102.85 ms` (`9.72 FPS`, `151.79 MB`, **`mean diff = 2.7 mm`**) |
| `05` | [05_cpu_latency_all_versions.json](05_cpu_latency_all_versions.json) | **Đo trực tiếp đồng bộ cả 5 tạo tác trên CPU `Intel Core i5-13400F` (`10C/16T`, `torch 2.15.0+cpu`, `ort 1.32.0`, `n_warmup=3`, `n_runs=15`) — ĐÃ THAY HOÀN TOÀN SỐ NGOẠI SUY `579.0 ms`:**<br>• `v1_l1only_pt`: **`145.61 ms`** (`p95=180.76 ms`, `6.87 FPS`)<br>• `v2_cgan_l1_pt`: **`164.95 ms`** (`p95=205.16 ms`, `6.06 FPS`)<br>• **`v2_cgan_l1_onnx_fp32`**: **`45.67 ms`** (`p95=52.33 ms`, **`21.90 FPS`**, **`3.61×` vs PyTorch**)<br>• `v2_cgan_l1_onnx_int8`: **`46.68 ms`** (`p95=50.22 ms`, `21.42 FPS`)<br>• `v3_cgan_l1_512_pt`: **`332.72 ms`** (`p95=395.05 ms`, `3.01 FPS`) |
| `06` | [06_registry_state_and_gate.json](06_registry_state_and_gate.json) | Trạng thái thật của `configs/registry.json` + kết quả chạy cổng `evaluate_challenger('v3_cgan_l1_512_pt')`: **`promoted: false`** dựa trên số đo thực tế (`332.72 ms > 150 ms SLA`, giảm $\delta_1$, tăng `AbsRel`) |
| `07` | [07_drift_nyu_train_vs_kitti_test.json](07_drift_nyu_train_vs_kitti_test.json) + [PNG](07_drift_nyu_train_vs_kitti_test.png) | Kiểm định KS-Test `n=200` mỗi tập: **`8/8` đặc trưng đầu vào bị trôi** (`aspect_ratio`: `1.333 → 3.311`, $D_{\text{KS}} = 1.000$) |
| `08` | [08_drift_pix2pix_nyu_test_vs_kitti_test.json](08_drift_pix2pix_nyu_test_vs_kitti_test.json) + [PNG](08_drift_pix2pix_nyu_test_vs_kitti_test.png) | Kiểm định KS-Test đầu vào + đầu ra: **`11/11` đặc trưng bị trôi**, chứng minh **Prediction Collapse** (`pred_depth_mean` kẹt **`2.58 ± 0.24 m`**, `p95 = 3.90 m`) |
| `09` | [09_traffic_replay_scenarios.json](09_traffic_replay_scenarios.json) | Chạy thực tế `scripts/replay_traffic.py` trên ONNX `@champion`: `S0` (`0/5 = 0%`, `45.87 ms`), `S1` (`5/5 = 100%`, `47.90 ms`), `S2` (`5/5 = 100%`, `41.86 ms`) |
| `10` | [10_pytest_coverage_and_ci.txt](10_pytest_coverage_and_ci.txt) | Log chạy thật nguyên văn: **`ruff check` = 0 lỗi**, **`pytest --cov` = `20/20 PASSED`, `77%` coverage** (`api/logger.py 100%`, `api/app.py 99%`, `networks.py 95%`, `train.py 79%`, `registry.py 78%`, `drift_monitor.py 73%`) + 3 link **GitHub Actions SUCCESS** (`fb0a34a`) |

---

## 2. Hình ảnh Kỹ thuật Sẵn sàng Chèn vào Báo cáo LaTeX / Slide

| Tệp hình ảnh | Gợi ý vị trí chèn trong báo cáo `MLops.pdf` |
| :--- | :--- |
| [15_fig1_mlops_architecture.png](15_fig1_mlops_architecture.png) | Chương 1 / Chương 3: Sơ đồ kiến trúc MLOps 5 tầng đầu-cuối |
| [12_data_sanity_check.png](12_data_sanity_check.png) | **Thay chỗ trống Hình 3:** Kiểm tra toàn vẹn dữ liệu NYU & KITTI |
| [13_pix2pix_kitti_cross_domain.png](13_pix2pix_kitti_cross_domain.png) | **Thay Hình 2 (ảnh nhầm Object Detection):** Trực quan KITTI Eigen Test & kết quả cross-domain |
| [11_pix2pix_training_curves.png](11_pix2pix_training_curves.png) | Hình 4: Đường cong hội tụ 3 cấu hình Pix2Pix |
| [14_pix2pix_qualitative_comparison.png](14_pix2pix_qualitative_comparison.png) | So sánh trực quan chất lượng dự đoán giữa 3 cấu hình ablation trên NYU |
| [17_fig3_onnx_benchmark.png](17_fig3_onnx_benchmark.png) | **Thay chỗ trống Hình 5:** Đối chuẩn PyTorch CPU vs ONNX Runtime FP32 / INT8 |
| [08_drift_pix2pix_nyu_test_vs_kitti_test.png](08_drift_pix2pix_nyu_test_vs_kitti_test.png) | **Thay chỗ trống Hình 6:** Phân phối 11/11 đặc trưng KS-Test Drift & Prediction Collapse |
| [16_fig2_code_coverage.png](16_fig2_code_coverage.png) | Biểu đồ kiểm thử tự động & độ phủ mã nguồn (**đã đồng bộ mới nhất `20/20 PASSED`, `77%`**) |
| [18_mlops_references.bib](18_mlops_references.bib) | File BibTeX 6 tài liệu tham khảo chuẩn môn MLOps (chép thẳng vào Overleaf/Typst) |

---

## 3. Bằng chứng Chạy Vận hành Sống trên Docker Compose (`live_demo/`)

Toàn bộ luồng trong `huong_dan_trien_khai_pix2pix.md` đã được **chạy sống thực tế** trên Docker Desktop (`v28.5.1`) với đủ 3 container `depth-estimation-api`, `depth-prometheus`, `depth-grafana` (`2026-12-20 00:26–00:29+07:00`) và lưu trọn bộ tại [live_demo/](live_demo/):

| Tệp trong `live_demo/` | Kết quả thực tế ghi nhận từ container sống |
| :--- | :--- |
| [checkpoint_sha256.json](live_demo/checkpoint_sha256.json) | SHA-256 của `best.pt`, `generator.onnx` (`FAE1D61F...`), `generator.onnx.data` (`EE038A46...`) tại commit `378a060` |
| [health.json](live_demo/health.json) | `status="ok"`, `backend="onnx"`, `device="cpu"`, `image_size=256`, **`checkpoint_loaded=true`** |
| [nyu_prediction.json](live_demo/nyu_prediction.json) + [nyu_depth.png](live_demo/nyu_depth.png) | Ảnh thật `data/nyu_v2/test/00000.png`: `latency=78.86 ms`, `mean_m=3.1717 m`, **`warnings=[]`** |
| [kitti_prediction.json](live_demo/kitti_prediction.json) + [kitti_depth.png](live_demo/kitti_depth.png) | Ảnh thật KITTI `...0000000006.png`: `latency=49.42 ms`, `mean_m=2.2409 m`, cảnh báo **`Wide aspect ratio (3.31 > 1.80)`** |
| [traffic_replay_live_http.json](live_demo/traffic_replay_live_http.json) | Chế độ **`mode="live_http"`**: `S0` (`8` ảnh thật NYU: **`0/8`**, `80.23 ms`), `S1` (`8` ảnh thật KITTI: **`8/8`**, `85.02 ms`), `S2` (`8` ảnh ánh sáng: **`8/8`**, `63.18 ms`) |
| [reload_response.json](live_demo/reload_response.json) | `POST /reload {"alias":"champion"}` thành công không downtime: `model_version="v2_cgan_l1_onnx_fp32 (@champion)"`, `reload_count=1` |
| [metrics.json](live_demo/metrics.json) + [prometheus_targets.json](live_demo/prometheus_targets.json) | `total_requests=38`, `avg_latency_ms=72.0`, `p95_latency_ms=99.84`, `wide_aspect_requests=13`, `reload_count=1`; Prometheus target **`health="up"`** |
| [grafana_dashboard_live.png](live_demo/grafana_dashboard_live.png) | **Ảnh chụp màn hình thật Grafana Dashboard live** hiển thị đủ `38` requests, `25` warnings, `1` reload, biểu đồ `p50/p95` latency & drift theo loại (**dùng trực tiếp cho Hình 6 của báo cáo Typst!**) |
| [predictions_tail_15.jsonl](live_demo/predictions_tail_15.jsonl) | 15 bản ghi cuối trong tổng `38` dòng log `logs/predictions.jsonl` ghi bền vững trên host |
