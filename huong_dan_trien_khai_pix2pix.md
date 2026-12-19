# Triển khai và kiểm chứng Pix2Pix bằng Docker và FastAPI

Tài liệu này tổng hợp kết quả đã lưu của dự án ước lượng độ sâu và hướng dẫn tái lập luồng từ checkpoint huấn luyện trên NYU đến API chạy ONNX Runtime trên CPU. Mã triển khai nằm tại `D:\hoctap\depth_estimation_project`. Báo cáo Typst nằm tại `D:\hoctap\Report_Project_III`.

## 1. Kết quả đã có và phần cần bổ sung vào báo cáo

| Nội dung | Kết quả đã có | Dẫn chứng cần bổ sung vào báo cáo |
|---|---|---|
| Huấn luyện và chọn checkpoint | Báo cáo mô tả chọn `best.pt` trên tập validation NYU. KITTI dùng để đánh giá chuyển miền. | Ghi tên cấu hình, commit huấn luyện và SHA-256 của checkpoint thực sự dùng để triển khai. |
| So sánh PyTorch và ONNX | Có JSON benchmark và phần so sánh trong mục “Đánh giá phục vụ và tối ưu suy luận”. | Dẫn cả JSON và script để người đọc kiểm tra số liệu và phương pháp. |
| Docker và FastAPI | Có Dockerfile, Compose, các endpoint và smoke test Docker. | Lưu phản hồi `/health` xác nhận đã nạp ONNX, cùng kết quả `/predict` trên container. |
| Prometheus và Grafana | Đã có cấu hình scrape, datasource và dashboard. Mục giám sát trong Typst có khung hình dashboard. | Chụp dashboard có dữ liệu từ lần chạy HTTP và ghi khoảng thời gian quan sát. |
| Traffic replay và KS-test | Có kết quả replay S0/S1/S2 và kiểm định NYU–KITTI trong thư mục monitoring. | Tách bảng cảnh báo theo request và kết quả kiểm định theo phân phối. Ghi chế độ chạy và nguồn ảnh. |
| Kiểm thử | Báo cáo nguồn ghi 20/20 ca đạt, độ phủ 77%, trên commit `fb0a34a`. Mã có 17 hàm test, mở rộng thành 20 ca qua tham số hóa. | Nếu dùng sơ đồ kiến trúc ghi 17/17, đồng bộ với bộ kiểm thử hoặc ghi rõ phiên bản minh họa. |

Bố cục đề xuất cho [báo cáo Typst](./content/model_evaluation.typ) gồm bảng benchmark và dẫn chứng HTTP ở mục “Đánh giá phục vụ và tối ưu suy luận”, bảng replay cùng hình dashboard ở mục “Giám sát vận hành và drift”, và kết quả pytest ở mục “Đánh giá dây chuyền kiểm thử”. [Docker smoke test](../depth_estimation_project/.github/workflows/docker.yml) · [Báo cáo MLOps nguồn](../depth_estimation_project/reports/mlops/Nhom6_20250792E-20251084E-20250756E-20225361_BaoCao_MLOps.md)

### Benchmark suy luận CPU đã lưu

| Backend | Độ trễ trung bình (ms/ảnh) | FPS quy đổi | Tăng tốc so với PyTorch FP32 |
|---|---:|---:|---:|
| PyTorch FP32 | 232,91 | 4,29 | 1,00× |
| ONNX Runtime FP32 | 99,58 | 10,04 | 2,34× |
| ONNX Runtime INT8 động | 102,85 | 9,72 | 2,26× |

Phép đo dùng cùng tensor ngẫu nhiên ở batch 1, kích thước 256 × 256. Script mặc định chạy 3 lượt làm nóng và 15 lượt đo. FPS bằng 1.000 chia cho độ trễ trung bình tính bằng ms. INT8 mất thêm 3,27 ms/ảnh so với ONNX FP32 trong lần đo này. Độ lệch tuyệt đối so với PyTorch trên tensor thử là cực đại 2 µm với FP32 và trung bình 2,7 mm với INT8. Chất lượng dự đoán độ sâu cần được chấm riêng trên tập có nhãn. Muốn so sánh dung lượng triển khai, cộng kích thước tệp ONNX và các tệp trọng số ngoài mà mô hình tham chiếu. [JSON benchmark](../depth_estimation_project/eval/results/onnx_benchmark.json) · [Script export](../depth_estimation_project/models/pix2pix/export_onnx.py)

### Kết quả giám sát đã lưu

| Kịch bản | Request có cảnh báo | Cảnh báo quan sát được |
|---|---:|---|
| S0 · Trong phân phối | 0/5 | Không có |
| S1 · Ảnh góc rộng | 5/5 | Tỷ lệ khung hình vượt 1,8 |
| S2 · Thay đổi ánh sáng | 5/5 | Thiếu sáng hoặc cháy sáng |

Replay đã lưu chạy `in_process` với ONNX CPU và dùng `wide_mode=resize`. Script ưu tiên ảnh NYU/KITTI nếu có và có thể dùng ảnh tổng hợp khi thiếu dữ liệu. JSON không ghi nguồn ảnh từng request. S2 dùng ảnh tổng hợp. [Kết quả replay](../depth_estimation_project/monitoring/reports/traffic_replay_scenarios.json) · [Script replay](../depth_estimation_project/scripts/replay_traffic.py)

Kiểm định KS ngoại tuyến phát hiện drift ở 11/11 đặc trưng khi so sánh 200 mẫu NYU test với 200 mẫu KITTI test, với ngưỡng `D ≥ 0,15` và `p < 0,05`. Cảnh báo trực tuyến của API áp dụng ngưỡng riêng trên từng ảnh, gồm tỷ lệ khung hình trên 1,8, độ sáng dưới 0,18 hoặc trên 0,85. [Kết quả KS-test](../depth_estimation_project/monitoring/reports/drift_pix2pix_nyu_test_vs_pix2pix_kitti_test.json) · [Mã kiểm định](../depth_estimation_project/monitoring/drift_monitor.py) · [Mã API](../depth_estimation_project/api/app.py)

## 2. Chuẩn bị checkpoint và xuất ONNX

Mở PowerShell tại thư mục mã nguồn. Khởi động Docker Desktop, kiểm tra Docker Compose và kích hoạt môi trường Python của dự án có PyTorch, ONNX, ONNX Runtime và HTTPX.

~~~powershell
Set-Location D:\hoctap\depth_estimation_project
docker version
docker compose version

New-Item -ItemType Directory -Force .\checkpoints\pix2pix_nyu_256, .\logs\demo | Out-Null
~~~

Đặt checkpoint đã train vào `checkpoints\pix2pix_nyu_256\best.pt`. Nếu tải từ Colab hoặc một máy khác, lưu kèm cấu hình thí nghiệm và commit nguồn. Các lệnh sau giả định dùng checkpoint cấu hình 256 × 256.

~~~powershell
$checkpoint = '.\checkpoints\pix2pix_nyu_256\best.pt'
$onnxModel = '.\checkpoints\pix2pix_nyu_256\generator.onnx'

if (-not (Test-Path -LiteralPath $checkpoint -PathType Leaf)) {
    throw "Thiếu checkpoint đã huấn luyện tại $checkpoint"
}

Get-FileHash -Algorithm SHA256 $checkpoint |
    ConvertTo-Json | Set-Content -Encoding utf8 .\logs\demo\checkpoint_sha256.json

python -m models.pix2pix.export_onnx `
    --checkpoint $checkpoint `
    --image-size 256 `
    --output $onnxModel `
    --runs 15 `
    --report-json .\logs\demo\onnx_benchmark_local.json

if ($LASTEXITCODE -ne 0) { throw 'Xuất ONNX thất bại.' }
~~~

Kiểm tra đường dẫn checkpoint vì exporter có thể khởi tạo mô hình mới khi không tìm thấy tệp. Khi di chuyển mô hình, giữ mọi tệp trọng số ngoài cạnh tệp ONNX theo đúng vị trí tương đối mà exporter tạo. Nếu đã có bản ONNX xuất từ đúng checkpoint, có thể dùng bản đó cho bước triển khai. [Mã xuất ONNX](../depth_estimation_project/models/pix2pix/export_onnx.py)

## 3. Chạy API trong Docker và xác nhận mô hình đã nạp

~~~powershell
docker compose up -d --build api
docker compose ps
docker compose logs --tail 80 api

$baseUrl = 'http://127.0.0.1:8000'
$health = Invoke-RestMethod "$baseUrl/health"
$health | ConvertTo-Json -Depth 5 |
    Set-Content -Encoding utf8 .\logs\demo\health.json

if (-not $health.checkpoint_loaded -or $health.backend -ne 'onnx') {
    throw 'API chưa nạp mô hình ONNX đã xuất.'
}

$health | Format-List
~~~

Nếu API đang khởi động, xem log rồi thử lại `/health`. Compose mount `./checkpoints` vào `/app/checkpoints` ở chế độ chỉ đọc và mặc định nạp `/app/checkpoints/pix2pix_nyu_256/generator.onnx`. Kiểm tra `backend=onnx`, `checkpoint_loaded=true`, `device=cpu`, `image_size=256` và đường dẫn checkpoint. Khi thiếu mô hình, API có thể vẫn trả HTTP 200 cùng `checkpoint_loaded=false`. [Compose](../depth_estimation_project/docker-compose.yml) · [Dockerfile](../depth_estimation_project/Dockerfile) · [API](../depth_estimation_project/api/app.py)

## 4. Chạy demo NYU và KITTI qua cùng API

Có thể thử trực tiếp qua Swagger tại `http://127.0.0.1:8000/docs`. Chọn `POST /predict`, tải ảnh vào trường multipart `file`, đặt `wide_mode=resize` và `return_png=true`. Backend ONNX hiện xử lý ảnh bằng resize và trả chế độ thực tế qua `wide_mode_used`.

Dùng các lệnh sau để lưu cả bản đồ màu và thông tin dự đoán. Thay hai đường dẫn ví dụ bằng ảnh RGB thật.

~~~powershell
$images = @{
    nyu   = 'D:\du-lieu\nyu_sample.jpg'
    kitti = 'D:\du-lieu\kitti_sample.jpg'
}

foreach ($sample in $images.GetEnumerator()) {
    $path = (Resolve-Path -LiteralPath $sample.Value -ErrorAction Stop).Path
    $response = curl.exe -fsS -F "file=@$path" `
        "$baseUrl/predict?wide_mode=resize&return_png=true"

    if ($LASTEXITCODE -ne 0) { throw "Suy luận thất bại với ảnh $($sample.Key)." }

    $result = ($response -join "`n") | ConvertFrom-Json
    $result |
        Select-Object backend, model_version, latency_ms, wide_mode_used, input_features, depth_stats, drift_warnings |
        ConvertTo-Json -Depth 8 |
        Set-Content -Encoding utf8 ".\logs\demo\$($sample.Key)_prediction.json"

    if ($result.colormap_png_b64) {
        $output = Join-Path (Resolve-Path .\logs\demo).Path "$($sample.Key)_depth.png"
        [IO.File]::WriteAllBytes($output, [Convert]::FromBase64String($result.colormap_png_b64))
    }
}
~~~

Ảnh KITTI là minh họa zero-shot chuyển miền khi dùng nguyên checkpoint train trên NYU và không dùng KITTI để tinh chỉnh hoặc chọn mô hình. Để kết luận về chất lượng, chạy suy luận và chấm trên KITTI Eigen Test. Ghi rõ giao thức chấm và việc có căn chỉnh scale/shift theo ground truth hay không. [Suy luận checkpoint](../depth_estimation_project/models/pix2pix/infer.py) · [Chấm độ sâu](../depth_estimation_project/eval/evaluate.py)

## 5. Chạy traffic replay qua HTTP và thu thập dữ liệu Grafana

Khởi động Prometheus và Grafana trước khi gửi traffic để có dữ liệu cho biểu đồ theo cửa sổ thời gian. Prometheus lấy dữ liệu từ `api:8000/metrics/prometheus` mỗi 5 giây. Có thể xem trạng thái target tại `http://127.0.0.1:9090/targets`.

~~~powershell
docker compose up -d prometheus grafana
docker compose ps
~~~

Khi target API đã ở trạng thái `UP`, chạy replay qua API đang phục vụ trong container. Ghi sang tệp mới để giữ kết quả `in_process` đã lưu trong repo.

~~~powershell
python scripts/replay_traffic.py `
    --url $baseUrl --count 5 `
    --output .\logs\demo\traffic_replay_live_http.json

if ($LASTEXITCODE -ne 0) { throw 'Traffic replay thất bại.' }

Invoke-RestMethod "$baseUrl/metrics" |
    ConvertTo-Json -Depth 5 | Set-Content -Encoding utf8 .\logs\demo\metrics.json

Get-Content .\logs\predictions.jsonl -Tail 15
~~~

Trong JSON mới, kiểm tra `mode=live_http` và `service_health.checkpoint_loaded=true`. Nếu cần minh chứng dùng ảnh thật, xác nhận thư mục dữ liệu và lưu danh sách ảnh đã gửi. Chụp Grafana tại `http://127.0.0.1:3000` trong khoảng thời gian chạy replay. Dashboard có tổng request, tổng cảnh báo, độ sâu trung bình của dự đoán gần nhất, số lượt reload, latency p50/p95 và cảnh báo theo loại. Latency của panel histogram tính bằng giây. Panel reload đếm số lượt gọi thành công. Kiểm chứng tính liên tục khi reload cần gửi request đồng thời và ghi tỷ lệ lỗi cùng độ trễ trong lúc đổi mô hình. [Prometheus](../depth_estimation_project/deploy/prometheus/prometheus.yml) · [Dashboard JSON](../depth_estimation_project/deploy/grafana/dashboards/depth_mlops_dashboard.json) · [API observability và reload](../depth_estimation_project/tests/test_registry_and_observability.py)

Khi hoàn tất demo, dừng các service bằng `docker compose down`. Các tệp dẫn chứng trong thư mục `logs` trên host vẫn có thể dùng để đưa vào báo cáo.

## Trạng thái xác minh

Số liệu lịch sử và các lệnh trên được đối chiếu với mã nguồn và artifact trong repo. Lần kiểm tra trước chưa tìm thấy `best.pt` tại đường dẫn triển khai và PowerShell chưa nhận lệnh `docker`. Lần tổng hợp này chưa chạy lại export, Docker, HTTP replay, Grafana hoặc pytest. Dẫn chứng từ lần chạy mới gồm `health.json`, JSON và PNG của hai ảnh, `traffic_replay_live_http.json`, `metrics.json` và ảnh chụp dashboard.
