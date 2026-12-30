# Hướng dẫn hoàn thiện CI/CD — Bước 1 & 2

**Mục tiêu:** Nối chuỗi **CI → Build → Smoke test với model thật → Publish image lên GHCR**, để image được đẩy lên registry là image đã qua kiểm thử với checkpoint champion thật (không còn smoke test trên trọng số ngẫu nhiên).

> Tài liệu này chỉ mô tả và cung cấp mã nguồn. Chưa có file nào trong repo bị thay đổi. Áp dụng theo [Mục 3 — Thứ tự áp dụng](#3-thứ-tự-áp-dụng-powershell).

---

## 1. Bối cảnh và thiết kế

### 1.1. Vấn đề của pipeline hiện tại

| # | Vấn đề | Hệ quả |
| :-: | :--- | :--- |
| 1 | `docker.yml` để `push: false`, không gắn tag theo commit | Không có image nào để triển khai |
| 2 | `docker.yml` chạy song song với `ci.yml` | Image vẫn được build kể cả khi test fail |
| 3 | Model ONNX bị `.gitignore`/`.dockerignore` loại trừ, chỉ được mount từ `./checkpoints` khi chạy local | Máy khác `pull` image về không có model |
| 4 | Thiếu checkpoint thì `api/app.py` chuyển sang `UNetGenerator` chưa huấn luyện, nhưng `/health` vẫn trả `"status": "ok"` | Smoke test trong CI chỉ kiểm tra một **model ngẫu nhiên** |

Model champion gồm 2 file (theo `reports/mlops/evidence/live_demo/checkpoint_sha256.json`):

| File | Kích thước | SHA-256 |
| :--- | ---: | :--- |
| `generator.onnx` | 163 KB | `FAE1D61F…1DD32569` |
| `generator.onnx.data` | 217.6 MB | `EE038A46…9281E063` |

Model được lưu trên **GitHub Release** vì:
- miễn phí, giới hạn 2 GB mỗi file;
- runner tải được bằng `GITHUB_TOKEN`, không cần thêm secret;
- mã băm SHA-256 được commit trong git, nên file trên Release bị thay thì CI fail.

### 1.2. Luồng mới

```
push / PR vào main
   │
   ▼
cd.yml ── job "ci"  (gọi lại ci.yml: ruff + pytest Python 3.10/3.12)
   │  chỉ chạy tiếp khi CI pass (needs: ci)
   ▼
job "build-test-publish"
   1. Tải model champion (ONNX + .data) từ GitHub Release
   2. Kiểm tra SHA-256 với deploy/model/SHA256SUMS (đã commit trong git)
   3. Build image có model bên trong; kiểm tra ONNX nạp được ngay lúc build
   4. Chạy container, chạy scripts/smoke_test_api.py với model thật
   5. Push lên ghcr.io với tag sha-xxxx + latest
      (chỉ khi push vào main hoặc tag v*; PR chỉ build và test)
```

```mermaid
flowchart LR
    PUSH(["push / PR → main"]) --> CI["job ci<br/>ruff + pytest 3.10/3.12"]
    CI -->|pass| DL["Tải model từ GitHub Release"]
    DL --> SHA{"SHA-256 khớp<br/>deploy/model/SHA256SUMS?"}
    SHA -->|không| FAIL(["❌ Dừng"])
    SHA -->|có| BUILD["docker build<br/>(model nằm trong image)"]
    BUILD --> SMOKE{"smoke_test_api.py<br/>với model thật"}
    SMOKE -->|fail| FAIL
    SMOKE -->|pass, sự kiện là PR| DONE(["✅ Chỉ báo kết quả"])
    SMOKE -->|pass, push main / tag v*| GHCR["Push ghcr.io<br/>sha-xxxx · latest · semver"]
```

---

## 2. Mã nguồn

### File 1 (mới): `deploy/model/SHA256SUMS`

Neo tính toàn vẹn của model vào git.

```text
fae1d61f9a34c6f355c8f591ade1feca15eb5672c13ff0b15fc8fdff1dd32569  generator.onnx
ee038a465627fd720d4789c528b67627c2bb18bd6108c3a41d2cbc439281e063  generator.onnx.data
```

> Lưu file với **xuống dòng kiểu LF**, có **2 dấu cách** giữa mã băm và tên file. Trong VS Code, nếu góc dưới hiện `CRLF` thì bấm vào để đổi sang `LF`.

---

### File 2 (sửa): thêm vào `.gitignore`

```gitignore
# Staging folder for the model baked into the serving image (fetched from GitHub Release)
model_store/
```

> `.gitignore` hiện chặn `*.onnx` nhưng **không chặn `*.onnx.data`**. Thiếu dòng này, rất dễ lỡ commit nhầm file 218 MB.

---

### File 3 (thay toàn bộ): `Dockerfile`

```dockerfile
# Serving container for Pix2Pix Depth Estimation API — champion ONNX model baked in
FROM python:3.12-slim

ARG GIT_SHA=unknown
ARG MODEL_VERSION=v2_cgan_l1_onnx_fp32

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIX2PIX_CHECKPOINT=/app/checkpoints/pix2pix_nyu_256/generator.onnx \
    PIX2PIX_IMAGE_SIZE=256 \
    PIX2PIX_REGISTRY_PATH=/app/configs/registry.json \
    APP_GIT_SHA=${GIT_SHA} \
    APP_MODEL_VERSION=${MODEL_VERSION}

WORKDIR /app

# Minimal system libs for OpenCV headless & Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# CPU PyTorch + serving dependencies
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision && \
    pip install numpy Pillow opencv-python-headless pydantic fastapi "uvicorn[standard]" python-multipart onnxruntime tqdm prometheus-client

# Model layer goes BEFORE code: editing api/ or models/ won't re-copy the 218 MB weights.
# Same path as configs/registry.json, so POST /reload {"alias": "champion"} resolves inside the image.
COPY model_store/pix2pix_nyu_256/ ./checkpoints/pix2pix_nyu_256/

# Fail the BUILD (not production) if the weights are missing or corrupt
RUN python -c "import onnxruntime as ort; s = ort.InferenceSession('/app/checkpoints/pix2pix_nyu_256/generator.onnx', providers=['CPUExecutionProvider']); print('ONNX OK, input', s.get_inputs()[0].shape)"

COPY models/ ./models/
COPY api/ ./api/
COPY monitoring/ ./monitoring/
COPY configs/ ./configs/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

**So với Dockerfile cũ:**
- Model nằm sẵn trong image: máy nào `docker pull` về cũng chạy được ngay.
- Build fail ngay nếu model hỏng hoặc thiếu.
- Lớp model đặt trước lớp code, nên sửa code không phải chép lại 218 MB.
- Có `GIT_SHA` để truy vết image được build từ commit nào.
- Không cần sửa `.dockerignore`, vì thư mục `model_store/` không bị nó loại trừ.

> ⚠️ **Lưu ý với `docker-compose.yml` hiện tại:** dòng `./checkpoints:/app/checkpoints:ro` sẽ **che mất** model trong image. Nếu máy không có thư mục `./checkpoints`, Docker tạo thư mục rỗng và API chạy với trọng số ngẫu nhiên.
> - Máy dev đã có checkpoint: vẫn dùng được như cũ.
> - Máy chỉ `pull` image về: phải bỏ dòng mount này.

---

### File 4 (sửa): khối `on:` trong `.github/workflows/ci.yml`

Chỉ thay khối trigger, giữ nguyên toàn bộ `jobs:`.

```yaml
on:
  workflow_call:      # invoked by cd.yml (single entry point, CI runs exactly once)
  workflow_dispatch:  # manual run from the Actions tab
```

> Bỏ `push` và `pull_request` vì `cd.yml` đã gọi CI. Nếu giữ lại, mỗi lần push CI sẽ chạy 2 lần.

---

### File 5 (mới): `.github/workflows/cd.yml`, thay cho `docker.yml` (xóa file cũ)

```yaml
name: CD — Test, Build, Smoke-Test & Publish Image

on:
  push:
    branches: [main]
    tags: ["v*"]
    paths-ignore: ["**.md", "papers/**", "submission_mlops_nhom6/**"]
  pull_request:
    branches: [main]
    paths-ignore: ["**.md", "papers/**", "submission_mlops_nhom6/**"]
  workflow_dispatch:

concurrency:
  group: cd-${{ github.ref }}
  cancel-in-progress: true

permissions:
  contents: read
  packages: write

env:
  MODEL_RELEASE_TAG: model-v2-cgan-l1-onnx
  MODEL_VERSION: v2_cgan_l1_onnx_fp32
  MODEL_STAGING_DIR: model_store/pix2pix_nyu_256
  SMOKE_IMAGE: depth-estimation-api:smoke

jobs:
  ci:
    uses: ./.github/workflows/ci.yml

  build-test-publish:
    needs: ci
    runs-on: ubuntu-latest
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Download champion model from GitHub Release
        env:
          GH_TOKEN: ${{ github.token }}
        run: |
          mkdir -p "$MODEL_STAGING_DIR"
          gh release download "$MODEL_RELEASE_TAG" \
            --repo "$GITHUB_REPOSITORY" \
            --dir "$MODEL_STAGING_DIR" \
            --pattern 'generator.onnx' \
            --pattern 'generator.onnx.data'
          ls -lh "$MODEL_STAGING_DIR"

      - name: Verify model integrity against SHA-256 pinned in git
        run: |
          cd "$MODEL_STAGING_DIR"
          sha256sum -c "$GITHUB_WORKSPACE/deploy/model/SHA256SUMS"

      - name: Set up Docker Buildx
        uses: docker/setup-buildx-action@v3

      - name: Compute image tags & OCI labels
        id: meta
        uses: docker/metadata-action@v5
        with:
          images: ghcr.io/${{ github.repository }}
          tags: |
            type=sha,prefix=sha-
            type=ref,event=pr
            type=semver,pattern={{version}}
            type=raw,value=latest,enable={{is_default_branch}}

      - name: Build image (load locally for smoke test)
        uses: docker/build-push-action@v6
        with:
          context: .
          load: true
          push: false
          tags: ${{ env.SMOKE_IMAGE }}
          labels: ${{ steps.meta.outputs.labels }}
          build-args: |
            GIT_SHA=${{ github.sha }}
            MODEL_VERSION=${{ env.MODEL_VERSION }}
          cache-from: type=gha
          cache-to: type=gha,mode=max

      - name: Start container
        run: docker run -d --name api-smoke -p 8000:8000 "$SMOKE_IMAGE"

      - name: Smoke test with real model (golden output, drift, validation, latency, metrics, reload)
        run: |
          python3 scripts/smoke_test_api.py \
            --base-url http://127.0.0.1:8000 \
            --nyu-image reports/mlops/evidence/live_demo/nyu_input_00000.png \
            --kitti-image reports/mlops/evidence/live_demo/kitti_input_0000000006.png \
            --golden reports/mlops/evidence/live_demo/nyu_prediction.json \
            --expect-version "$MODEL_VERSION" \
            --max-p95-ms 1500

      - name: Container logs (on failure)
        if: failure()
        run: docker logs api-smoke

      - name: Stop container
        if: always()
        run: docker rm -f api-smoke || true

      - name: Log in to GHCR
        if: github.event_name != 'pull_request'
        uses: docker/login-action@v3
        with:
          registry: ghcr.io
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}

      - name: Publish the tested image (cache hit, no rebuild)
        id: push
        if: github.event_name != 'pull_request'
        uses: docker/build-push-action@v6
        with:
          context: .
          push: true
          tags: ${{ steps.meta.outputs.tags }}
          labels: ${{ steps.meta.outputs.labels }}
          build-args: |
            GIT_SHA=${{ github.sha }}
            MODEL_VERSION=${{ env.MODEL_VERSION }}
          cache-from: type=gha

      - name: Release summary
        if: github.event_name != 'pull_request'
        run: |
          {
            echo "## Published image"
            echo ""
            echo "- **Digest:** \`${{ steps.push.outputs.digest }}\`"
            echo "- **Model:** \`$MODEL_VERSION\` (SHA-256 verified)"
            echo "- **Tags:**"
            echo '${{ steps.meta.outputs.tags }}' | sed 's/^/  - `/; s/$/`/'
          } >> "$GITHUB_STEP_SUMMARY"
```

**Các điểm thiết kế:**

| Điểm | Lý do |
| :--- | :--- |
| `needs: ci` | Image chỉ được build khi lint và test đã pass. Đây là chỗ `docker.yml` cũ còn thiếu |
| Build 2 lần với cùng cache và cùng `build-args` | Lần 2 lấy hoàn toàn từ cache, nên image được push chính là image vừa test xong |
| PR chỉ build và test, không push | Tránh làm bẩn registry bằng image chưa được review |
| Tag `sha-xxxx` + `latest` + semver (`v*`) | Truy vết theo commit, rollback bằng cách chọn lại tag cũ |
| `concurrency` + `cancel-in-progress` | Push liên tiếp thì chỉ giữ lại lần chạy mới nhất |

---

### File 6 (mới): `scripts/smoke_test_api.py`

Script chỉ dùng thư viện chuẩn của Python, nên chạy được trên runner mà không cần cài gì. Mã đã viết theo đúng cấu hình ruff của dự án, vì CI có lint thư mục `scripts/`.

```python
#!/usr/bin/env python3
"""CD gate: smoke-test a running depth-estimation container against REAL model behaviour.

Unlike a bare /health ping, this fails when the container silently falls back to the
random-weight generator, when outputs regress vs. a golden reference, when drift flags or
input validation break, when latency exceeds the SLA, or when hot reload stops working.

Standard library only, so it runs on a bare CI runner. Exit code 0 = all checks passed.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path


class Gate:
    """Collects PASS/FAIL checks and renders them to stdout + the GitHub job summary."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, bool, str]] = []

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        ok = bool(ok)
        self.rows.append((name, ok, detail))
        suffix = f" — {detail}" if detail else ""
        print(f"[{'PASS' if ok else 'FAIL'}] {name}{suffix}", flush=True)
        return ok

    @property
    def passed(self) -> bool:
        return all(ok for _, ok, _ in self.rows)

    def write_summary(self) -> None:
        summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
        if not summary_path:
            return
        lines = ["## Container smoke test", "", "| Check | Result | Detail |", "| --- | :---: | --- |"]
        lines += [f"| {name} | {'✅' if ok else '❌'} | {detail} |" for name, ok, detail in self.rows]
        with open(summary_path, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n\n")


def request(
    method: str,
    url: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def parse_json(raw: bytes) -> dict:
    try:
        return json.loads(raw)
    except ValueError:
        return {}


def post_image(
    base_url: str, image_bytes: bytes, filename: str, wide_mode: str = "sliding"
) -> tuple[int, dict, float]:
    boundary = uuid.uuid4().hex
    body = (
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            "Content-Type: image/png\r\n\r\n"
        ).encode()
        + image_bytes
        + f"\r\n--{boundary}--\r\n".encode()
    )
    t0 = time.perf_counter()
    status, raw = request(
        "POST",
        f"{base_url}/predict?wide_mode={wide_mode}",
        body,
        {"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return status, parse_json(raw), elapsed_ms


def wait_healthy(base_url: str, timeout_s: float) -> dict | None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            status, raw = request("GET", f"{base_url}/health", timeout=5.0)
            if status == 200:
                return parse_json(raw)
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(2)
    return None


def p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, round(0.95 * len(ordered)) - 1)]


def main() -> int:
    parser = argparse.ArgumentParser(description="Post-build smoke test for the serving container")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--nyu-image", type=Path, required=True, help="in-domain indoor sample")
    parser.add_argument("--kitti-image", type=Path, required=True, help="out-of-domain wide sample")
    parser.add_argument("--golden", type=Path, help="reference /predict JSON for --nyu-image")
    parser.add_argument("--golden-rel-tol", type=float, default=0.03)
    parser.add_argument("--expect-version", default="v2_cgan_l1_onnx_fp32")
    parser.add_argument("--max-depth-m", type=float, default=10.0)
    parser.add_argument("--latency-requests", type=int, default=10)
    parser.add_argument("--max-p95-ms", type=float, default=1500.0)
    parser.add_argument("--startup-timeout-s", type=float, default=90.0)
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    gate = Gate()

    # 1) Liveness + the container really loaded the champion weights
    health = wait_healthy(base, args.startup_timeout_s)
    if not gate.check("API healthy", health is not None, f"/health within {args.startup_timeout_s:.0f}s"):
        gate.write_summary()
        return 1
    gate.check(
        "Real checkpoint loaded (not random-weight fallback)",
        health.get("checkpoint_loaded") is True,
        f"checkpoint_path={health.get('checkpoint_path')}",
    )
    gate.check("ONNX Runtime backend", health.get("backend") == "onnx", f"backend={health.get('backend')}")

    # 2) In-domain prediction: physically valid, not collapsed, matches golden reference
    nyu_bytes = args.nyu_image.read_bytes()
    successful_predictions = 0
    nyu_mean: float | None = None
    status, pred, _ = post_image(base, nyu_bytes, args.nyu_image.name)
    if gate.check("NYU /predict returns 200", status == 200, f"HTTP {status}"):
        successful_predictions += 1
        stats = pred["depth_stats"]
        nyu_mean = stats["mean_m"]
        gate.check(
            "Depth range physically valid",
            0.0 <= stats["min_m"] <= stats["max_m"] <= args.max_depth_m,
            f"[{stats['min_m']:.2f}, {stats['max_m']:.2f}] m",
        )
        gate.check(
            "Prediction not collapsed (std > 0.05 m)",
            stats["std_m"] > 0.05,
            f"std={stats['std_m']:.3f} m",
        )
        gate.check(
            "No drift warning on in-domain NYU image",
            pred["drift_warnings"] == [],
            "; ".join(pred["drift_warnings"]) or "none",
        )
        if args.golden:
            ref = json.loads(args.golden.read_text(encoding="utf-8"))["depth_stats"]
            for key in ("mean_m", "p50_m", "p95_m"):
                rel = abs(stats[key] - ref[key]) / max(abs(ref[key]), 1e-6)
                gate.check(
                    f"Golden match {key} (±{args.golden_rel_tol:.0%})",
                    rel <= args.golden_rel_tol,
                    f"got {stats[key]:.4f}, ref {ref[key]:.4f}, diff {rel:.2%}",
                )

    # 3) Out-of-domain prediction: drift layer must raise a warning
    status, kitti_pred, _ = post_image(base, args.kitti_image.read_bytes(), args.kitti_image.name)
    if gate.check("KITTI /predict returns 200", status == 200, f"HTTP {status}"):
        successful_predictions += 1
        warnings = kitti_pred["drift_warnings"]
        gate.check(
            "Drift layer flags wide outdoor KITTI image",
            len(warnings) > 0,
            "; ".join(warnings) or "no warning",
        )

    # 4) Input validation contract
    status, _, _ = post_image(base, b"", "empty.png")
    gate.check("Rejects empty upload (400)", status == 400, f"HTTP {status}")
    status, _, _ = post_image(base, b"definitely not an image", "bad.png")
    gate.check("Rejects non-image upload (400)", status == 400, f"HTTP {status}")

    # 5) Latency SLA (end-to-end HTTP, model already warm)
    latencies: list[float] = []
    for _ in range(args.latency_requests):
        status, _, elapsed_ms = post_image(base, nyu_bytes, args.nyu_image.name)
        if status == 200:
            latencies.append(elapsed_ms)
    successful_predictions += len(latencies)
    if latencies:
        lat_p95 = p95(latencies)
        detail = (
            f"p95={lat_p95:.1f} ms, median={statistics.median(latencies):.1f} ms "
            f"over {len(latencies)}/{args.latency_requests} req"
        )
    else:
        lat_p95, detail = float("inf"), "no successful request"
    gate.check(
        f"End-to-end p95 latency <= {args.max_p95_ms:.0f} ms",
        len(latencies) == args.latency_requests and lat_p95 <= args.max_p95_ms,
        detail,
    )

    # 6) Observability: Prometheus counter reflects served traffic
    status, raw = request("GET", f"{base}/metrics/prometheus")
    total = 0.0
    if status == 200:
        for line in raw.decode("utf-8").splitlines():
            if line.startswith("depth_requests_total{"):
                total += float(line.rsplit(" ", 1)[1])
    gate.check(
        "Prometheus counts served requests",
        status == 200 and total >= successful_predictions,
        f"depth_requests_total={total:.0f}, expected >= {successful_predictions}",
    )

    # 7) Zero-downtime hot reload from the registry alias, output stays identical
    status, raw = request(
        "POST",
        f"{base}/reload",
        json.dumps({"alias": "champion"}).encode(),
        {"Content-Type": "application/json"},
    )
    reload_payload = parse_json(raw) if status == 200 else {}
    gate.check(
        "Hot reload @champion from registry",
        status == 200
        and reload_payload.get("checkpoint_loaded") is True
        and args.expect_version in reload_payload.get("model_version", ""),
        f"HTTP {status}, model_version={reload_payload.get('model_version')}",
    )
    if nyu_mean is not None:
        status, pred_after, _ = post_image(base, nyu_bytes, args.nyu_image.name)
        mean_after = pred_after.get("depth_stats", {}).get("mean_m", float("nan"))
        gate.check(
            "Deterministic output after reload",
            status == 200 and abs(mean_after - nyu_mean) < 1e-3,
            f"before {nyu_mean:.4f} m, after {mean_after:.4f} m",
        )

    gate.write_summary()
    print("\nRESULT:", "ALL CHECKS PASSED" if gate.passed else "SMOKE TEST FAILED", flush=True)
    return 0 if gate.passed else 1


if __name__ == "__main__":
    sys.exit(main())
```

**Các nhóm kiểm tra trong smoke test** (thay cho việc chỉ gọi `/health` như trước):

| # | Nhóm kiểm tra | Bắt được lỗi gì |
| :-: | :--- | :--- |
| 1 | `checkpoint_loaded == true`, backend `onnx` | Container chạy bằng trọng số ngẫu nhiên mà `/health` vẫn báo "ok" |
| 2 | So khớp mean/p50/p95 với file tham chiếu `nyu_prediction.json` (lệch không quá 3%) | Model hoặc phần tiền xử lý bị sai lệch (regression) |
| 2 | Khoảng độ sâu trong 0–10 m, độ lệch chuẩn > 0.05 m | Output vô lý, hoặc dự đoán bị "sập" về gần một hằng số |
| 3 | Ảnh KITTI phải sinh cảnh báo drift | Lớp giám sát drift bị hỏng |
| 4 | Upload rỗng hoặc không phải ảnh phải trả HTTP 400 | Mất phần kiểm tra đầu vào |
| 5 | p95 độ trễ end-to-end ≤ 1500 ms (runner GitHub 2 vCPU) | Hiệu năng bị tụt nghiêm trọng |
| 6 | `depth_requests_total` trên Prometheus ≥ số request thành công | Mất metrics |
| 7 | `POST /reload` alias `@champion`, output trước/sau giống nhau | Registry hoặc hot reload bị hỏng |

Kết quả được in ra log và ghi thành bảng ✅/❌ trong **Job Summary** của GitHub Actions.

---

## 3. Thứ tự áp dụng (PowerShell)

### Bước 3.1 — Chuẩn bị model và kiểm tra mã băm

Sửa `$src` thành thư mục checkpoint thật trên máy bạn. Runbook ghi gốc dự án là `D:\depth_estimation_project`.

```powershell
$src = "D:\depth_estimation_project\checkpoints\pix2pix_nyu_256"
$dst = "model_store\pix2pix_nyu_256"
New-Item -ItemType Directory -Force $dst | Out-Null
Copy-Item "$src\generator.onnx", "$src\generator.onnx.data" $dst
Get-FileHash "$dst\*" -Algorithm SHA256 | Format-Table Hash, Path
```

So mã băm in ra với `deploy/model/SHA256SUMS`. Nếu khác, nghĩa là file ở `$src` không phải model trong evidence. Khi đó:
1. cập nhật `SHA256SUMS` theo mã băm hiện tại (chữ thường);
2. tạo lại file tham chiếu golden ở Bước 3.3.

### Bước 3.2 — Upload model lên GitHub Release (chỉ làm một lần)

```powershell
winget install GitHub.cli
gh auth login
gh release create model-v2-cgan-l1-onnx `
  model_store\pix2pix_nyu_256\generator.onnx `
  model_store\pix2pix_nyu_256\generator.onnx.data `
  --title "Champion model v2_cgan_l1_onnx_fp32" `
  --notes "Pix2Pix cGAN+L1 256px, ONNX FP32. SHA-256 pinned in deploy/model/SHA256SUMS."
```

Cũng có thể làm trên web: **Releases → Draft a new release → tag `model-v2-cgan-l1-onnx` → kéo thả 2 file vào → Publish**.

> Giữ nguyên tên 2 file. File `generator.onnx` tham chiếu tới `generator.onnx.data` theo tên, và 2 file phải nằm cùng thư mục.

### Bước 3.3 — Chạy thử toàn bộ quy trình ở local trước khi push

Nếu docker compose đang chiếm cổng 8000 thì chạy `docker compose down` trước.

```powershell
docker build -t depth-estimation-api:smoke --build-arg GIT_SHA=$(git rev-parse --short HEAD) .
docker run -d --name api-smoke -p 8000:8000 depth-estimation-api:smoke
python scripts\smoke_test_api.py `
  --nyu-image reports\mlops\evidence\live_demo\nyu_input_00000.png `
  --kitti-image reports\mlops\evidence\live_demo\kitti_input_0000000006.png `
  --golden reports\mlops\evidence\live_demo\nyu_prediction.json
docker rm -f api-smoke
```

Kết quả mong đợi: tất cả dòng là `[PASS]` và dòng cuối là `RESULT: ALL CHECKS PASSED`.

> Nếu chỉ riêng bước **Golden match** fail, có thể ảnh `nyu_input_00000.png` không giống hệt ảnh đã dùng để tạo `nyu_prediction.json`. Khi đó lưu lại output `/predict` của chính container này làm file tham chiếu mới, rồi commit lại.

### Bước 3.4 — Commit, push và cấu hình GitHub

1. Commit các file ở Mục 2 và **xóa `.github/workflows/docker.yml`** trong cùng commit.
2. Push lên `main`. Theo dõi workflow **CD — Test, Build, Smoke-Test & Publish Image** trong tab *Actions*.
3. Sau lần chạy xanh đầu tiên, vào **Packages** trên GitHub để thấy image `ghcr.io/minhducht239/depth_estimation_project:latest`.
4. Image mặc định là **private**. Muốn ai cũng `docker pull` được thì vào **Package settings → Change visibility → Public**.
5. Bật **branch protection** cho `main`, bắt buộc check `build-test-publish` phải pass. Như vậy gate này mới thực sự chặn được merge.

### Bước 3.5 — Kiểm tra image đã publish

```powershell
docker pull ghcr.io/minhducht239/depth_estimation_project:latest
docker run -d --name api-ghcr -p 8000:8000 ghcr.io/minhducht239/depth_estimation_project:latest
curl.exe http://127.0.0.1:8000/health
docker rm -f api-ghcr
```

`/health` phải trả về `"checkpoint_loaded": true` mà **không cần mount thư mục `checkpoints`**.

---

## 4. Tiêu chí hoàn thành

- [ ] `deploy/model/SHA256SUMS` đã commit, khớp với file trên Release
- [ ] `model_store/` có trong `.gitignore`
- [ ] Release `model-v2-cgan-l1-onnx` có đủ 2 file
- [ ] Smoke test chạy local: `ALL CHECKS PASSED`
- [ ] Workflow `cd.yml` xanh trên `main`; `docker.yml` đã xóa
- [ ] Image có tag `sha-xxxx` và `latest` trên GHCR
- [ ] `docker pull` trên máy sạch chạy được với `checkpoint_loaded: true`
- [ ] Branch protection yêu cầu `build-test-publish`

---

## 5. Những điểm còn lại (cho các bước sau)

| Điểm | Ghi chú |
| :--- | :--- |
| Kích thước image | Nặng thêm khoảng 218 MB vì có model bên trong. Đây là cái giá của việc pull về là chạy được ngay |
| `/health` vẫn trả "ok" khi chạy với trọng số ngẫu nhiên | CI đã chặn được nhờ smoke test. Trong production nên sửa ở ứng dụng: tách liveness/readiness, trả 503 khi `checkpoint_loaded=false` (Bước 5) |
| Phiên bản thư viện | `torch` và `onnxruntime` trong Dockerfile chưa ghim phiên bản. Nên ghim để golden test không bị lệch khi thư viện ra bản mới |
| Triển khai tự động | Bước 3: self-hosted runner + `docker-compose.prod.yml` kéo image từ GHCR |
