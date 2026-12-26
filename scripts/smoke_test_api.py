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
        lines = [
            "## Container smoke test",
            "",
            "| Check | Result | Detail |",
            "| --- | :---: | --- |",
        ]
        lines += [
            f"| {name} | {'✅' if ok else '❌'} | {detail} |" for name, ok, detail in self.rows
        ]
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
    if not gate.check(
        "API healthy", health is not None, f"/health within {args.startup_timeout_s:.0f}s"
    ):
        gate.write_summary()
        return 1
    gate.check(
        "Real checkpoint loaded (not random-weight fallback)",
        health.get("checkpoint_loaded") is True,
        f"checkpoint_path={health.get('checkpoint_path')}",
    )
    gate.check(
        "ONNX Runtime backend",
        health.get("backend") == "onnx",
        f"backend={health.get('backend')}",
    )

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
