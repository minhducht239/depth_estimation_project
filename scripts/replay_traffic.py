"""3-Scenario Production Traffic Replay Simulator for Depth Estimation MLOps.

Replays realistic image streams against the FastAPI serving endpoint (either live
HTTP via `--url` for Prometheus/Grafana demos or `--in-process` via TestClient):

- S0_in_distribution:  NYU-like 4:3 indoor frames (expected 0 drift warnings)
- S1_domain_shift:     KITTI-like panoramic 3.31:1 outdoor frames (wide_aspect alerts)
- S2_lighting_shift:   Low-light & overexposed frames (low_light / overexposed alerts)
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_REPORT_PATH = ROOT / "monitoring" / "reports" / "traffic_replay_scenarios.json"


def _make_image_bytes(width: int, height: int, mean_val: int, std_val: int, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    arr = np.clip(rng.normal(loc=mean_val, scale=std_val, size=(height, width, 3)), 0, 255).astype(
        np.uint8
    )
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _load_or_synthesize_scenario(scenario: str, count: int) -> tuple[str, list[tuple[str, bytes]]]:
    samples: list[tuple[str, bytes]] = []
    if scenario == "S0_in_distribution":
        nyu_dir = ROOT / "data" / "nyu_v2" / "test"
        real_imgs = sorted(nyu_dir.glob("*.png"))[:count] if nyu_dir.exists() else []
        if real_imgs:
            for p in real_imgs:
                samples.append((p.name, p.read_bytes()))
            return "real_nyu_v2_test", samples
        for i in range(count):
            samples.append(
                (f"s0_indoor_{i:02d}.png", _make_image_bytes(320, 240, 112, 32, 100 + i))
            )
        return "synthetic_indoor", samples
    if scenario == "S1_domain_shift":
        kitti_dir = ROOT / "data" / "kitti_eigen_test" / "rgb"
        real_imgs = sorted(kitti_dir.glob("*.png"))[:count] if kitti_dir.exists() else []
        if real_imgs:
            for p in real_imgs:
                samples.append((p.name, p.read_bytes()))
            return "real_kitti_eigen_test", samples
        for i in range(count):
            samples.append((f"s1_kitti_{i:02d}.png", _make_image_bytes(662, 200, 96, 28, 200 + i)))
        return "synthetic_kitti_wide", samples
    if scenario == "S2_lighting_shift":
        for i in range(count):
            if i % 2 == 0:
                samples.append(
                    (f"s2_lowlight_{i:02d}.png", _make_image_bytes(320, 240, 22, 10, 300 + i))
                )
            else:
                samples.append(
                    (f"s2_overexposed_{i:02d}.png", _make_image_bytes(320, 240, 236, 10, 400 + i))
                )
        return "synthetic_lighting_shift", samples
    raise ValueError(f"Unknown scenario: {scenario}")


def run_replay_scenarios(
    count_per_scenario: int = 6,
    url: str | None = None,
    checkpoint_path: str | None = None,
    image_size: int = 256,
    output_path: str | Path | None = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Execute S0/S1/S2 traffic replay and return structured telemetry summary."""
    import httpx

    client: Any
    close_client = False
    if url:
        client = httpx.Client(base_url=url.rstrip("/"), timeout=60.0)
        close_client = True
    else:
        from fastapi.testclient import TestClient

        from api.app import create_app

        app = create_app(checkpoint_path=checkpoint_path or "", image_size=image_size)
        client = TestClient(app)

    scenarios = ["S0_in_distribution", "S1_domain_shift", "S2_lighting_shift"]
    report: dict[str, Any] = {
        "mode": "live_http" if url else "in_process",
        "count_per_scenario": count_per_scenario,
        "scenarios": {},
    }

    try:
        health_resp = client.get("/health")
        health_resp.raise_for_status()
        report["service_health"] = health_resp.json()

        for name in scenarios:
            image_source, items = _load_or_synthesize_scenario(name, count_per_scenario)
            latencies: list[float] = []
            pred_means: list[float] = []
            warning_requests = 0
            warning_messages: list[str] = []

            for fname, payload in items:
                resp = client.post(
                    "/predict?wide_mode=resize",
                    files={"file": (fname, payload, "image/png")},
                )
                resp.raise_for_status()
                body = resp.json()
                latencies.append(float(body["latency_ms"]))
                pred_means.append(float(body["depth_stats"]["mean_m"]))
                if body["drift_warnings"]:
                    warning_requests += 1
                    warning_messages.extend(body["drift_warnings"])

            report["scenarios"][name] = {
                "image_source": image_source,
                "sample_files": [fname for fname, _ in items],
                "requests": len(items),
                "warning_requests": warning_requests,
                "warning_rate": round(warning_requests / max(len(items), 1), 4),
                "avg_latency_ms": round(float(np.mean(latencies)), 2),
                "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
                "avg_pred_depth_m": round(float(np.mean(pred_means)), 4),
                "sample_warnings": sorted(set(warning_messages))[:3],
            }

        metrics_resp = client.get("/metrics")
        metrics_resp.raise_for_status()
        report["final_service_metrics"] = metrics_resp.json()
    finally:
        if close_client:
            client.close()

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay S0/S1/S2 traffic scenarios against Depth API"
    )
    parser.add_argument("--url", default=None, help="Live API base URL, e.g. http://127.0.0.1:8000")
    parser.add_argument(
        "--in-process", action="store_true", help="Run directly via FastAPI TestClient"
    )
    parser.add_argument(
        "--checkpoint", default="", help="Optional checkpoint path for in-process mode"
    )
    parser.add_argument("--count", type=int, default=6, help="Images per scenario")
    parser.add_argument("--output", default=str(DEFAULT_REPORT_PATH))
    args = parser.parse_args()

    target_url = None if args.in_process else args.url
    res = run_replay_scenarios(
        count_per_scenario=args.count,
        url=target_url,
        checkpoint_path=args.checkpoint or None,
        output_path=args.output,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
