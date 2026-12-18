"""Tests for Champion-Challenger Model Registry, Prometheus metrics, JSONL logger, hot reload, and Traffic Replay."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image

from api.app import create_app
from models.pix2pix.networks import UNetGenerator
from models.registry import DEFAULT_REGISTRY_PATH, ModelMetrics, ModelRegistry, ModelVersion
from scripts.replay_traffic import run_replay_scenarios


def _png_bytes(width: int, height: int, val: int = 120) -> bytes:
    arr = np.full((height, width, 3), val, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _save_tiny_pt(path: Path, image_size: int = 128) -> Path:
    net = UNetGenerator(image_size=image_size, ngf=16, norm_type="batch")
    torch.save(
        {
            "net_g": net.state_dict(),
            "image_size": image_size,
            "ngf": 16,
            "norm": "batch",
            "max_depth": 10.0,
        },
        path,
    )
    return path


def test_default_registry_and_promotion_gate(tmp_path: Path) -> None:
    # Verify real project registry config loads cleanly and rejects v3_cgan_l1_512_pt
    prod_reg = ModelRegistry(DEFAULT_REGISTRY_PATH)
    champ = prod_reg.get_alias("champion")
    assert champ is not None and champ.version == "v2_cgan_l1_onnx_fp32"
    v3_eval = prod_reg.evaluate_challenger("v3_cgan_l1_512_pt")
    assert v3_eval.promoted is False
    assert any("SLA" in r or "regressed" in r for r in v3_eval.reasons)

    # Full lifecycle on isolated registry: register -> promote -> reject -> rollback
    reg = ModelRegistry(tmp_path / "reg.json")
    v1 = ModelVersion(
        version="v1",
        config_tag="l1_only",
        backend="pytorch",
        checkpoint_path="v1.pt",
        metrics=ModelMetrics(
            nyu_abs_rel=0.214, nyu_rmse=0.664, nyu_delta1=0.676, cpu_latency_ms=232.9
        ),
    )
    reg.register(v1, alias="champion")

    v2 = ModelVersion(
        version="v2",
        config_tag="cgan_onnx",
        backend="onnx",
        checkpoint_path="v2.onnx",
        metrics=ModelMetrics(
            nyu_abs_rel=0.212, nyu_rmse=0.660, nyu_delta1=0.687, cpu_latency_ms=99.6
        ),
    )
    reg.register(v2)
    dec_ok = reg.compare_and_promote("v2")
    assert dec_ok.promoted is True
    assert reg.get_alias("champion").version == "v2"
    assert reg.get_alias("previous").version == "v1"

    v3_slow = ModelVersion(
        version="v3_slow",
        config_tag="512_pt",
        backend="pytorch",
        checkpoint_path="v3.pt",
        metrics=ModelMetrics(
            nyu_abs_rel=0.216, nyu_rmse=0.673, nyu_delta1=0.682, cpu_latency_ms=579.0
        ),
    )
    reg.register(v3_slow)
    dec_fail = reg.compare_and_promote("v3_slow")
    assert dec_fail.promoted is False
    assert reg.get_alias("champion").version == "v2"

    rolled = reg.rollback()
    assert rolled.version == "v1"
    assert reg.get_alias("champion").version == "v1"
    assert reg.get_alias("previous").version == "v2"


def test_prometheus_logger_and_hot_reload(tmp_path: Path) -> None:
    ckpt_a = _save_tiny_pt(tmp_path / "model_a.pt", image_size=128)
    ckpt_b = _save_tiny_pt(tmp_path / "model_b.pt", image_size=128)
    log_file = tmp_path / "predictions.jsonl"

    reg_path = tmp_path / "registry.json"
    reg = ModelRegistry(reg_path)
    reg.register(
        ModelVersion(
            version="v_champ",
            config_tag="champ",
            backend="pytorch",
            checkpoint_path=str(ckpt_b),
            image_size=128,
            metrics=ModelMetrics(
                nyu_abs_rel=0.21, nyu_rmse=0.66, nyu_delta1=0.69, cpu_latency_ms=99.5
            ),
        ),
        alias="champion",
    )

    app = create_app(
        checkpoint_path=str(ckpt_a),
        image_size=128,
        registry_path=reg_path,
        prediction_log_path=log_file,
    )
    client = TestClient(app)

    # Normal indoor + wide outdoor + dark low-light requests
    r1 = client.post(
        "/predict?wide_mode=resize",
        files={"file": ("indoor.png", _png_bytes(160, 120, 115), "image/png")},
    )
    assert r1.status_code == 200
    assert r1.json()["drift_warnings"] == []

    r2 = client.post(
        "/predict?wide_mode=resize",
        files={"file": ("wide_dark.png", _png_bytes(320, 100, 18), "image/png")},
    )
    assert r2.status_code == 200
    assert len(r2.json()["drift_warnings"]) == 2

    # Check JSONL prediction log written with 2 records
    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["warning_types"] == []
    assert set(lines[1]["warning_types"]) == {"wide_aspect", "low_light"}

    # Check Prometheus scrape endpoint
    prom = client.get("/metrics/prometheus")
    assert prom.status_code == 200
    assert "depth_requests_total" in prom.text
    assert "depth_inference_latency_seconds_bucket" in prom.text
    assert 'warning_type="wide_aspect"' in prom.text
    assert 'warning_type="low_light"' in prom.text

    # Zero-downtime hot reload via registry alias
    rel = client.post("/reload", json={"alias": "champion"})
    assert rel.status_code == 200
    body = rel.json()
    assert body["checkpoint_loaded"] is True
    assert body["model_version"] == "v_champ (@champion)"
    assert body["reload_count"] == 1

    # Unknown alias returns 404
    rel_404 = client.post("/reload", json={"alias": "does_not_exist"})
    assert rel_404.status_code == 404


def test_traffic_replay_three_scenarios(tmp_path: Path) -> None:
    out_json = tmp_path / "replay.json"
    res = run_replay_scenarios(count_per_scenario=2, image_size=128, output_path=out_json)
    assert out_json.exists()
    assert res["scenarios"]["S0_in_distribution"]["warning_rate"] == 0.0
    assert res["scenarios"]["S1_domain_shift"]["warning_rate"] == 1.0
    assert res["scenarios"]["S2_lighting_shift"]["warning_rate"] == 1.0
    assert res["final_service_metrics"]["total_requests"] == 6
