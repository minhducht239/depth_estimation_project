"""Lightweight Champion-Challenger Model Registry for Depth Estimation MLOps.

Tracks versioned model artifacts with `@champion`, `@challenger`, and `@previous`
aliases, enforces quantitative promotion gates before replacing production models,
and supports instant rollback to `@previous`.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

AliasName = Literal["champion", "challenger", "previous"]
DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parents[1] / "configs" / "registry.json"


class ModelMetrics(BaseModel):
    nyu_abs_rel: float = Field(..., gt=0.0)
    nyu_rmse: float = Field(..., gt=0.0)
    nyu_delta1: float = Field(..., ge=0.0, le=1.0)
    kitti_delta1: float = Field(0.0, ge=0.0, le=1.0)
    cpu_latency_ms: float = Field(..., gt=0.0)


class ModelVersion(BaseModel):
    version: str
    config_tag: str
    backend: Literal["pytorch", "onnx"]
    checkpoint_path: str
    image_size: int = 256
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    metrics: ModelMetrics
    notes: str = ""


class PromotionDecision(BaseModel):
    promoted: bool
    challenger_version: str
    champion_version: str | None
    reasons: list[str]


class RegistryState(BaseModel):
    model_name: str = "pix2pix-monocular-depth"
    aliases: dict[str, str] = Field(default_factory=dict)
    versions: dict[str, ModelVersion] = Field(default_factory=dict)


class ModelRegistry:
    """File-backed model registry supporting Champion-Challenger-Previous lifecycle."""

    def __init__(self, path: str | Path = DEFAULT_REGISTRY_PATH) -> None:
        self.path = Path(path)
        self.state = self._load()

    def _load(self) -> RegistryState:
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return RegistryState.model_validate(data)
        return RegistryState()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.state.model_dump(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def register(
        self,
        model_version: ModelVersion,
        alias: AliasName | None = None,
    ) -> ModelVersion:
        self.state.versions[model_version.version] = model_version
        if alias is not None:
            self.state.aliases[alias] = model_version.version
        self.save()
        return model_version

    def get_version(self, version: str) -> ModelVersion | None:
        return self.state.versions.get(version)

    def get_alias(self, alias: str) -> ModelVersion | None:
        ver_id = self.state.aliases.get(alias)
        if ver_id is None:
            return None
        return self.state.versions.get(ver_id)

    def evaluate_challenger(
        self,
        challenger_version: str,
        max_cpu_latency_ms: float = 150.0,
        latency_regression_ratio: float = 1.25,
        metric_tolerance: float = 0.002,
    ) -> PromotionDecision:
        challenger = self.get_version(challenger_version)
        if challenger is None:
            raise KeyError(f"Unknown model version: {challenger_version}")

        champion = self.get_alias("champion")
        if champion is None:
            return PromotionDecision(
                promoted=True,
                challenger_version=challenger.version,
                champion_version=None,
                reasons=["No existing @champion; bootstrap promotion approved."],
            )

        c_m = challenger.metrics
        p_m = champion.metrics
        reasons: list[str] = []
        passed = True

        if c_m.nyu_delta1 < p_m.nyu_delta1 - metric_tolerance:
            passed = False
            reasons.append(
                f"NYU delta1 regressed ({c_m.nyu_delta1:.4f} < {p_m.nyu_delta1:.4f} - {metric_tolerance})"
            )
        if c_m.nyu_abs_rel > p_m.nyu_abs_rel + metric_tolerance:
            passed = False
            reasons.append(
                f"NYU AbsRel regressed ({c_m.nyu_abs_rel:.4f} > {p_m.nyu_abs_rel:.4f} + {metric_tolerance})"
            )
        if c_m.cpu_latency_ms > max_cpu_latency_ms:
            passed = False
            reasons.append(
                f"CPU latency exceeds SLA ({c_m.cpu_latency_ms:.2f} ms > {max_cpu_latency_ms:.2f} ms)"
            )
        if c_m.cpu_latency_ms > p_m.cpu_latency_ms * latency_regression_ratio:
            passed = False
            reasons.append(
                f"CPU latency regressed >{(latency_regression_ratio - 1) * 100:.0f}% "
                f"({c_m.cpu_latency_ms:.2f} ms vs {p_m.cpu_latency_ms:.2f} ms)"
            )

        has_strict_gain = (
            c_m.nyu_delta1 > p_m.nyu_delta1
            or c_m.nyu_abs_rel < p_m.nyu_abs_rel
            or c_m.cpu_latency_ms < p_m.cpu_latency_ms * 0.90
        )
        if passed and not has_strict_gain:
            passed = False
            reasons.append("No measurable improvement over current @champion in accuracy or speed.")

        if passed:
            reasons.append(
                f"Passed all gates: delta1={c_m.nyu_delta1:.4f} (vs {p_m.nyu_delta1:.4f}), "
                f"AbsRel={c_m.nyu_abs_rel:.4f} (vs {p_m.nyu_abs_rel:.4f}), "
                f"latency={c_m.cpu_latency_ms:.2f} ms (vs {p_m.cpu_latency_ms:.2f} ms)."
            )

        return PromotionDecision(
            promoted=passed,
            challenger_version=challenger.version,
            champion_version=champion.version,
            reasons=reasons,
        )

    def compare_and_promote(
        self,
        challenger_version: str,
        max_cpu_latency_ms: float = 150.0,
    ) -> PromotionDecision:
        decision = self.evaluate_challenger(
            challenger_version=challenger_version,
            max_cpu_latency_ms=max_cpu_latency_ms,
        )
        self.state.aliases["challenger"] = challenger_version
        if decision.promoted:
            old_champ = self.state.aliases.get("champion")
            if old_champ and old_champ != challenger_version:
                self.state.aliases["previous"] = old_champ
            self.state.aliases["champion"] = challenger_version
        self.save()
        return decision

    def rollback(self) -> ModelVersion:
        prev_id = self.state.aliases.get("previous")
        if prev_id is None or prev_id not in self.state.versions:
            raise ValueError("No @previous model version available for rollback.")
        cur_champ = self.state.aliases.get("champion")
        self.state.aliases["champion"] = prev_id
        if cur_champ and cur_champ != prev_id:
            self.state.aliases["previous"] = cur_champ
        self.save()
        return self.state.versions[prev_id]


def main() -> None:
    parser = argparse.ArgumentParser(description="Champion-Challenger Model Registry CLI")
    parser.add_argument("--registry", default=str(DEFAULT_REGISTRY_PATH))
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("--version", required=True)
    p_eval.add_argument("--max-latency-ms", type=float, default=150.0)
    p_prom = sub.add_parser("promote")
    p_prom.add_argument("--version", required=True)
    p_prom.add_argument("--max-latency-ms", type=float, default=150.0)
    sub.add_parser("rollback")

    args = parser.parse_args()
    reg = ModelRegistry(args.registry)
    if args.cmd == "status":
        print(json.dumps(reg.state.model_dump(), indent=2, ensure_ascii=False))
    elif args.cmd == "evaluate":
        dec = reg.evaluate_challenger(args.version, max_cpu_latency_ms=args.max_latency_ms)
        print(json.dumps(dec.model_dump(), indent=2, ensure_ascii=False))
    elif args.cmd == "promote":
        dec = reg.compare_and_promote(args.version, max_cpu_latency_ms=args.max_latency_ms)
        print(json.dumps(dec.model_dump(), indent=2, ensure_ascii=False))
    elif args.cmd == "rollback":
        ver = reg.rollback()
        print(json.dumps(ver.model_dump(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
