"""WorkloadSpec → lmtune ProfileSpec (apiVersion: lmtune/v1alpha1).

본 exporter는 lmtune이 정확히 받아주는 dict 형태를 만든다. 표현 불가능한
필드(다중 quantile, anomaly notes 등)는 ``runner_overrides.lmtune_extensions``로
보존하며 ConversionWarning으로 stderr에 emit한다.

mode/runner 결정 정책:
  - reproduction.preferred=replay → runner=raw_openai
  - arrival.kind ∈ {diurnal,burst,replay} → runner=raw_openai (aiperf 미지원)
  - turns.turn_count.mean ≥ 2          → mode=user_centric, runner=aiperf
  - 그 외                                  → mode=concurrency, runner=aiperf
"""

from __future__ import annotations

from math import ceil

import yaml

from ..spec.workload_spec import WorkloadSpec
from .base import ConversionWarning, ExportResult, SpecExporter


class LmtuneProfileExporter(SpecExporter):
    name = "lmtune"

    def __init__(self, *, slo_safety_margin: float = 1.2) -> None:
        self.slo_safety_margin = slo_safety_margin

    def export(self, spec: WorkloadSpec) -> ExportResult:
        warnings: list[ConversionWarning] = []
        runner = self._select_runner(spec, warnings)
        mode = self._select_mode(spec)
        workload = self._build_workload(spec, mode, warnings)
        slo = self._build_slo(spec)
        tags = self._build_tags(spec)
        extensions = self._build_extensions(spec, warnings)

        profile = {
            "apiVersion": "lmtune/v1alpha1",
            "slug": spec.meta.id,
            "name": spec.meta.name,
            "stage": spec.classification.stage,
            "description": spec.meta.description,
            "runner": runner,
            "mode": mode,
            "workload": workload,
            "slo": slo,
            "tags": tags,
        }
        if extensions:
            profile["runner_overrides"] = {"lmtune_extensions": extensions}
        if spec.snowball is not None:
            profile["expected_kv_usage_tok"] = int(
                ceil(spec.snowball.slope_tokens_per_turn * (spec.turns.turn_count.p99 or spec.turns.turn_count.mean))
                + spec.snowball.intercept_tokens
            ) if spec.turns is not None else None

        text = yaml.safe_dump(profile, allow_unicode=True, sort_keys=False)
        return ExportResult(text=text, payload=profile, warnings=warnings)

    # ─── helpers ────────────────────────────────────────────────────────
    def _select_runner(self, spec: WorkloadSpec, warnings: list[ConversionWarning]) -> str:
        if spec.reproduction.preferred == "replay":
            return "raw_openai"
        if spec.traffic.arrival.kind in {"diurnal", "burst", "replay"}:
            warnings.append(ConversionWarning(
                field="traffic.arrival.kind",
                reason=f"aiperf does not support {spec.traffic.arrival.kind} → using raw_openai",
                preserved_in="workload.arrival",
            ))
            return "raw_openai"
        return "aiperf"

    def _select_mode(self, spec: WorkloadSpec) -> str:
        if spec.turns is not None and spec.turns.turn_count.mean >= 2.0:
            return "user_centric"
        return "concurrency"

    def _build_workload(self, spec: WorkloadSpec, mode: str, warnings: list[ConversionWarning]) -> dict:
        p = spec.payload
        wl: dict = {
            "source": "synthetic",
            "synthetic_input_tokens_mean": int(p.input_tokens.mean or 1),
            "synthetic_input_tokens_stddev": int(p.input_tokens.stddev or 0),
            "output_tokens_mean": int(p.output_tokens.mean or 1),
            "output_tokens_stddev": int(p.output_tokens.stddev or 0),
            "shared_system_prompt_length": int(p.shared_prefix_length + p.system_prompt_length),
            "random_prefix_len": int(p.random_prefix_length),
        }

        if mode == "concurrency":
            ttft_p50_s = (
                (spec.slo.ttft_ms.p50 or spec.slo.ttft_ms.mean) / 1000.0
                if spec.slo.ttft_ms is not None
                else 1.0
            )
            qps_mean = spec.traffic.qps.mean
            wl["concurrency"] = max(1, ceil(qps_mean * ttft_p50_s))
            wl["request_count"] = max(30, int(qps_mean * 60))
            wl["request_rate"] = round(qps_mean, 3)
            wl["rate_type"] = (
                "constant" if spec.traffic.arrival.kind == "constant" else "poisson"
            )
        else:  # user_centric
            wl["conversation_num"] = 5
            wl["conversation_turn_mean"] = int(spec.turns.turn_count.mean) if spec.turns else 5
            wl["conversation_turn_stddev"] = int(spec.turns.turn_count.stddev) if spec.turns else 1
            wl["num_users"] = 1
            wl["user_centric_rate"] = max(0.1, round(spec.traffic.qps.mean, 3))
            if spec.turns and spec.turns.inter_turn_delay_ms is not None:
                wl["user_turn_delay_ms"] = int(spec.turns.inter_turn_delay_ms.mean)

        # arrival 정보 (raw_openai에서만 의미)
        if spec.traffic.arrival.kind in {"diurnal", "burst", "replay"}:
            wl["arrival"] = spec.traffic.arrival.model_dump(mode="json")

        # 분포 family 손실 보고
        if p.input_tokens.family != "normal":
            warnings.append(ConversionWarning(
                field="payload.input_tokens.family",
                reason=f"family={p.input_tokens.family} reduced to mean/stddev",
                preserved_in="runner_overrides.lmtune_extensions.input_dist",
            ))
        if p.output_tokens.family != "normal":
            warnings.append(ConversionWarning(
                field="payload.output_tokens.family",
                reason=f"family={p.output_tokens.family} reduced to mean/stddev",
                preserved_in="runner_overrides.lmtune_extensions.output_dist",
            ))

        return wl

    def _build_slo(self, spec: WorkloadSpec) -> dict:
        s: dict = {}
        m = self.slo_safety_margin
        if spec.slo.ttft_ms is not None and spec.slo.ttft_ms.p99 is not None:
            s["ttft_p99_ms"] = int(spec.slo.ttft_ms.p99 * m)
        if spec.slo.e2e_ms is not None and spec.slo.e2e_ms.p99 is not None:
            s["e2e_p99_ms"] = int(spec.slo.e2e_ms.p99 * m)
        checks: list[dict] = []
        if spec.slo.itl_ms is not None and spec.slo.itl_ms.p95 is not None:
            checks.append({
                "metric": "itl",
                "p": "p95",
                "op": "<=",
                "value": int(spec.slo.itl_ms.p95 * m),
                "severity": "warning",
                "label": "ITL p95",
            })
        if checks:
            s["checks"] = checks
        if not s:
            s = {"ttft_p99_ms": 60000, "e2e_p99_ms": 120000}  # 안전 기본값
        return s

    def _build_tags(self, spec: WorkloadSpec) -> list[str]:
        out = list(spec.meta.tags)
        out.append(spec.classification.category)
        if spec.classification.sub_category:
            out.append(spec.classification.sub_category)
        if spec.classification.role and spec.classification.role != "unknown":
            out.append(spec.classification.role)
        for flag, ok in (
            ("snowball", spec.anomalies.snowball),
            ("burst", spec.anomalies.burst),
            ("output-long-tail", spec.anomalies.output_long_tail),
        ):
            if ok:
                out.append(flag)
        return list(dict.fromkeys(out))

    def _build_extensions(self, spec: WorkloadSpec, warnings: list[ConversionWarning]) -> dict:
        ext: dict = {}
        if spec.payload.input_tokens.quantiles:
            ext["input_quantiles"] = spec.payload.input_tokens.quantiles
        if spec.payload.output_tokens.quantiles:
            ext["output_quantiles"] = spec.payload.output_tokens.quantiles
        if spec.classification.confidence < 1.0 or spec.classification.rationale:
            ext["classification"] = {
                "confidence": spec.classification.confidence,
                "rationale": spec.classification.rationale,
            }
        if spec.traffic.burst_windows:
            ext["burst_windows"] = [bw.model_dump(mode="json") for bw in spec.traffic.burst_windows]
        if spec.payload.input_tokens.family != "normal":
            ext["input_dist"] = spec.payload.input_tokens.model_dump(mode="json")
        if spec.payload.output_tokens.family != "normal":
            ext["output_dist"] = spec.payload.output_tokens.model_dump(mode="json")
        if spec.extensions:
            ext.update(spec.extensions)
        return ext
