"""Golden round-trip — 대표 WorkloadSpec 5종을 byte-equal 비교로 회귀 락인.

목적:
  - YAML 직렬화 결과가 우연히 바뀌지 않는지 (필드 순서/포맷/누락) 잡기
  - WorkloadSpec → YAML → WorkloadSpec → YAML 이 동일 텍스트인지

bootstrap: golden 파일이 없으면 첫 실행 시 자동 생성. 두 번째부터 비교.
강제 갱신은 ``LM_WORKLOADS_UPDATE_GOLDEN=1 pytest`` .
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pytest
import yaml

from lm_workloads.export import NativeYamlExporter
from lm_workloads.spec.workload_spec import (
    AnomalyFlags,
    ArrivalSpec,
    BurstWindow,
    Classification,
    DistSpec,
    ExecutionHint,
    PayloadDistributions,
    Quality,
    ReproductionMode,
    SLOObservation,
    SourceEndpoint,
    SourceWindow,
    StatSummary,
    StatusBreakdown,
    TokenSnowballSpec,
    TraceArtifact,
    TrafficPattern,
    TurnDistribution,
    WorkloadMeta,
    WorkloadSpec,
)

GOLDEN_DIR = Path(__file__).parent.parent / "golden"
UPDATE = os.environ.get("LM_WORKLOADS_UPDATE_GOLDEN") == "1"

_FIXED_TS = datetime(2025, 1, 1, tzinfo=timezone.utc)
_FIXED_END = datetime(2025, 1, 1, 1, tzinfo=timezone.utc)


def _meta(name: str) -> WorkloadMeta:
    return WorkloadMeta(
        id=name, name=name,
        source_window=SourceWindow(
            captured_from=_FIXED_TS, captured_to=_FIXED_END, duration_sec=3600.0,
        ),
        source_endpoint=SourceEndpoint(
            model="meta-llama/Llama-3.1-8B-Instruct", route="/v1/completions",
        ),
        generated_at=_FIXED_TS,
        generator_version="lm-workloads/golden",
    )


def _stage1_inline() -> WorkloadSpec:
    return WorkloadSpec(
        meta=_meta("stage1-inline"),
        classification=Classification(category="autocomplete", stage=1, confidence=0.95),
        traffic=TrafficPattern(
            qps=StatSummary(mean=20.0, p50=20.0, p99=22.0),
            arrival=ArrivalSpec(kind="poisson", rate=20.0, duration_sec=600.0),
            error_rate=0.005,
            status_breakdown=StatusBreakdown(success=995, error=5),
        ),
        payload=PayloadDistributions(
            input_tokens=DistSpec(family="lognormal", mean=64, stddev=20, ln_mu=4.0, ln_sigma=0.4, observed_max=200),
            output_tokens=DistSpec(family="lognormal", mean=24, stddev=8, ln_mu=3.0, ln_sigma=0.3, observed_max=80),
        ),
        slo=SLOObservation(
            ttft_ms=StatSummary(mean=80, p50=70, p95=120, p99=150, observed_max=180),
            e2e_ms=StatSummary(mean=200, p50=180, p95=300, p99=400, observed_max=500),
        ),
        execution_hint=ExecutionHint(
            preferred_mode="open_loop", target_rate=20.0, duration_sec=600.0,
            rationale="single-turn → open_loop preserves arrival timing",
        ),
        quality=Quality(sample_size=1000, time_coverage_sec=3600.0, fidelity_grade="A"),
    )


def _stage2_chat() -> WorkloadSpec:
    return WorkloadSpec(
        meta=_meta("stage2-chat"),
        classification=Classification(category="chat", stage=2, confidence=0.88),
        traffic=TrafficPattern(
            qps=StatSummary(mean=8.0, p50=8.0, p99=12.0),
            arrival=ArrivalSpec(kind="poisson", rate=8.0, duration_sec=600.0),
        ),
        payload=PayloadDistributions(
            input_tokens=DistSpec(family="lognormal", mean=512, stddev=180, ln_mu=6.1, ln_sigma=0.5, observed_max=1800),
            output_tokens=DistSpec(family="lognormal", mean=320, stddev=140, ln_mu=5.6, ln_sigma=0.6, observed_max=1500),
        ),
        turns=TurnDistribution(
            turn_count=StatSummary(mean=4.0, stddev=1.5, p50=4.0, p95=8.0),
            inter_turn_delay_ms=StatSummary(mean=4500, p50=3500, p95=12000),
            multi_turn_share=0.7,
        ),
        slo=SLOObservation(
            ttft_ms=StatSummary(mean=250, p50=220, p95=400, p99=600, observed_max=850),
            e2e_ms=StatSummary(mean=2200, p50=1900, p95=4500, p99=8000, observed_max=12000),
        ),
        execution_hint=ExecutionHint(
            preferred_mode="closed_loop", concurrency_hint=2, duration_sec=600.0,
            rationale="multi-turn → closed_loop preserves user think-time",
        ),
        quality=Quality(sample_size=480, time_coverage_sec=3600.0, fidelity_grade="A"),
    )


def _stage3_agent_snowball() -> WorkloadSpec:
    return WorkloadSpec(
        meta=_meta("stage3-agent-snowball"),
        classification=Classification(category="agent", stage=3, confidence=0.82),
        traffic=TrafficPattern(
            qps=StatSummary(mean=2.0, p50=2.0, p99=4.0),
            arrival=ArrivalSpec(kind="burst", rate=2.0, peak_rate=4.0,
                                burst_factor=2.0, burst_sec=30.0, idle_sec=60.0,
                                duration_sec=600.0),
            burst_windows=[
                BurstWindow(start=_FIXED_TS, end=_FIXED_END, peak_qps=4.0, peak_z=3.5, label="evening-peak"),
            ],
        ),
        payload=PayloadDistributions(
            input_tokens=DistSpec(family="lognormal", mean=1500, stddev=600, ln_mu=7.2, ln_sigma=0.7, observed_max=4000),
            output_tokens=DistSpec(family="lognormal", mean=800, stddev=400, ln_mu=6.5, ln_sigma=0.8, observed_max=3500),
        ),
        turns=TurnDistribution(
            turn_count=StatSummary(mean=12.0, stddev=4.0, p50=12.0, p95=20.0),
            inter_turn_delay_ms=StatSummary(mean=2000, p50=1500, p95=6000),
            multi_turn_share=1.0,
        ),
        snowball=TokenSnowballSpec(
            slope_tokens_per_turn=180.0, intercept_tokens=400.0,
            r_squared=0.78, sampled_turns=144,
        ),
        slo=SLOObservation(
            ttft_ms=StatSummary(mean=600, p50=500, p95=1200, p99=2000, observed_max=3500),
            e2e_ms=StatSummary(mean=8000, p50=6000, p95=20000, p99=40000, observed_max=60000),
        ),
        anomalies=AnomalyFlags(burst=True, snowball=True),
        execution_hint=ExecutionHint(
            preferred_mode="closed_loop", concurrency_hint=4, duration_sec=600.0,
            rationale="snowball detected → closed_loop preserves turn coupling",
        ),
        quality=Quality(sample_size=144, time_coverage_sec=3600.0, fidelity_grade="B",
                        notes=["snowball detected", "limited sample"]),
    )


def _labeled_replay() -> WorkloadSpec:
    return WorkloadSpec(
        meta=_meta("labeled-replay"),
        classification=Classification(category="agent", stage=3, confidence=1.0,
                                       sub_category="stage3-agent-swe",
                                       rationale=["labeled dataset (SWE-bench Verified)"]),
        traffic=TrafficPattern(
            qps=StatSummary(mean=0.5, p50=0.5, p99=0.5),
            arrival=ArrivalSpec(kind="constant", rate=0.5, duration_sec=600.0),
        ),
        payload=PayloadDistributions(
            input_tokens=DistSpec(family="constant", mean=2000, observed_max=4000),
            output_tokens=DistSpec(family="constant", mean=600, observed_max=1500),
        ),
        slo=SLOObservation(),
        reproduction=ReproductionMode(
            synthesis_supported=True, replay_supported=True, preferred="replay",
            replay_artifact=TraceArtifact(
                uri="hf://princeton-nlp/SWE-bench_Verified",
                format="jsonl", schema_version="trace/v1",
                request_count=500,
                captured_from=_FIXED_TS, captured_to=_FIXED_END,
                fields=["problem_statement", "patch", "repo"],
            ),
        ),
        execution_hint=ExecutionHint(
            preferred_mode="open_loop", target_rate=0.5, duration_sec=600.0,
            rationale="single-turn → open_loop preserves arrival timing",
        ),
        quality=Quality(sample_size=500, time_coverage_sec=3600.0, fidelity_grade="B",
                        notes=["SLO partially observed"]),
    )


def _batch_offline() -> WorkloadSpec:
    return WorkloadSpec(
        meta=_meta("batch-offline"),
        classification=Classification(category="batch", stage=1, confidence=0.92),
        traffic=TrafficPattern(
            qps=StatSummary(mean=50.0, p50=50.0, p99=50.0),
            arrival=ArrivalSpec(kind="constant", rate=50.0, duration_sec=1800.0),
        ),
        payload=PayloadDistributions(
            input_tokens=DistSpec(family="normal", mean=1024, stddev=256, observed_max=2048),
            output_tokens=DistSpec(family="normal", mean=512, stddev=128, observed_max=1024),
        ),
        slo=SLOObservation(
            throughput_req_per_s=50.0,
            throughput_tok_per_s=25600.0,
        ),
        execution_hint=ExecutionHint(
            preferred_mode="open_loop", target_rate=50.0, duration_sec=1800.0,
            rationale="single-turn → open_loop preserves arrival timing",
        ),
        quality=Quality(sample_size=90000, time_coverage_sec=1800.0, fidelity_grade="A"),
    )


_BUILDERS: dict[str, Callable[[], WorkloadSpec]] = {
    "stage1-inline": _stage1_inline,
    "stage2-chat": _stage2_chat,
    "stage3-agent-snowball": _stage3_agent_snowball,
    "labeled-replay": _labeled_replay,
    "batch-offline": _batch_offline,
}


@pytest.mark.parametrize("name", sorted(_BUILDERS))
def test_golden_round_trip(name: str) -> None:
    spec = _BUILDERS[name]()
    text = NativeYamlExporter().export(spec).text

    golden = GOLDEN_DIR / f"{name}.yaml"
    if UPDATE or not golden.exists():
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        golden.write_text(text, encoding="utf-8")
        if UPDATE:
            return
    assert golden.read_text(encoding="utf-8") == text, (
        f"golden drift for {name} — set LM_WORKLOADS_UPDATE_GOLDEN=1 to refresh"
    )

    # YAML → spec → YAML도 같은 결과 (idempotent serialization)
    rebuilt = WorkloadSpec.model_validate(yaml.safe_load(text))
    assert NativeYamlExporter().export(rebuilt).text == text


@pytest.mark.parametrize("name", sorted(_BUILDERS))
def test_all_p0_fields_preserved(name: str) -> None:
    """execution_hint / quality / observed_max / status_breakdown 등 P0 필드가 살아남는지."""
    spec = _BUILDERS[name]()
    text = NativeYamlExporter().export(spec).text
    rebuilt = WorkloadSpec.model_validate(yaml.safe_load(text))

    assert rebuilt.execution_hint.preferred_mode == spec.execution_hint.preferred_mode
    assert rebuilt.quality.fidelity_grade == spec.quality.fidelity_grade
    assert rebuilt.payload.input_tokens.observed_max == spec.payload.input_tokens.observed_max
    if spec.traffic.status_breakdown is not None:
        assert rebuilt.traffic.status_breakdown is not None
        assert rebuilt.traffic.status_breakdown.success == spec.traffic.status_breakdown.success
    if spec.reproduction.replay_supported:
        assert rebuilt.reproduction.replay_supported
        assert rebuilt.reproduction.replay_artifact is not None
        assert rebuilt.reproduction.replay_artifact.uri == spec.reproduction.replay_artifact.uri
