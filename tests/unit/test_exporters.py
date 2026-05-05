"""Exporter 단위 테스트 — native YAML round-trip."""

from __future__ import annotations

from datetime import datetime, timezone

import yaml

from lm_workloads.export import NativeYamlExporter
from lm_workloads.spec.workload_spec import (
    ArrivalSpec,
    Classification,
    DistSpec,
    PayloadDistributions,
    SLOObservation,
    SourceEndpoint,
    SourceWindow,
    StatSummary,
    TrafficPattern,
    TurnDistribution,
    WorkloadMeta,
    WorkloadSpec,
)


def _basic_spec(*, multi_turn: bool = False) -> WorkloadSpec:
    return WorkloadSpec(
        meta=WorkloadMeta(
            id="test-spec",
            name="test",
            source_window=SourceWindow(
                captured_from=datetime(2026, 5, 5, tzinfo=timezone.utc),
                captured_to=datetime(2026, 5, 5, 1, tzinfo=timezone.utc),
                duration_sec=3600.0,
            ),
            source_endpoint=SourceEndpoint(model="test-model"),
            generated_at=datetime.now(timezone.utc),
            generator_version="test/0.0.1",
        ),
        classification=Classification(category="chat", stage=2, confidence=0.9),
        traffic=TrafficPattern(
            qps=StatSummary(mean=5.0),
            arrival=ArrivalSpec(kind="poisson", rate=5.0, duration_sec=600.0),
        ),
        payload=PayloadDistributions(
            input_tokens=DistSpec(family="normal", mean=512, stddev=128),
            output_tokens=DistSpec(family="normal", mean=128, stddev=32),
        ),
        turns=TurnDistribution(
            turn_count=StatSummary(mean=5.0, stddev=1.0),
            multi_turn_share=0.9,
        ) if multi_turn else None,
        slo=SLOObservation(
            ttft_ms=StatSummary(mean=200, p50=180, p95=350, p99=500),
            e2e_ms=StatSummary(mean=1500, p99=4000),
        ),
    )


def test_native_export_round_trip() -> None:
    spec = _basic_spec()
    res = NativeYamlExporter().export(spec)
    parsed = yaml.safe_load(res.text)
    assert parsed["apiVersion"] == "workloads/v1alpha1"
    assert parsed["meta"]["id"] == "test-spec"
    assert parsed["classification"]["category"] == "chat"
    assert parsed["traffic"]["arrival"]["kind"] == "poisson"
    assert parsed["payload"]["input_tokens"]["mean"] == 512.0

    # YAML → WorkloadSpec 재구성도 가능해야 한다
    rebuilt = WorkloadSpec.model_validate(parsed)
    assert rebuilt.meta.id == spec.meta.id
    assert rebuilt.payload.input_tokens.mean == spec.payload.input_tokens.mean


def test_native_export_multi_turn_includes_turns() -> None:
    spec = _basic_spec(multi_turn=True)
    res = NativeYamlExporter().export(spec)
    parsed = yaml.safe_load(res.text)
    assert parsed["turns"] is not None
    assert parsed["turns"]["turn_count"]["mean"] == 5.0
