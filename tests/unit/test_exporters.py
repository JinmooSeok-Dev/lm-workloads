"""Exporter 단위 테스트 — 대표 WorkloadSpec → lmtune/aiperf 변환."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
import yaml

from lm_workloads.export import AiperfArgsExporter, LmtuneProfileExporter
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


def test_lmtune_export_concurrency():
    res = LmtuneProfileExporter().export(_basic_spec())
    profile = yaml.safe_load(res.text)
    assert profile["apiVersion"] == "lmtune/v1alpha1"
    assert profile["mode"] == "concurrency"
    assert profile["runner"] == "aiperf"
    assert profile["workload"]["synthetic_input_tokens_mean"] == 512


def test_lmtune_export_user_centric():
    res = LmtuneProfileExporter().export(_basic_spec(multi_turn=True))
    profile = yaml.safe_load(res.text)
    assert profile["mode"] == "user_centric"
    assert profile["workload"]["conversation_turn_mean"] == 5


def test_aiperf_export_concurrency():
    res = AiperfArgsExporter(base_url="http://localhost:8000").export(_basic_spec())
    args = res.payload
    assert "aiperf" in args
    assert "--concurrency" in args
    assert "--synthetic-input-tokens-mean" in args
    # mean=512가 다음 토큰에 들어가야
    idx = args.index("--synthetic-input-tokens-mean")
    assert args[idx + 1] == "512"


def test_aiperf_export_user_centric():
    res = AiperfArgsExporter().export(_basic_spec(multi_turn=True))
    args = res.payload
    assert "--conversation-turn-mean" in args
    assert "--user-centric-rate" in args


def test_aiperf_rejects_replay():
    spec = _basic_spec()
    spec = spec.model_copy(update={
        "traffic": TrafficPattern(
            qps=StatSummary(mean=5.0),
            arrival=ArrivalSpec(kind="replay", replay_artifact_uri="file:///tmp/x.parquet"),
        )
    })
    with pytest.raises(NotImplementedError):
        AiperfArgsExporter().export(spec)
