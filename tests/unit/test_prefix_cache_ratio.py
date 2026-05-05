"""W5: prefix_cache_hit_ratio 자동 산출 — Mooncake hash_ids 흐름."""

from __future__ import annotations

import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from lm_workloads.analysis.categorize import _prefix_hit_ratio
from lm_workloads.analysis.labeled import LabeledCategorizer
from lm_workloads.orchestrate.pipeline import run_cycle
from lm_workloads.spec.workload_spec import SourceEndpoint

FIXTURES = Path(__file__).parent.parent / "fixtures" / "traces"


def test_prefix_hit_ratio_helper() -> None:
    df = pd.DataFrame({
        "input_tokens": [100, 200, 300],
        "cached_tokens": [10, 50, 90],
    })
    assert _prefix_hit_ratio(df) == pytest.approx(150 / 600)


def test_prefix_hit_ratio_missing_columns_returns_none() -> None:
    assert _prefix_hit_ratio(pd.DataFrame({"input_tokens": [100]})) is None
    assert _prefix_hit_ratio(pd.DataFrame()) is None


def test_prefix_hit_ratio_clipped_to_unit_interval() -> None:
    df = pd.DataFrame({
        "input_tokens": [100, 100],
        "cached_tokens": [200, 200],  # 200% 같은 비정상 → 1.0으로 clamp
    })
    assert _prefix_hit_ratio(df) == 1.0


def test_labeled_cluster_carries_prefix_ratio() -> None:
    t0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
    df = pd.DataFrame([
        {
            "source": "mooncake-trace",
            "req_id": f"r-{i}",
            "conversation_id": f"prefix-{i % 3}",
            "turn_idx": 0,
            "started_at": pd.Timestamp(t0 + timedelta(seconds=i)),
            "input_tokens": 1000,
            "cached_tokens": 200 + i * 10,
            "output_tokens": 300,
            "ttft_ms": None, "e2e_ms": None,
            "status": "success", "model": "m",
            "route": "mooncake-fast25-conv",
        }
        for i in range(10)
    ])
    clusters = LabeledCategorizer().categorize(df)
    assert len(clusters) == 1
    c = clusters[0]
    assert c.prefix_cache_hit_ratio is not None
    expected = sum(200 + i * 10 for i in range(10)) / (1000 * 10)
    assert c.prefix_cache_hit_ratio == pytest.approx(expected)


def test_e2e_mooncake_prefix_ratio_in_spec(tmp_path, monkeypatch) -> None:
    """Mooncake fixture로 e2e: hash_ids → cached_tokens → spec.payload.prefix_cache_hit_ratio."""
    cache = tmp_path / "lmw-cache"
    monkeypatch.setenv("LM_WORKLOADS_CACHE", str(cache))
    mc_dir = cache / "traces" / "mooncake-fast25-conv"
    mc_dir.mkdir(parents=True)
    shutil.copy(FIXTURES / "mooncake_conv_sample.jsonl",
                mc_dir / "conversation_trace.jsonl")

    result = run_cycle(
        source="mooncake-trace",
        input_path="mooncake-fast25-conv",
        store_path=tmp_path / "store.duckdb",
        out_dir=tmp_path / "out",
        endpoint=SourceEndpoint(model="m", route="/v1/completions"),
    )
    spec = result.specs[0]
    assert spec.payload.prefix_cache_hit_ratio is not None
    assert 0.0 <= spec.payload.prefix_cache_hit_ratio <= 1.0
    # mooncake fixture는 [0,...,13] 13블록 prefix가 있어 ratio > 0
    assert spec.payload.prefix_cache_hit_ratio > 0.0
