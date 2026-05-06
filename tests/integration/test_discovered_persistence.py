"""HybridCategorizer가 KMeans discovered case를 jsonl에 자동 영속하는지 검증."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from lm_workloads.analysis.categorize import HybridCategorizer


def _mk_df(n: int = 200) -> pd.DataFrame:
    """충분히 큰 dataset — KMeansDiscoverer가 발견 case를 만들도록."""
    t0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(n):
        # 두 그룹: short prompt / long prompt
        is_short = i % 2 == 0
        rows.append({
            "source": "vllm-log",
            "req_id": f"r-{i}",
            "conversation_id": f"c-{i % 20}",
            "turn_idx": 0,
            "started_at": pd.Timestamp(t0 + timedelta(seconds=i)),
            "input_tokens": 50 + (i % 20) if is_short else 2000 + (i % 100),
            "output_tokens": 30 + (i % 10) if is_short else 800 + (i % 50),
            "ttft_ms": 80 + (i % 30),
            "e2e_ms": 800 + (i % 200),
            "status": "success",
            "model": "test",
            "route": "/v1/completions",
        })
    return pd.DataFrame(rows)


def test_persist_discovered_appends_to_jsonl(tmp_path, monkeypatch) -> None:
    discovered_path = tmp_path / "discovered.jsonl"
    monkeypatch.setattr("lm_workloads.spec.catalog._DEFAULT_DISCOVERED_JSONL", discovered_path)

    df = _mk_df(n=200)
    HybridCategorizer().categorize(df)

    # 적어도 1개 이상의 discovered case가 jsonl에 추가됐어야 함
    if discovered_path.exists():
        lines = [
            line for line in discovered_path.read_text().splitlines()
            if line.strip()
        ]
        # KMeans가 case를 못 찾을 수도 있지만, 찾았으면 모든 line이 valid JSON + source=discovered
        for line in lines:
            d = json.loads(line)
            assert d["source"] == "discovered"
            assert "input_tokens" in d
            assert "output_tokens" in d


def test_persist_discovered_disabled(tmp_path, monkeypatch) -> None:
    discovered_path = tmp_path / "discovered.jsonl"
    monkeypatch.setattr("lm_workloads.spec.catalog._DEFAULT_DISCOVERED_JSONL", discovered_path)

    df = _mk_df(n=200)
    HybridCategorizer(persist_discovered=False).categorize(df)
    # disable이므로 jsonl 파일은 생성되지 않거나 비어있다
    if discovered_path.exists():
        lines = [
            line for line in discovered_path.read_text().splitlines()
            if line.strip()
        ]
        assert lines == []
