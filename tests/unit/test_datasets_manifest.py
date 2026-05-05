"""Dataset manifest loader + lazy fetch tests (no network)."""

from __future__ import annotations

from pathlib import Path

import pytest

from lm_workloads.datasets.manifest import (
    DatasetEntry,
    cache_root,
    ensure_local,
    find,
    load_manifest,
    resolve_cache_path,
)


def test_load_manifest_default() -> None:
    entries = load_manifest()
    assert len(entries) >= 3
    ids = {e.id for e in entries}
    assert "azure-llm-trace-2023-conv" in ids
    assert "mooncake-fast25-conv" in ids


def test_dataset_entry_fields() -> None:
    e = find("azure-llm-trace-2023-conv")
    assert e.kind == "azure-llm-trace"
    assert e.license == "CC-BY-4.0"
    assert e.url.startswith("https://raw.githubusercontent.com/")
    assert e.columns["timestamp"] == "TIMESTAMP"
    assert e.columns["input_tokens"] == "ContextTokens"
    assert e.filename == "AzureLLMInferenceTrace_conv.csv"


def test_mooncake_columns() -> None:
    e = find("mooncake-fast25-conv")
    assert e.columns["prefix_blocks"] == "hash_ids"


def test_cache_root_env_override(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LM_WORKLOADS_CACHE", str(tmp_path))
    assert cache_root() == tmp_path


def test_cache_root_xdg(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("LM_WORKLOADS_CACHE", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert cache_root() == tmp_path / "lm-workloads"


def test_resolve_cache_path(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LM_WORKLOADS_CACHE", str(tmp_path))
    e = find("azure-llm-trace-2023-conv")
    p = resolve_cache_path(e)
    assert p == tmp_path / "traces" / e.id / "AzureLLMInferenceTrace_conv.csv"


def test_ensure_local_uses_fetcher(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LM_WORKLOADS_CACHE", str(tmp_path))
    entry = find("azure-llm-trace-2023-conv")

    payload = b"TIMESTAMP,ContextTokens,GeneratedTokens\n2023-11-16,10,20\n"

    def fake_fetch(url: str, dst: Path) -> None:
        dst.write_bytes(payload)

    p = ensure_local(entry, fetcher=fake_fetch, quiet=True)
    assert p.exists()
    assert p.read_bytes() == payload


def test_ensure_local_cache_hit(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LM_WORKLOADS_CACHE", str(tmp_path))
    entry = find("mooncake-fast25-conv")

    calls = []

    def fake_fetch(url: str, dst: Path) -> None:
        calls.append(url)
        dst.write_bytes(b'{"timestamp":0,"input_length":1,"output_length":1,"hash_ids":[0]}\n')

    ensure_local(entry, fetcher=fake_fetch, quiet=True)
    ensure_local(entry, fetcher=fake_fetch, quiet=True)
    assert len(calls) == 1  # second call should be cache hit


def test_ensure_local_sha_mismatch(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LM_WORKLOADS_CACHE", str(tmp_path))
    bogus = DatasetEntry(
        id="bogus", kind="x",
        url="http://example.com/x", license="MIT", citation="",
        sha256="0" * 64,
    )

    def fake_fetch(url: str, dst: Path) -> None:
        dst.write_bytes(b"hello")

    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        ensure_local(bogus, fetcher=fake_fetch, quiet=True)
