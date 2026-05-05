"""HuggingFace dataset → RawEvent stream.

운영 트래픽 대신 *labeled benchmark dataset* (SWE-bench, MT-Bench, LMSYS-Chat-1M 등)을
입력으로 받아, 분류기를 우회하고 ``case_id``를 직접 부여한 cluster를 만든다.

원리:
  - dataset의 prompt/conversation 본문은 **메모리 안에서만** 사용해 길이를 측정하고 폐기
  - 본문 자체는 RawEvent에 보존하지 않는다 (보안/메모리 정책)
  - timestamp가 없는 dataset은 합성된 1초 간격 epoch (analysis는 sample_size로 평가)
  - tokenizer 의존성을 피하기 위해 길이는 단어 수(naive)로 근사

사용:
  workloads ingest --source huggingface-dataset --input <dataset_id_in_manifest> --store ...
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ClassVar

from ..datasets.manifest import find as find_dataset
from .base import IngestionAdapter, MetricSample, RawEvent


def _word_count(value: Any) -> int | None:
    """본문 → naive 단어 수. dict/list는 재귀 합."""
    if value is None:
        return None
    if isinstance(value, str):
        return len(value.split()) if value else 0
    if isinstance(value, list):
        total = 0
        for v in value:
            n = _word_count(v)
            if n is not None:
                total += n
        return total or None
    if isinstance(value, dict):
        # role/content 패턴 우선
        if "content" in value:
            return _word_count(value.get("content"))
        total = 0
        for v in value.values():
            n = _word_count(v)
            if n is not None:
                total += n
        return total or None
    return None


def _conversation_length(conv: Any) -> tuple[int, int]:
    """(turn count, total user/assistant turns) 추출. 다양한 schema 흡수."""
    if not isinstance(conv, list):
        return 0, 0
    return len(conv), sum(1 for m in conv if isinstance(m, dict) and m.get("role"))


class HuggingFaceDatasetAdapter(IngestionAdapter):
    """HuggingFace datasets에서 RawEvent를 합성한다.

    source: dataset entry id (manifest에 등록된 것). load_dataset이 lazy fetch.
    """

    name: ClassVar[str] = "huggingface-dataset"

    def __init__(self, *, max_rows: int | None = 5000) -> None:
        self.max_rows = max_rows

    def stream_events(self, source: str | Path | dict[str, Any]) -> Iterator[RawEvent]:
        if isinstance(source, dict):
            entry_id = str(source.get("id") or source.get("dataset_id"))
        else:
            entry_id = str(source)
        entry = find_dataset(entry_id)
        if entry.kind != "huggingface-dataset":
            raise ValueError(f"{entry_id} is not a huggingface-dataset (kind={entry.kind})")

        try:
            from datasets import load_dataset  # type: ignore[import-not-found]
        except ImportError as e:
            raise RuntimeError(
                "huggingface 'datasets' package required; install with `pip install -e '.[bench]'`"
            ) from e

        kwargs: dict[str, Any] = {"path": entry.hf_path, "split": entry.hf_split}
        if entry.hf_subset:
            kwargs["name"] = entry.hf_subset
        if entry.hf_streaming:
            kwargs["streaming"] = True

        ds = load_dataset(**kwargs)

        cmap = entry.columns
        in_field = cmap.get("input_text") or cmap.get("prompts") or cmap.get("problem_statement")
        out_field = cmap.get("output_text") or cmap.get("patch") or cmap.get("response")
        conv_field = cmap.get("conversation")
        model_field = cmap.get("model")

        ts0 = datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp()

        for i, row in enumerate(ds):
            if self.max_rows is not None and i >= self.max_rows:
                break
            if not isinstance(row, dict):
                continue

            input_tokens: int | None = None
            output_tokens: int | None = None
            conv_id: str | None = None
            n_turns = 0

            if conv_field and conv_field in row:
                conv_val = row[conv_field]
                turns, _ = _conversation_length(conv_val)
                if turns >= 1:
                    conv_id = f"{entry.id}-{i}"
                    n_turns = turns
                    input_tokens = _word_count(conv_val)

            if in_field and in_field in row:
                wc = _word_count(row[in_field])
                input_tokens = (input_tokens or 0) + (wc or 0) if wc else input_tokens
            if out_field and out_field in row:
                wc = _word_count(row[out_field])
                output_tokens = wc

            ts = datetime.fromtimestamp(ts0 + float(i), tz=timezone.utc)
            yield RawEvent(
                event_id=f"{entry.id}:{i}",
                ts=ts,
                kind="request_end",
                req_id=f"{entry.id}-{i}",
                conversation_id=conv_id,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_tokens=None,
                ttft_ms=None,
                e2e_ms=None,
                itl_ms=None,
                status="success",
                model=row.get(model_field) if model_field else None,
                route=entry.id,
                raw={"hf_id": entry.id, "case_id": entry.case_id, "turns": n_turns},
            )

    def stream_metrics(self, source: str | Path | dict[str, Any]) -> Iterator[MetricSample]:
        return iter(())
