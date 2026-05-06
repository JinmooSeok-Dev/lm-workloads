"""Discovered → curated 자동 promote 알고리즘.

핵심:
  여러 run에 걸쳐 동일한 *signature* 의 cluster가 반복 발견되면 안정적이라고 판단,
  대표 case 1개를 curated YAML에 추가하고 동일 signature의 discovered 케이스는 제거.

Signature = (stage, multi_turn, log10-bucketed input p90, log10-bucketed output p90).
서로 다른 KMeans run이 다른 case_id를 부여해도 signature가 같으면 동일 워크로드로 간주.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml

from .catalog import (
    _DEFAULT_CASES_YAML,
    _DEFAULT_DISCOVERED_JSONL,
)


@dataclass(frozen=True)
class CaseSignature:
    """Discovered case의 안정성 비교용 지문."""

    stage: int
    multi_turn: bool
    input_bucket: int    # floor(log10(p90+1)) 정수 단위
    output_bucket: int

    @property
    def key(self) -> str:
        mt = "mt" if self.multi_turn else "st"
        return f"auto-stage{self.stage}-{mt}-in{self.input_bucket}-out{self.output_bucket}"


@dataclass
class PromotionGroup:
    """Signature가 같은 discovered case들의 묶음."""

    signature: CaseSignature
    case_dicts: list[dict]

    @property
    def occurrences(self) -> int:
        return len(self.case_dicts)

    @property
    def mean_confidence(self) -> float:
        if not self.case_dicts:
            return 0.0
        return sum(float(d.get("confidence", 0.0)) for d in self.case_dicts) / len(self.case_dicts)

    @property
    def representative(self) -> dict:
        return max(self.case_dicts, key=lambda d: float(d.get("confidence", 0.0)))


def _bucket(value: float | None) -> int:
    """log10 기반 정수 bucket. 값이 None/0 이면 0 반환."""
    if value is None or value <= 0:
        return 0
    return int(math.floor(math.log10(float(value) + 1.0)))


def _signature(case_dict: dict) -> CaseSignature:
    in_p90 = (case_dict.get("input_tokens") or {}).get("p90_hint")
    out_p90 = (case_dict.get("output_tokens") or {}).get("p90_hint")
    return CaseSignature(
        stage=int(case_dict.get("stage", 2)),
        multi_turn=bool(case_dict.get("multi_turn", False)),
        input_bucket=_bucket(in_p90),
        output_bucket=_bucket(out_p90),
    )


def group_discovered_by_signature(
    discovered_jsonl: Path | None = None,
) -> list[PromotionGroup]:
    """discovered jsonl을 읽어 signature별로 그룹화."""
    discovered_jsonl = discovered_jsonl or _DEFAULT_DISCOVERED_JSONL
    if not discovered_jsonl.exists():
        return []

    by_sig: dict[CaseSignature, list[dict]] = defaultdict(list)
    with discovered_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            by_sig[_signature(d)].append(d)
    return [PromotionGroup(signature=sig, case_dicts=cases) for sig, cases in by_sig.items()]


@dataclass(frozen=True)
class AutoPromoteResult:
    promoted: list[str]      # 새 stable case_id 리스트
    skipped: list[str]       # 임계 미달로 보류된 signature key
    occurrences: dict[str, int]  # signature.key → occurrence count


def auto_promote(
    *,
    min_occurrences: int = 3,
    min_confidence: float = 0.4,
    cases_yaml: Path | None = None,
    discovered_jsonl: Path | None = None,
    dry_run: bool = False,
) -> AutoPromoteResult:
    """안정적으로 반복 발견된 discovered case를 자동 승격.

    Parameters
    ----------
    min_occurrences : 같은 signature가 N번 이상 나타나야 함 (안정성)
    min_confidence  : 그룹 평균 silhouette ≥ 임계
    dry_run         : True면 파일은 건드리지 않고 결과만 보고

    Returns
    -------
    AutoPromoteResult
    """
    cases_yaml = cases_yaml or _DEFAULT_CASES_YAML
    discovered_jsonl = discovered_jsonl or _DEFAULT_DISCOVERED_JSONL

    groups = group_discovered_by_signature(discovered_jsonl)
    promoted_keys: list[str] = []
    skipped_keys: list[str] = []
    occurrences: dict[str, int] = {}
    promoted_payload: list[dict] = []
    promoted_signatures: set[CaseSignature] = set()

    for g in groups:
        occurrences[g.signature.key] = g.occurrences
        if g.occurrences < min_occurrences or g.mean_confidence < min_confidence:
            skipped_keys.append(g.signature.key)
            continue
        promoted_signatures.add(g.signature)
        promoted_keys.append(g.signature.key)
        promoted_payload.append(_to_curated_payload(g))

    if dry_run or not promoted_payload:
        return AutoPromoteResult(
            promoted=promoted_keys, skipped=skipped_keys, occurrences=occurrences,
        )

    # cases.yaml에 append (id 충돌 시 skip)
    if cases_yaml.exists():
        with cases_yaml.open("r", encoding="utf-8") as f:
            catalog = yaml.safe_load(f) or {}
    else:
        catalog = {}
    existing_ids = {c.get("id") for c in (catalog.get("cases") or [])}
    fresh: list[dict] = [p for p in promoted_payload if p["id"] not in existing_ids]
    catalog.setdefault("cases", []).extend(fresh)

    cases_yaml.parent.mkdir(parents=True, exist_ok=True)
    with cases_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(catalog, f, allow_unicode=True, sort_keys=False)

    # discovered jsonl rewrite — 승격된 signature의 case들 제거
    kept: list[str] = []
    with discovered_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if _signature(d) in promoted_signatures:
                continue
            kept.append(line)
    with discovered_jsonl.open("w", encoding="utf-8") as f:
        if kept:
            f.write("\n".join(kept) + "\n")

    return AutoPromoteResult(
        promoted=[p["id"] for p in fresh],
        skipped=skipped_keys,
        occurrences=occurrences,
    )


def _to_curated_payload(group: PromotionGroup) -> dict:
    """대표 case + signature-based stable ID 로 curated payload 생성."""
    rep = dict(group.representative)
    rep["id"] = group.signature.key
    rep["source"] = "curated"
    rep["confidence"] = 1.0
    rep["name"] = rep.get("name") or f"Auto-promoted {group.signature.key}"
    rep["description"] = (
        f"Auto-promoted from {group.occurrences} discovered runs "
        f"(mean silhouette={group.mean_confidence:.2f})."
    )
    tags = list(rep.get("tags") or [])
    if "auto-promoted" not in tags:
        tags.append("auto-promoted")
    rep["tags"] = tags
    rep["discovered_run_id"] = None
    return rep


def list_candidates(
    *,
    min_occurrences: int = 1,
    min_confidence: float = 0.0,
    discovered_jsonl: Path | None = None,
) -> list[PromotionGroup]:
    """임계를 만족하는 promotion 후보 그룹 조회 (사람 검토용)."""
    return [
        g for g in group_discovered_by_signature(discovered_jsonl)
        if g.occurrences >= min_occurrences and g.mean_confidence >= min_confidence
    ]


def iter_groups(
    discovered_jsonl: Path | None = None,
) -> Iterable[PromotionGroup]:
    return iter(group_discovered_by_signature(discovered_jsonl))
