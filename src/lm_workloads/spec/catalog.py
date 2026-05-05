"""워크로드 분류 카탈로그 (YAML 로더 + 동적 레지스트리).

3계층:

  Group (도메인 대분류)  →  Case (구체 워크로드)  →  Stage (TTFT/ITL/P99 민감도)

진화 정책:
  - 정적 진실 소스: ``configs/catalog/cases.yaml`` (curated)
  - 자동 발견: ``data/discovered/cases.jsonl`` (discovered, 비지도 클러스터링)
  - 사람이 discovered → curated 로 promote (workloads catalog promote)

본 모듈은 YAML/JSONL을 읽어 ``CatalogRegistry``를 구성하고, 런타임에 케이스를
추가/수정/제거하는 API를 노출한다. 분류기/exporter 는 ``CatalogRegistry``를
참조해 라벨을 결정한다.

aiperf 호환성은 multi_turn과 arrival_hint에서 derived(YAML에서 explicit override 가능):
  - multi_turn=True   → aiperf_mode=user_centric
  - multi_turn=False  → aiperf_mode=concurrency
  - arrival_hint ∈ {diurnal, replay} → aiperf_runnable=False (raw_openai 필요)
  - 그 외                                   → aiperf_runnable=True
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Literal

import yaml


# ────────────────────────────────────────────────────────────────────────────
# 거친 입자 enum (분류기/exporter type-checked switch용)
# ────────────────────────────────────────────────────────────────────────────

Category = Literal[
    "autocomplete",
    "chat",
    "agent",
    "rag",
    "batch",
    "tool_use",
    "embedding",
    "reasoning",
    "unknown",
]

Stage = Literal[1, 2, 3]

Role = Literal[
    "planner",
    "reasoner",
    "verifier",
    "executor",
    "tool_executor",
    "solo",
    "unknown",
]

DistFamily = Literal[
    "uniform",
    "normal",
    "lognormal",
    "zipf",
    "bimodal",
    "empirical",
    "constant",
]

ArrivalKind = Literal[
    "constant",
    "poisson",
    "diurnal",
    "burst",
    "replay",
]

WorkloadGroup = str  # YAML에서 그룹 추가가 자유롭도록 str로 둔다.

CaseSource = Literal["curated", "discovered"]
AiperfMode = Literal["concurrency", "user_centric"]


# ────────────────────────────────────────────────────────────────────────────
# 자료구조
# ────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class TokenRange:
    typical_min: int
    typical_max: int
    p90_hint: int | None = None


@dataclass(frozen=True)
class WorkloadCase:
    """카탈로그 1 항목."""

    id: str
    group: WorkloadGroup
    name: str
    description: str
    category: Category
    stage: Stage
    multi_turn: bool
    input_tokens: TokenRange
    output_tokens: TokenRange
    typical_turns: tuple[int, int] | None = None
    typical_role: Role = "solo"
    arrival_hint: ArrivalKind = "poisson"
    lmtune_case_id: str | None = None
    tags: tuple[str, ...] = ()
    source: CaseSource = "curated"
    confidence: float = 1.0
    discovered_run_id: str | None = None
    # aiperf 호환 (derived; YAML에서 explicit override 가능)
    aiperf_runnable: bool = True
    aiperf_mode: AiperfMode = "concurrency"


@dataclass
class CatalogRegistry:
    """런타임 카탈로그. 추가/수정/제거 가능."""

    groups: dict[WorkloadGroup, str] = field(default_factory=dict)
    cases: dict[str, WorkloadCase] = field(default_factory=dict)
    lmtune_case_hint: dict[tuple[Category, Stage], str] = field(default_factory=dict)

    # ─── 조회 ─────────────────────────────────────────────────────────────
    def find(self, case_id: str) -> WorkloadCase | None:
        return self.cases.get(case_id)

    def in_group(self, group: WorkloadGroup) -> tuple[WorkloadCase, ...]:
        return tuple(c for c in self.cases.values() if c.group == group)

    def multi_turn(self) -> tuple[WorkloadCase, ...]:
        return tuple(c for c in self.cases.values() if c.multi_turn)

    def single_turn(self) -> tuple[WorkloadCase, ...]:
        return tuple(c for c in self.cases.values() if not c.multi_turn)

    def for_stage(self, stage: Stage) -> tuple[WorkloadCase, ...]:
        return tuple(c for c in self.cases.values() if c.stage == stage)

    def by_source(self, source: CaseSource) -> tuple[WorkloadCase, ...]:
        return tuple(c for c in self.cases.values() if c.source == source)

    def all(self) -> tuple[WorkloadCase, ...]:
        return tuple(self.cases.values())

    # ─── 변경 ─────────────────────────────────────────────────────────────
    def register(self, case: WorkloadCase, *, overwrite: bool = False) -> None:
        if not overwrite and case.id in self.cases:
            raise ValueError(f"case already registered: {case.id}")
        self.cases[case.id] = case

    def update(self, case_id: str, **fields) -> WorkloadCase:
        existing = self.cases.get(case_id)
        if existing is None:
            raise KeyError(f"unknown case: {case_id}")
        updated = replace(existing, **fields)
        self.cases[case_id] = updated
        return updated

    def remove(self, case_id: str) -> None:
        self.cases.pop(case_id, None)

    def add_group(self, group: WorkloadGroup, description: str = "") -> None:
        self.groups.setdefault(group, description)


# ────────────────────────────────────────────────────────────────────────────
# YAML / JSONL 로딩
# ────────────────────────────────────────────────────────────────────────────

_DEFAULT_CASES_YAML = (
    Path(__file__).resolve().parents[3] / "configs" / "catalog" / "cases.yaml"
)
_DEFAULT_DISCOVERED_JSONL = (
    Path(__file__).resolve().parents[3] / "data" / "discovered" / "cases.jsonl"
)


def _derive_aiperf(arrival_hint: str, multi_turn: bool) -> tuple[bool, AiperfMode]:
    runnable = arrival_hint not in {"diurnal", "replay"}
    mode: AiperfMode = "user_centric" if multi_turn else "concurrency"
    return runnable, mode


def _parse_case_dict(d: dict, *, default_source: CaseSource) -> WorkloadCase:
    arrival_hint = d.get("arrival_hint", "poisson")
    multi_turn = bool(d.get("multi_turn", False))
    derived_runnable, derived_mode = _derive_aiperf(arrival_hint, multi_turn)

    typical_turns = d.get("typical_turns")
    if typical_turns is not None:
        typical_turns = (int(typical_turns[0]), int(typical_turns[1]))

    return WorkloadCase(
        id=d["id"],
        group=d["group"],
        name=d["name"],
        description=d.get("description", ""),
        category=d["category"],
        stage=d["stage"],
        multi_turn=multi_turn,
        typical_turns=typical_turns,
        input_tokens=TokenRange(**d["input_tokens"]),
        output_tokens=TokenRange(**d["output_tokens"]),
        typical_role=d.get("typical_role", "solo"),
        arrival_hint=arrival_hint,
        lmtune_case_id=d.get("lmtune_case_id"),
        tags=tuple(d.get("tags", ())),
        source=d.get("source", default_source),
        confidence=float(d.get("confidence", 1.0)),
        discovered_run_id=d.get("discovered_run_id"),
        aiperf_runnable=bool(d.get("aiperf_runnable", derived_runnable)),
        aiperf_mode=d.get("aiperf_mode", derived_mode),
    )


def load_catalog(
    *,
    cases_yaml: Path | None = None,
    discovered_jsonl: Path | None = None,
) -> CatalogRegistry:
    """카탈로그를 YAML(curated) + JSONL(discovered)로부터 빌드.

    Parameters
    ----------
    cases_yaml : 명시 안 하면 ``configs/catalog/cases.yaml`` 사용.
    discovered_jsonl : 명시 안 하면 ``data/discovered/cases.jsonl`` 사용.
                       파일이 없으면 무시 (discovered 비어있는 신규 환경).
    """
    cases_yaml = cases_yaml or _DEFAULT_CASES_YAML
    discovered_jsonl = discovered_jsonl or _DEFAULT_DISCOVERED_JSONL

    reg = CatalogRegistry()

    if cases_yaml.exists():
        with cases_yaml.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        api = data.get("apiVersion")
        if api != "workloads/catalog/v1alpha1":
            raise ValueError(f"unsupported catalog apiVersion: {api}")
        reg.groups = dict(data.get("groups", {}))
        for case_d in data.get("cases", []):
            reg.register(_parse_case_dict(case_d, default_source="curated"))
        # lmtune_case_hint: list of dict로 표기 (YAML mapping key는 hashable이어야 하므로)
        for entry in data.get("lmtune_case_hint", []) or []:
            cat = entry["category"]
            stg = int(entry["stage"])
            reg.lmtune_case_hint[(cat, stg)] = entry["lmtune_id"]

    if discovered_jsonl.exists():
        with discovered_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                reg.register(_parse_case_dict(d, default_source="discovered"))

    return reg


def append_discovered_case(
    case: WorkloadCase,
    *,
    discovered_jsonl: Path | None = None,
) -> None:
    """비지도 클러스터링이 발견한 케이스를 discovered store에 append-only 기록."""
    discovered_jsonl = discovered_jsonl or _DEFAULT_DISCOVERED_JSONL
    discovered_jsonl.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "id": case.id,
        "group": case.group,
        "name": case.name,
        "description": case.description,
        "category": case.category,
        "stage": case.stage,
        "multi_turn": case.multi_turn,
        "typical_turns": list(case.typical_turns) if case.typical_turns else None,
        "input_tokens": {
            "typical_min": case.input_tokens.typical_min,
            "typical_max": case.input_tokens.typical_max,
            "p90_hint": case.input_tokens.p90_hint,
        },
        "output_tokens": {
            "typical_min": case.output_tokens.typical_min,
            "typical_max": case.output_tokens.typical_max,
            "p90_hint": case.output_tokens.p90_hint,
        },
        "typical_role": case.typical_role,
        "arrival_hint": case.arrival_hint,
        "lmtune_case_id": case.lmtune_case_id,
        "tags": list(case.tags),
        "source": "discovered",
        "confidence": case.confidence,
        "discovered_run_id": case.discovered_run_id,
        "aiperf_runnable": case.aiperf_runnable,
        "aiperf_mode": case.aiperf_mode,
    }
    with discovered_jsonl.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def promote_to_curated(
    case_ids: Iterable[str],
    *,
    cases_yaml: Path | None = None,
    discovered_jsonl: Path | None = None,
) -> int:
    """discovered 케이스를 curated YAML에 추가하고 discovered store에서 제거.

    Returns: 승격된 케이스 수.
    """
    cases_yaml = cases_yaml or _DEFAULT_CASES_YAML
    discovered_jsonl = discovered_jsonl or _DEFAULT_DISCOVERED_JSONL

    if not discovered_jsonl.exists():
        return 0

    promote_set = set(case_ids)
    kept_lines: list[str] = []
    promoted: list[dict] = []
    with discovered_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("id") in promote_set:
                d["source"] = "curated"
                d["confidence"] = 1.0
                promoted.append(d)
            else:
                kept_lines.append(line)

    if not promoted:
        return 0

    # cases.yaml load → append → write back (정렬은 그룹별 순서 유지)
    with cases_yaml.open("r", encoding="utf-8") as f:
        catalog = yaml.safe_load(f) or {}
    catalog.setdefault("cases", []).extend(promoted)
    with cases_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(catalog, f, allow_unicode=True, sort_keys=False)

    with discovered_jsonl.open("w", encoding="utf-8") as f:
        if kept_lines:
            f.write("\n".join(kept_lines) + "\n")

    return len(promoted)


# ────────────────────────────────────────────────────────────────────────────
# 모듈 import 시점 lazy default registry
# ────────────────────────────────────────────────────────────────────────────

_default_registry: CatalogRegistry | None = None


def default_registry() -> CatalogRegistry:
    """프로세스당 1개 lazy 캐시된 기본 카탈로그."""
    global _default_registry
    if _default_registry is None:
        _default_registry = load_catalog()
    return _default_registry


def reload_default_registry() -> CatalogRegistry:
    """카탈로그 YAML/JSONL이 변경되었을 때 명시적으로 리로드."""
    global _default_registry
    _default_registry = load_catalog()
    return _default_registry
