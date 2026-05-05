"""Cluster → markdown report.

run_cycle 없이도 store에 누적된 데이터로부터 cluster를 만들고 사람이 읽을 수 있는
요약을 출력한다 (workloads analyze 명령에서 호출).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from ..analysis.categorize import HybridCategorizer
from ..analysis.cluster import WorkloadCluster
from ..analysis.labeled import LabeledCategorizer, is_labeled_source
from ..normalize.store import DuckDBStore


def analyze_store(
    store_path: str | Path,
    *,
    source: str | None = None,
) -> list[WorkloadCluster]:
    """Store의 모든(or 특정 source) requests를 cluster로 변환."""
    store = DuckDBStore(store_path)
    df = store.query_requests(source=source)
    store.close()
    if df.empty:
        return []

    clusters: list[WorkloadCluster] = []
    if source and is_labeled_source(source):
        clusters.extend(LabeledCategorizer().categorize(df))
    else:
        # source 미지정 or 일반 트래픽 → labeled + hybrid 둘 다 시도
        clusters.extend(LabeledCategorizer().categorize(df))
        clusters.extend(HybridCategorizer().categorize(df))
    return clusters


def render_markdown(clusters: Iterable[WorkloadCluster]) -> str:
    """cluster 리스트 → 사람이 읽는 markdown 요약."""
    items = list(clusters)
    if not items:
        return "# Workload Analysis\n\n_(no clusters)_\n"

    lines: list[str] = ["# Workload Analysis", ""]
    lines.append(f"Total clusters: **{len(items)}**")
    lines.append("")
    lines.append("| cluster_id | source | case_id | n | qps | input p50→p90 | output p50→p90 | multi-turn | snowball | prefix-hit |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for c in items:
        snowball = "✓" if c.snowball is not None else "—"
        mt = f"{c.multi_turn_share:.0%}" if c.multi_turn_share else "—"
        ratio = f"{c.prefix_cache_hit_ratio:.2f}" if c.prefix_cache_hit_ratio is not None else "—"
        lines.append(
            f"| `{c.cluster_id[:40]}` | {c.case_source} | `{c.case_id or '-'}` | {c.request_count} | "
            f"{c.qps_mean:.2f} | {int(c.input_tokens_p50)}→{int(c.input_tokens_p90)} | "
            f"{int(c.output_tokens_p50)}→{int(c.output_tokens_p90)} | {mt} | {snowball} | {ratio} |"
        )
    lines.append("")

    # 케이스별 요약
    by_case: dict[str, int] = {}
    for c in items:
        by_case[c.case_id or "unmatched"] = by_case.get(c.case_id or "unmatched", 0) + 1
    lines.append("## By case")
    lines.append("")
    for case, n in sorted(by_case.items(), key=lambda kv: -kv[1]):
        lines.append(f"- `{case}` × {n}")
    lines.append("")
    return "\n".join(lines)
