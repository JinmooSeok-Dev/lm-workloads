"""External dataset manifest + lazy fetch + cache.

본 repo는 trace 본문을 포함하지 않는다. ``DatasetEntry``로 manifest를 읽고,
``ensure_local()``로 처음 호출 시 ``~/.cache/lm-workloads/traces/``에 다운로드.
"""

from __future__ import annotations

from .manifest import (
    DatasetEntry,
    cache_root,
    ensure_local,
    list_datasets,
    load_manifest,
    resolve_cache_path,
)

__all__ = [
    "DatasetEntry",
    "cache_root",
    "ensure_local",
    "list_datasets",
    "load_manifest",
    "resolve_cache_path",
]
