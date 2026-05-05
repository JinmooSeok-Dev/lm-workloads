"""Dataset manifest loader + lazy fetch + filesystem cache.

흐름:
  load_manifest() → list[DatasetEntry]
  ensure_local(entry) → Path (cache hit이면 즉시, miss면 download + SHA 검증)
"""

from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_MANIFEST = Path(__file__).resolve().parents[3] / "configs" / "datasets" / "manifest.yaml"


@dataclass(frozen=True)
class DatasetEntry:
    id: str
    kind: str
    url: str = ""
    license: str = ""
    citation: str = ""
    homepage: str = ""
    sha256: str = ""
    bytes: int = 0
    columns: dict[str, str] = field(default_factory=dict)
    notes: str = ""
    # HuggingFace 전용 필드 (kind=huggingface-dataset)
    hf_path: str = ""
    hf_subset: str = ""
    hf_split: str = "train"
    hf_streaming: bool = True
    # 분류 라벨 — LabeledCategorizer가 case_id로 사용 (선택)
    case_id: str = ""
    case_stage: int = 0

    @property
    def filename(self) -> str:
        if not self.url:
            return f"{self.id}.bin"
        return self.url.rsplit("/", 1)[-1]


def cache_root() -> Path:
    """Resolve cache directory: $LM_WORKLOADS_CACHE > $XDG_CACHE_HOME > ~/.cache."""
    env_override = os.environ.get("LM_WORKLOADS_CACHE")
    if env_override:
        return Path(env_override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "lm-workloads"


def resolve_cache_path(entry: DatasetEntry) -> Path:
    return cache_root() / "traces" / entry.id / entry.filename


def load_manifest(path: Path | str | None = None) -> list[DatasetEntry]:
    p = Path(path) if path else DEFAULT_MANIFEST
    with open(p, encoding="utf-8") as f:
        doc = yaml.safe_load(f) or {}
    raw = doc.get("datasets") or []
    out: list[DatasetEntry] = []
    for r in raw:
        out.append(
            DatasetEntry(
                id=str(r["id"]),
                kind=str(r["kind"]),
                url=str(r.get("url", "") or ""),
                license=str(r.get("license", "")),
                citation=str(r.get("citation", "")),
                homepage=str(r.get("homepage", "")),
                sha256=str(r.get("sha256", "") or ""),
                bytes=int(r.get("bytes", 0) or 0),
                columns=dict(r.get("columns", {}) or {}),
                notes=str(r.get("notes", "")),
                hf_path=str(r.get("hf_path", "") or ""),
                hf_subset=str(r.get("hf_subset", "") or ""),
                hf_split=str(r.get("hf_split", "train") or "train"),
                hf_streaming=bool(r.get("hf_streaming", True)),
                case_id=str(r.get("case_id", "") or ""),
                case_stage=int(r.get("case_stage", 0) or 0),
            )
        )
    return out


def list_datasets(path: Path | str | None = None) -> list[DatasetEntry]:
    return load_manifest(path)


def find(dataset_id: str, path: Path | str | None = None) -> DatasetEntry:
    for e in load_manifest(path):
        if e.id == dataset_id:
            return e
    raise KeyError(f"dataset not in manifest: {dataset_id}")


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_local(
    entry: DatasetEntry,
    *,
    force: bool = False,
    quiet: bool = False,
    fetcher=None,
) -> Path:
    """Cache hit이면 즉시 반환. miss/force/SHA mismatch면 download.

    fetcher: testing용 hook. 시그니처 (url, dst_path) -> None.
    """
    dst = resolve_cache_path(entry)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not force:
        if entry.sha256 and _sha256(dst) != entry.sha256:
            if not quiet:
                print(f"[datasets] sha mismatch for {entry.id}, refetching", flush=True)
        else:
            return dst

    tmp = dst.with_suffix(dst.suffix + ".part")
    if not quiet:
        print(f"[datasets] fetching {entry.id} → {dst}", flush=True)
    if fetcher is not None:
        fetcher(entry.url, tmp)
    else:
        _download(entry.url, tmp)
    if entry.sha256:
        actual = _sha256(tmp)
        if actual != entry.sha256:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"sha256 mismatch for {entry.id}: expected {entry.sha256}, got {actual}"
            )
    shutil.move(str(tmp), str(dst))
    return dst


def _download(url: str, dst: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "lm-workloads/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dst, "wb") as f:
        shutil.copyfileobj(r, f)


def iter_kind(kind: str) -> Iterable[DatasetEntry]:
    return (e for e in load_manifest() if e.kind == kind)
