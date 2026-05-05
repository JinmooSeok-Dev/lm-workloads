from .base import ExportResult, SpecExporter
from .native_yaml import NativeYamlExporter

# 이름 → exporter 클래스 매핑 (CLI에서 --format 으로 선택)
_BUILTIN: dict[str, type[SpecExporter]] = {
    NativeYamlExporter.name: NativeYamlExporter,
}


def get_exporter(name: str, **kwargs) -> SpecExporter:
    cls = _BUILTIN.get(name)
    if cls is None:
        raise KeyError(f"unknown exporter: {name!r} (registered: {list(_BUILTIN)})")
    return cls(**kwargs)


__all__ = [
    "ExportResult",
    "NativeYamlExporter",
    "SpecExporter",
    "get_exporter",
]
