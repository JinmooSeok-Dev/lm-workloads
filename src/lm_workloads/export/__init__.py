from .aiperf_args import AiperfArgsExporter
from .base import ConversionWarning, ExportResult, SpecExporter
from .guidellm_args import GuidellmArgsExporter
from .lmtune_profile import LmtuneProfileExporter
from .native_yaml import NativeYamlExporter

# 이름 → exporter 클래스 매핑 (CLI에서 --format 으로 선택)
_BUILTIN: dict[str, type[SpecExporter]] = {
    NativeYamlExporter.name: NativeYamlExporter,
    LmtuneProfileExporter.name: LmtuneProfileExporter,
    AiperfArgsExporter.name: AiperfArgsExporter,
    GuidellmArgsExporter.name: GuidellmArgsExporter,
}


def get_exporter(name: str, **kwargs) -> SpecExporter:
    cls = _BUILTIN.get(name)
    if cls is None:
        raise KeyError(f"unknown exporter: {name!r} (registered: {list(_BUILTIN)})")
    return cls(**kwargs)


__all__ = [
    "AiperfArgsExporter",
    "ConversionWarning",
    "ExportResult",
    "GuidellmArgsExporter",
    "LmtuneProfileExporter",
    "NativeYamlExporter",
    "SpecExporter",
    "get_exporter",
]
