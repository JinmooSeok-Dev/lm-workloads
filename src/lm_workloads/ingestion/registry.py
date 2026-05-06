"""Ingestion adapter 레지스트리.

내부 어댑터를 빠르게 lookup하기 위한 정적 매핑. 외부 패키지의 어댑터는
pyproject.toml의 [project.entry-points."lm_workloads.adapters"]를 통해
load한다 (plugins.py 참조).
"""

from __future__ import annotations

from .azure_llm_trace import AzureLlmTraceAdapter
from .base import IngestionAdapter
from .huggingface_dataset import HuggingFaceDatasetAdapter
from .litellm_proxy import LitellmProxyAdapter
from .llmd_epp_prometheus import LlmdEppPrometheusAdapter
from .llmd_gateway import LlmdGatewayLogAdapter
from .mooncake_trace import MooncakeTraceAdapter
from .prodstack_router import ProdStackRouterLogAdapter, ProdStackRouterPromAdapter
from .vllm_prometheus import VllmPrometheusAdapter
from .vllm_request_log import VllmRequestLogAdapter

_BUILTIN: dict[str, type[IngestionAdapter]] = {
    VllmRequestLogAdapter.name: VllmRequestLogAdapter,
    VllmPrometheusAdapter.name: VllmPrometheusAdapter,
    LlmdGatewayLogAdapter.name: LlmdGatewayLogAdapter,
    LlmdEppPrometheusAdapter.name: LlmdEppPrometheusAdapter,
    ProdStackRouterLogAdapter.name: ProdStackRouterLogAdapter,
    ProdStackRouterPromAdapter.name: ProdStackRouterPromAdapter,
    HuggingFaceDatasetAdapter.name: HuggingFaceDatasetAdapter,
    AzureLlmTraceAdapter.name: AzureLlmTraceAdapter,
    MooncakeTraceAdapter.name: MooncakeTraceAdapter,
    LitellmProxyAdapter.name: LitellmProxyAdapter,
}


def get_adapter(name: str) -> IngestionAdapter:
    """이름으로 어댑터 인스턴스를 가져온다.

    Raises:
        KeyError: 등록되지 않은 어댑터명.
    """
    cls = _BUILTIN.get(name)
    if cls is None:
        raise KeyError(f"unknown ingestion adapter: {name!r} (registered: {list(_BUILTIN)})")
    return cls()


def list_adapters() -> list[str]:
    return sorted(_BUILTIN.keys())
