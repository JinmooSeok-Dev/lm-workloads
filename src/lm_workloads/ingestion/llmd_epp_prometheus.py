"""llm-d EPP(Endpoint Picker) Prometheus 어댑터.

llm-d의 EPP는 inference gateway의 ext_proc/ext_authz 단에서 모델 라우팅을
담당하며, 다음과 같은 메트릭을 자체 Prometheus endpoint(`/metrics`)로 노출한다.

수집 대상 (사용자 요청 패턴 추출에 의미 있는 것만):
  - inference_model_*                : 모델별 요청 카운트/토큰 분포
  - inference_request_*              : 요청 latency / queue 시간
  - epp_*                            : EPP 자체 처리 메트릭 (요청 수, 라우팅 결정)
  - llm_*                            : llm-d 공통 prefix (버전별 변동)

서버 동작 메트릭(KV cache, batching state, scheduling 결정 등)은 스킵.
"""

from __future__ import annotations

from typing import ClassVar

from .prometheus_base import PrometheusAdapterBase


class LlmdEppPrometheusAdapter(PrometheusAdapterBase):
    name: ClassVar[str] = "llm-d-epp"

    # llm-d EPP가 export하는 메트릭 prefix. 실제 메트릭명은 버전에 따라 다소
    # 변동할 수 있어 폭넓게 잡되, 서버 내부 동작 metric은 의도적 제외.
    METRIC_FILTERS: ClassVar[tuple[str, ...]] = (
        "inference_model_request",
        "inference_request_duration",
        "inference_request_queue",
        "inference_pool_ready_pods",
        "epp_request",
        "epp_routing",
        "llm_request",
    )
