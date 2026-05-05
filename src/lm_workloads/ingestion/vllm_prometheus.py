"""vLLM `/metrics` 어댑터.

수집 대상은 사용자 요청 패턴 추출에 의미 있는 메트릭만:
  - vllm:request_prompt_tokens_*       : input 토큰 분포 (histogram)
  - vllm:request_generation_tokens_*   : output 토큰 분포 (histogram)
  - vllm:e2e_request_latency_*         : e2e latency (SLO 관측)
  - vllm:time_to_first_token_*         : TTFT (SLO 관측)
  - vllm:num_requests_running/waiting  : QPS / queueing (arrival 추정)
  - vllm:request_success_total         : 성공 카운터

서버 동작 메트릭(KV cache util, batching state 등)은 스킵. 본 솔루션 범위 밖.
"""

from __future__ import annotations

from typing import ClassVar

from .prometheus_base import PrometheusAdapterBase


class VllmPrometheusAdapter(PrometheusAdapterBase):
    name: ClassVar[str] = "vllm-prom"

    # 사용자 요청 패턴 관련 메트릭만. KV/cache/batching은 의도적 제외.
    METRIC_FILTERS: ClassVar[tuple[str, ...]] = (
        "vllm:request_prompt_tokens",
        "vllm:request_generation_tokens",
        "vllm:e2e_request_latency",
        "vllm:time_to_first_token",
        "vllm:time_per_output_token",
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        "vllm:num_requests_swapped",
        "vllm:request_success_total",
        "vllm:prompt_tokens_total",
        "vllm:generation_tokens_total",
    )
