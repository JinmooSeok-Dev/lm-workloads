"""WorkloadSpec — 운영 트래픽으로부터 추출된 재현 가능한 워크로드 정의.

apiVersion: workloads/v1alpha1.

설계 원칙:
- 풍부한 표현(분포 family, 다중 quantile, replay artifact, anomaly flag, role)을 손실 없이 보존.
- 본 spec은 본 프로젝트의 정본 출력. 외부 도구/소비 프로젝트가 자기 포맷으로
  변환해 사용하든 그 책임은 소비 측에 있다.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .catalog import ArrivalKind, Category, DistFamily, Role, Stage


class StatSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mean: float
    stddev: float = 0.0
    p50: float | None = None
    p95: float | None = None
    p99: float | None = None
    p999: float | None = None
    max: float | None = None
    # 실측 상한 — 합성기가 이 값을 초과하지 않도록 가이드 (P0)
    observed_max: float | None = None

    @model_validator(mode="after")
    def _quantile_monotone(self) -> StatSummary:
        seq = [self.p50, self.p95, self.p99, self.p999]
        last = -float("inf")
        for q in seq:
            if q is None:
                continue
            if q < last:
                raise ValueError("quantiles must be non-decreasing (p50 ≤ p95 ≤ p99 ≤ p999)")
            last = q
        return self


class ArrivalSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: ArrivalKind
    rate: float | None = None
    duration_sec: float | None = None
    # diurnal
    peak_rate: float | None = None
    valley_rate: float | None = None
    period_sec: float | None = None
    # burst
    burst_factor: float | None = None
    burst_sec: float | None = None
    idle_sec: float | None = None
    # replay
    replay_artifact_uri: str | None = None
    seed: int = 42

    @model_validator(mode="after")
    def _kind_required(self) -> ArrivalSpec:
        if self.kind == "diurnal" and (
            self.peak_rate is None or self.valley_rate is None or self.period_sec is None
        ):
            raise ValueError("diurnal requires peak_rate/valley_rate/period_sec")
        if self.kind == "burst" and (self.burst_factor is None or self.burst_sec is None):
            raise ValueError("burst requires burst_factor/burst_sec")
        if self.kind == "replay" and self.replay_artifact_uri is None:
            raise ValueError("replay requires replay_artifact_uri")
        if self.kind in {"constant", "poisson"} and self.rate is None:
            raise ValueError(f"{self.kind} requires rate")
        return self


_QuantileKey = Literal["p1", "p10", "p50", "p90", "p95", "p99", "p999"]


class DistSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    family: DistFamily
    mean: float | None = None
    stddev: float | None = None
    quantiles: dict[_QuantileKey, float] = Field(default_factory=dict)
    low: float | None = None
    high: float | None = None
    ln_mu: float | None = None
    ln_sigma: float | None = None
    zipf_s: float | None = None
    zipf_clip: int | None = None
    modes: list[tuple[float, float]] | None = None
    samples_uri: str | None = None
    units: Literal["tokens", "ms", "bytes", "count"] = "tokens"
    # 실측 상한 — 합성기가 분포에서 sample 시 이 값으로 clip 권장 (P0)
    observed_max: float | None = None

    @model_validator(mode="after")
    def _family_required(self) -> DistSpec:
        if self.family == "empirical" and self.samples_uri is None:
            raise ValueError("family=empirical requires samples_uri")
        if self.family == "uniform" and (self.low is None or self.high is None):
            raise ValueError("family=uniform requires low/high")
        if self.family == "lognormal" and (self.ln_mu is None or self.ln_sigma is None):
            # mean/stddev로 fallback 허용 (생성기에서 이를 보고 변환)
            if self.mean is None or self.stddev is None:
                raise ValueError("family=lognormal requires ln_mu/ln_sigma or mean/stddev")
        return self


class BurstWindow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: datetime
    end: datetime
    peak_qps: float
    peak_z: float | None = None
    label: str | None = None


class StatusBreakdown(BaseModel):
    """status별 요청 수 — 비율은 합 = total (P0)."""

    model_config = ConfigDict(extra="forbid")

    success: int = 0
    error: int = 0
    timeout: int = 0
    cancelled: int = 0
    unknown: int = 0

    @property
    def total(self) -> int:
        return self.success + self.error + self.timeout + self.cancelled + self.unknown


class TrafficPattern(BaseModel):
    model_config = ConfigDict(extra="forbid")

    qps: StatSummary
    concurrency: StatSummary | None = None
    arrival: ArrivalSpec
    burst_windows: list[BurstWindow] = Field(default_factory=list)
    # P0: 에러/타임아웃 비율 — SLO assertion에서 fail_ratio 임계값 결정에 필수
    error_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    status_breakdown: StatusBreakdown | None = None


class PayloadDistributions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_tokens: DistSpec
    output_tokens: DistSpec
    shared_prefix_length: int = 0
    random_prefix_length: int = 0
    system_prompt_length: int = 0
    prefix_cache_hit_ratio: float | None = Field(default=None, ge=0.0, le=1.0)


class TurnDistribution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_count: StatSummary
    inter_turn_delay_ms: StatSummary | None = None
    multi_turn_share: float = Field(ge=0.0, le=1.0)


class TokenSnowballSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slope_tokens_per_turn: float
    intercept_tokens: float
    r_squared: float = Field(ge=0.0, le=1.0)
    sampled_turns: int = Field(ge=0)


class SLOObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ttft_ms: StatSummary | None = None
    e2e_ms: StatSummary | None = None
    itl_ms: StatSummary | None = None
    tpot_ms: StatSummary | None = None
    throughput_req_per_s: float | None = None
    throughput_tok_per_s: float | None = None


class AnomalyFlags(BaseModel):
    model_config = ConfigDict(extra="forbid")

    burst: bool = False
    snowball: bool = False
    output_long_tail: bool = False
    prefix_cache_breaking: bool = False
    notes: list[str] = Field(default_factory=list)


class TraceArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    uri: str
    format: Literal["jsonl", "parquet", "csv"] = "jsonl"
    schema_version: str = "trace/v1"
    request_count: int = Field(ge=0)
    captured_from: datetime
    captured_to: datetime
    fields: list[str] = Field(default_factory=list)


class ExecutionHint(BaseModel):
    """소비자(autotuning/벤치마크 합성기)에게 즉시 실행 가이드를 제공 (P0).

    - preferred_mode: closed_loop(고정 동시성) vs open_loop(고정 도착률).
      multi-turn/snowball 워크로드는 사용자 응답 대기 때문에 closed_loop가 자연스럽다.
    - concurrency_hint: closed_loop 시 권장 동시성 (Little's Law 도출).
    - target_rate: open_loop 시 권장 도착률.
    - duration_sec: 추천 실험 길이.
    - rationale: 이 모드를 선택한 이유 (자연어 1줄).
    """

    model_config = ConfigDict(extra="forbid")

    preferred_mode: Literal["closed_loop", "open_loop"] = "open_loop"
    concurrency_hint: int | None = Field(default=None, ge=1)
    target_rate: float | None = Field(default=None, gt=0.0)
    duration_sec: float = Field(default=600.0, gt=0.0)
    rationale: str = ""


class Quality(BaseModel):
    """spec 자체의 신뢰도 메타 (P0).

    소비자가 spec을 어디까지 신뢰할지 판단할 수 있게 정량 정보 제공.
    - sample_size: 분석에 쓰인 요청 수
    - time_coverage_sec: 분석 윈도우 총 길이
    - missing_fields: 운영 데이터에서 누락된 필드 (예: ttft_ms 없음)
    - fidelity_grade:
        A = 모든 핵심 분포 fit + SLO 채워짐 + 충분한 샘플
        B = 일부 누락이지만 사용 가능
        C = 단일 분포 가정 + 작은 샘플, 실험적
    """

    model_config = ConfigDict(extra="forbid")

    sample_size: int = Field(ge=0)
    time_coverage_sec: float = Field(ge=0.0)
    missing_fields: list[str] = Field(default_factory=list)
    fidelity_grade: Literal["A", "B", "C"] = "B"
    notes: list[str] = Field(default_factory=list)


class ReproductionMode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    synthesis_supported: bool = True
    replay_supported: bool = False
    replay_artifact: TraceArtifact | None = None
    preferred: Literal["synthesis", "replay"] = "synthesis"

    @model_validator(mode="after")
    def _replay_consistency(self) -> ReproductionMode:
        if self.preferred == "replay" and self.replay_artifact is None:
            raise ValueError("preferred=replay requires replay_artifact")
        if self.replay_supported and self.replay_artifact is None:
            raise ValueError("replay_supported=True requires replay_artifact")
        return self


class SourceWindow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    captured_from: datetime
    captured_to: datetime
    duration_sec: float = Field(ge=0.0)


class SourceEndpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    route: str | None = None
    tenant: str | None = None
    cluster: str | None = None
    api_type: Literal["openai", "completions", "anthropic"] = "openai"


class WorkloadMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9\-_:]*$")
    name: str
    description: str = ""
    source_window: SourceWindow
    source_endpoint: SourceEndpoint
    tags: list[str] = Field(default_factory=list)
    generated_at: datetime
    generator_version: str


class Classification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Category
    stage: Stage
    confidence: float = Field(ge=0.0, le=1.0)
    sub_category: str | None = None
    role: Role = "unknown"
    rationale: list[str] = Field(default_factory=list)


class WorkloadSpec(BaseModel):
    """workloads/v1alpha1 최상위 정의."""

    model_config = ConfigDict(extra="forbid")

    apiVersion: Literal["workloads/v1alpha1"] = "workloads/v1alpha1"
    kind: Literal["WorkloadSpec"] = "WorkloadSpec"

    meta: WorkloadMeta
    classification: Classification
    traffic: TrafficPattern
    payload: PayloadDistributions
    turns: TurnDistribution | None = None
    snowball: TokenSnowballSpec | None = None
    slo: SLOObservation = Field(default_factory=SLOObservation)
    anomalies: AnomalyFlags = Field(default_factory=AnomalyFlags)
    reproduction: ReproductionMode = Field(default_factory=ReproductionMode)
    # P0: 소비자가 즉시 실행할 수 있게 하는 보조 필드
    execution_hint: ExecutionHint | None = None
    quality: Quality | None = None
    extensions: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _cross_field(self) -> WorkloadSpec:
        if self.snowball is not None:
            if self.turns is None or self.turns.turn_count.mean < 2:
                raise ValueError("snowball requires turns.turn_count.mean ≥ 2")
        if self.reproduction.preferred == "replay" and not self.reproduction.replay_supported:
            raise ValueError("preferred=replay requires replay_supported=True")
        return self
