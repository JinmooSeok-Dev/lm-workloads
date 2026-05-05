# lm-workloads — 프로젝트 개요

> **상태**: W2 완료, e2e 검증 통과
> **최종 검토일**: 2026-05-06
> **소유자**: jinmoo

---

## 1. 최종 목표

운영 LLM 서빙 시스템에서 발생하는 **사용자 요청(워크로드) 패턴**을 수집·분석해, 재현 가능한 워크로드 정의 `WorkloadSpec`(`apiVersion: workloads/v1alpha1`)을 자동 생성한다.

본 프로젝트의 책임 경계:

```
운영 LLM 서빙 (vLLM / llm-d / production-stack / TRT-LLM)
    ↓ 요청 메타데이터 수집 (token count, timestamp, conversation, status)
[lm-workloads]   분류 → WorkloadSpec (native YAML)
    ↓
(소비 측이 자기 포맷으로 변환해 사용; 본 repo의 책임 아님)
```

본 프로젝트는 **수집·분류·spec 생성**까지가 끝이다. 출력 spec을 어떤 도구가 어떻게 소비하든 그것은 소비 측 책임이다 — 본 repo에는 소비자별 변환 코드/매핑/문서를 두지 않는다.

---

## 2. 다루는 범위

### 2.1 Goals (해당 함)

- 사용자 요청의 정량적 분포 추출 (input/output token 분포, arrival 패턴, multi-turn 구조)
- 워크로드 카탈로그 매칭(supervised) + 새 패턴 발견(unsupervised)
- 4개 백엔드(vLLM / llm-d / production-stack / TRT-LLM)에 대한 어댑터 추상
- `WorkloadSpec` 정본 정의 + native YAML 직렬화
- endpoint 단위 분석 (MVP)

### 2.2 Non-Goals (해당 안 함)

- **서버 측 동작 결과 분석** — prefix cache hit ratio, KV utilization, batch state 등은 본 프로젝트 범위 밖. 워크로드 정의 ≠ 서버 최적화 결과.
- **요청 본문 처리** — token count + 메타데이터만 사용. PII / 보안 통과를 단순화.
- **소비 도구별 포맷 변환** — 특정 autotuning/benchmark 도구의 입력 포맷으로 변환하는 일은 소비 측이 한다.
- **자동 튜닝 / 운영 반영 / 벤치마크 결과 분석** — 본 repo의 영역이 아님.
- **Multi-tenant segmentation** — MVP 단계는 endpoint 글로벌. tenant/session 분리는 W4+.

---

## 3. 아키텍처

### 3.1 5개 블록 + 단일 ABC 정책

데이터는 항상 다음 5개 레이어를 단방향으로 통과한다. 각 레이어는 ABC 1개를 정의하고 swap 가능한 구현체를 갖는다.

```
ingestion → normalize(DuckDB) → analysis → synth → export
   ABC          ABC               ABC×2     ABC      ABC
```

| 레이어 | ABC | 핵심 메서드 | 1차 구현 | 입력 | 출력 |
|---|---|---|---|---|---|
| `ingestion/` | `IngestionAdapter` | `stream_events`, `stream_metrics` | `VllmRequestLogAdapter`, `VllmPrometheusAdapter`, `LlmdGatewayLogAdapter`, `LlmdEppPrometheusAdapter` | NDJSON / Prom URL / 라우터 dump | `RawEvent` / `MetricSample` |
| `normalize/` | `WorkloadStore` | `upsert_requests` / `insert_metrics` / `query_*` | `DuckDBStore` | `RequestRow` / `MetricRow` | DuckDB `requests` / `metrics_ts` |
| `analysis/` | `Categorizer` + `CaseDiscoverer` | `categorize` / `discover` | `HybridCategorizer` + `KMeansDiscoverer` | DuckDB query | `WorkloadCluster` |
| `synth/` | `WorkloadGenerator` | `generate(cluster, *, source_endpoint)` | `SyntheticGenerator` | `WorkloadCluster` | `WorkloadSpec` |
| `export/` | `SpecExporter` | `export(spec) -> ExportResult` | `NativeYamlExporter` | `WorkloadSpec` | YAML |

새 백엔드/포맷 추가는 해당 ABC 1개 구현 → `pyproject.toml` entry_points 등록.

### 3.2 데이터 흐름

```
NDJSON / /metrics / router log
        │
        ▼
   IngestionAdapter
        │ RawEvent / MetricSample
        ▼
   normalize.derive  →  DuckDB (requests, metrics_ts)
                              │
                              ▼
        ┌───────── HybridCategorizer ─────────┐
        │  ① SupervisedClassifier (카탈로그)   │
        │     match_score >= 0.7 → matched    │
        │  ② residual → KMeansDiscoverer       │
        │     silhouette 자동 K → discovered   │
        └─────────────────────────────────────┘
                              │
                       WorkloadCluster × N
                              │
                       SyntheticGenerator
                              │
                       WorkloadSpec (workloads/v1alpha1)
                              │
                              ▼
                       native YAML 출력
                              │
                              ▼
              (소비 측이 자기 포맷으로 변환)
```

---

## 4. 워크로드 카탈로그 정책

### 4.1 두 트랙 (curated + discovered)

| 트랙 | 위치 | 갱신 주체 |
|---|---|---|
| **curated** | `configs/catalog/cases.yaml` | 사람이 직접 편집 (코드 빌드 불필요) |
| **discovered** | `data/discovered/cases.jsonl` | 비지도 클러스터링이 append |

`workloads catalog promote <case_id>`로 discovered → curated 승격.

### 4.2 카탈로그 구조 (3계층)

```
WorkloadGroup (10개 도메인) → WorkloadCase (34개 구체) → Stage (1/2/3)
```

상세는 `docs/catalog.md` 참조. 멀티턴 케이스 12개, 싱글턴 22개.

### 4.3 진화 정책

1. MVP: curated 카탈로그 + 룰 기반 매칭(supervised)
2. 운영 데이터 1~2주: discovered 자동 발견 활성화
3. 사람 검토 → promote → curated 갱신 → 분류 정확도 점진 향상

---

## 5. 분류 메커니즘

### 5.1 Supervised (카탈로그 매칭)

```
score = 0.35 · (input_p90 ∈ case.input_range)
      + 0.35 · (output_p90 ∈ case.output_range)
      + 0.20 · (multi_turn match)
      + 0.10 · (arrival_hint match)
임계: score ≥ 0.7 → matched
```

룰은 `configs/thresholds/stage_rules.yaml`에 임계값 외부화 (BurstDetector 등 파라미터).

### 5.2 Unsupervised (잔여 데이터 클러스터링)

- 매칭 실패한 윈도우만 잔여로 누적 → KMeans + silhouette 자동 K 선택 (k_range=2~8)
- 클러스터 → `DiscoveredCase` 생성 (token range, multi_turn 자동 추론)
- discovered store에 append-only 적재
- 사람이 검토 후 `workloads catalog promote`

### 5.3 Hybrid 결합

`HybridCategorizer.run()`이 supervised → unsupervised 순으로 호출하고 결합된 `WorkloadCluster` 리스트를 산출.

---

## 6. 출력 포맷

### 6.1 native YAML (workloads/v1alpha1)

본 프로젝트의 정본 출력. 풍부한 표현력을 손실 없이 보존:

- 분류: category, stage, role, sub_category, confidence, rationale
- 트래픽: arrival kind/rate/burst window, qps/concurrency 통계
- 페이로드: input/output token 분포(family + 다중 quantile), 공유 prefix, system prompt 길이
- 턴: turn_count, inter_turn_delay, multi_turn_share
- snowball: turn 기반 input token 회귀 (slope/intercept/r²)
- SLO 관측치: TTFT/E2E/ITL/TPOT (mean + quantiles)
- anomaly flag, reproduction mode (synthesis vs replay artifact)
- `extensions` escape hatch — 무손실 보존용

스키마 정의: `src/lm_workloads/spec/workload_spec.py`. 본 프로젝트는 이 spec까지만 산출하고, 외부 도구가 자기 포맷으로 변환하는 일은 소비 측 책임이다.

---

## 7. 운영 데이터 수집 요구사항

### 7.1 필수 필드 (사용자 요청 metadata만)

```
request_id           : 식별자
timestamp            : arrival 패턴
model, route         : endpoint 식별
prompt_tokens        : 사용자가 보낸 양
completion_tokens    : 응답 양
status               : 성공/실패
ttft_ms, e2e_ms      : SLO observation (분류 feature 아님, spec에 보존)
conversation_id      : multi-turn 추적 (있으면)
tenant_id            : (W2~) multi-tenancy 분리
```

### 7.2 수집 안 함

- 요청/응답 본문 (PII)
- prefix cache hit / KV utilization (서버 동작 결과, 워크로드 아님)
- batching/scheduling 상태

### 7.3 백엔드별 수집 현황

| 백엔드 | 1차 신호 (즉시) | 2차 신호 (운영팀 협조) |
|---|---|---|
| vLLM | `/metrics`, stdout log | NDJSON request log (`--enable-request-id-headers` + JSON formatter) |
| vLLM production-stack | router `/metrics`, vLLM 백엔드 `/metrics` | router 통합 access log |
| llm-d | gateway envoy access log, vLLM PodMonitor | gateway에서 token count 노출 (custom envoy filter) |
| TensorRT-LLM (Triton) | `/v2/models/.../stats`, Triton `/metrics` | inflight tracking JSONL export |

### 7.4 권장 운영 표준

1. NDJSON 형식 + 위 필드 표준화
2. 하루 단위 partition (S3/Loki 등)
3. 1~3일 retention
4. (선택) OTel context propagation으로 tenant/session 표준화 — 4개 백엔드 통합 가장 깨끗

---

## 8. 현재 구현 상태 (W2 완료)

### 8.1 구현 완료

- ✓ 프로젝트 스켈레톤 (`pyproject.toml`, src layout, entry_points)
- ✓ WorkloadSpec 스키마 (Pydantic v2, validator 포함)
- ✓ 카탈로그 외부화 (YAML 34 case + 동적 register/promote API)
- ✓ Ingestion: `VllmRequestLogAdapter`, `VllmPrometheusAdapter`, `LlmdGatewayLogAdapter`, `LlmdEppPrometheusAdapter` (W2)
- ✓ Normalize: `DuckDBStore` (`requests` + `metrics_ts` 두 트랙)
- ✓ Analysis: `HybridCategorizer` + `KMeansDiscoverer` + `BurstDetector` placeholder
- ✓ Synth: `SyntheticGenerator` + `select_arrival` (constant/poisson/burst 자동)
- ✓ Export: `NativeYamlExporter` (정본 YAML)
- ✓ CLI: `workloads run-cycle / ingest / catalog list / catalog promote / info`

### 8.2 보류 (의도적, W3~)

- production-stack / TensorRT-LLM 어댑터
- BurstDetector / token-snowball detector 본 구현
- TraceReplayGenerator (Parquet trace replay)
- tenant/session segmentation
- 카탈로그 도메인 보정 (운영 데이터 1~2주 이후)

---

## 9. 검증 결과 (e2e)

### 9.1 단위/통합 테스트

```
$ pytest tests/
tests/unit/test_adapters_w2.py    ..............  (14 tests)
tests/unit/test_catalog.py        ..              (2 tests)
tests/unit/test_exporters.py      ..              (2 tests)
tests/integration/test_run_cycle.py ..            (2 tests)
================ 20 passed ================
```

### 9.2 실 vLLM e2e (2026-05-05)

| 항목 | 결과 |
|---|---|
| vLLM serving | Qwen2.5-0.5B-Instruct on RTX 3060, port 8000 |
| 트래픽 | 60 requests (tab-complete 50% / chat 35% / agent-loop 15%) |
| ingestion | 60 rows → DuckDB |
| 분류 결과 | `code.quick-chat` (confidence 1.0) |
| Prometheus 수집 | 92 samples from `/metrics` (W2) |
| 출력 | `out/native/<id>.yaml` (workloads/v1alpha1) |

### 9.3 관찰된 한계

1. **윈도우 평균화**: 10min 윈도우 1개에 3 패턴이 섞여 평균에 매칭. window 1min로 줄이거나 group_by 추가 필요. (W2)
2. **stddev > mean**: long-tail 트래픽의 normal 분포 가정 한계. lognormal fitting (W2).

---

## 10. 마일스톤

운영 타겟 우선순위: **vLLM (단독) → llm-d → vLLM production-stack → TensorRT-LLM**.

| 주 | 범위 | 상태 |
|---|---|---|
| W1 | vLLM request log 어댑터 + 룰 기반 분류 + synthetic + native YAML exporter | ✓ 완료 |
| W2 | vLLM Prometheus + llm-d gateway envoy access log + llm-d EPP `/metrics` 어댑터 | ✓ 완료 |
| **W3** | production-stack router 어댑터 + BurstDetector 본구현 + lognormal fitting + window 튜닝 | 다음 |
| W4 | TensorRT-LLM (Triton) 어댑터 + TraceReplayGenerator + golden round-trip | |
| W4+ | tenant/session segmentation + OTel context propagation + 비지도 자동 promote + 스케줄 자동화 | |

llm-d는 운영 타겟에 명시되어 있고 EPP가 모든 요청이 통과하는 자연스러운 수집 지점이라 vLLM 다음 우선순위로 배치. production-stack/llm-d 둘 다 router 단 패턴이라 W2~W3에서 공통 베이스 클래스로 코드 재사용.

---

## 11. 핵심 의사결정 (ADR-style)

| ID | 결정 | 근거 |
|---|---|---|
| 1 | WorkloadSpec(workloads/v1alpha1)이 정본, 본 프로젝트가 schema 주도권 보유 | 풍부한 표현력(분포 family, 다중 quantile, anomaly notes 등)을 손실 없이 보존하기 위함 |
| 2 | 본 프로젝트는 출력 포맷 정의까지만 책임. 소비 도구별 변환 코드/매핑은 두지 않음 | 소비자별 결합으로 표면이 폭발하는 것 방지. 우리 schema 변경 자유도 확보 |
| 3 | 카탈로그 외부화 (YAML) + curated/discovered 두 트랙 | 운영 중 코드 빌드 없이 갱신 가능, 자동 발견 + 사람 검토 closed loop |
| 4 | endpoint 글로벌 분석 (MVP) | tenant/session segmentation은 진입 복잡도 증가, W4+로 미룸 |
| 5 | prefix cache 등 서버 동작 결과는 수집 범위 밖 | 워크로드 정의 ≠ 서버 최적화 결과, PII/보안 통과 단순화 |
| 6 | Plugin entry_points로 어댑터 등록 | 외부 패키지로 어댑터 추가 가능, 코어 수정 없이 백엔드 확장 |

---

## 12. 참고 문서

- 카탈로그: `docs/catalog.md`
- Claude 협업 가이드: `CLAUDE.md`
- README: `README.md`
