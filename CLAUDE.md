# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 프로젝트 개요

`lm-workloads`는 운영 LLM 서빙(vLLM, llm-d, vLLM production-stack, TensorRT-LLM 등)의 트래픽을 수집해 재현 가능한 워크로드 정의 `WorkloadSpec`(`apiVersion: workloads/v1alpha1`)을 자동 생성한다.

본 프로젝트의 책임은 **운영 트래픽 → WorkloadSpec(YAML) 까지**이다. 외부 도구(벤치마크 CLI, autotuning 도구 등)가 이 spec을 자기 포맷으로 변환해 사용하는 것은 **소비 측의 책임**이며, 우리 repo에는 소비자별 변환 코드/매핑/문서를 두지 않는다. 우리는 출력 포맷을 잘 정의하는 데 집중한다.

## 빌드 / 실행 / 테스트

```bash
# editable install (dev extras 포함; bench는 HF datasets 등 포함)
pip install -e ".[prom,trace,stl,bench,dev]"

# entrypoint (pyproject.toml의 [project.scripts])
workloads run-cycle --source vllm-log --input examples/vllm_request_log/sample.ndjson --out out
workloads ingest    --source vllm-prom --input http://localhost:8000/metrics

# 외부 trace dataset (Azure / Mooncake / HF) 조회 + lazy fetch
workloads datasets list
workloads datasets fetch azure-llm-trace-2023-conv
workloads run-cycle --source mooncake-trace --input mooncake-fast25-conv --out out

# 단위/통합 테스트
pytest tests/unit
pytest tests/integration/test_run_cycle.py -v

# lint / type
ruff check src tests
mypy src
```

## 아키텍처 (큰 그림)

데이터는 항상 다음 5개 레이어를 단방향으로 통과한다:

```
ingestion → normalize(DuckDB) → analysis(supervised+unsupervised) → synth → export
```

각 레이어는 ABC 1개를 정의하고 swap 가능한 1+ 구현체를 갖는다. 새 서빙 시스템/포맷을 추가할 때는 해당 레이어의 ABC만 구현한다:

| 레이어 | ABC | 1차 구현 | 입력 | 출력 |
|---|---|---|---|---|
| `ingestion/` | `IngestionAdapter` | `VllmRequestLogAdapter`, `VllmPrometheusAdapter`, `LlmdGatewayLogAdapter`, `LlmdEppPrometheusAdapter`, `ProdStackRouter*Adapter`, `HuggingFaceDatasetAdapter`, `AzureLlmTraceAdapter`, `MooncakeTraceAdapter` | 로그 / Prom / 라우터 / dataset id | `RawEvent` / `MetricSample` |
| `normalize/` | `WorkloadStore` | `DuckDBStore` | RawEvent / MetricSample stream | DuckDB `requests` / `metrics_ts` |
| `analysis/` | `Categorizer` + `CaseDiscoverer` | `HybridCategorizer` + `KMeansDiscoverer`, `LabeledCategorizer` (dataset 라벨 우회) | DuckDB query | `WorkloadCluster` |
| `synth/` | `WorkloadGenerator` | `SyntheticGenerator`, `TraceReplayGenerator` | `WorkloadCluster` | `WorkloadSpec` |
| `export/` | `SpecExporter` | `NativeYamlExporter` | `WorkloadSpec` | YAML |
| `datasets/` | — (manifest) | `configs/datasets/manifest.yaml` + `~/.cache/lm-workloads/` lazy fetch | dataset id | local cache path |

분류는 두 트랙이 결합된다 — supervised(카탈로그 매칭) + unsupervised(잔여 데이터 클러스터링). 사용자 검토를 거쳐 discovered → curated로 promote한다.

핵심 결정:

- **출력 포맷만 책임진다**: 본 프로젝트는 `WorkloadSpec`을 잘 정의하고 native YAML로 직렬화하는 것까지가 끝이다. 특정 소비 도구(autotuning 프로젝트, 벤치마크 CLI)별 변환 exporter/매핑/config는 우리 repo에 두지 않는다 — 소비 측이 자기 포맷으로 변환한다.
- **`WorkloadSpec`이 정본**: schema 주도권은 우리가 가진다. 풍부한 표현(분포 family, 다중 quantile, anomaly notes, role 등)을 손실 없이 보존한다.
- **카탈로그는 데이터, 코드 아님**: `configs/catalog/cases.yaml`이 단일 진실 소스. 코드 빌드 없이 운영 중 추가/수정한다. 비지도 클러스터링이 발견한 케이스는 `data/discovered/cases.jsonl`에 append-only 적재되며, 사람이 검토 후 `workloads catalog promote <case_id>`로 curated로 승격한다.
- **Plugin entry_points**: 새 ingestion adapter는 `pyproject.toml`의 `lm_workloads.adapters` group에 등록한다. 외부 패키지로도 추가 가능하므로 코어 모듈 import는 plugin 코드를 경유하지 않는다.
- **룰 기반 분류 우선**: `configs/thresholds/stage_rules.yaml`에 외부화된 룰이 분류기의 단일 진실. 새 카테고리 추가 시 코드보다 YAML을 먼저 본다. 비지도 클러스터링은 후속(W4+).
- **CLI는 idempotent**: cron/스케줄 책임은 호출자에게 미룬다. `run-cycle`을 두 번 호출해도 같은 결과여야 한다.

## 마일스톤

운영 타겟 우선순위: **vLLM (단독) → llm-d → production-stack → TensorRT-LLM**.

| 주 | 범위 |
|---|---|
| W1 | vLLM request log adapter + 룰 기반 분류 + synthetic + native YAML exporter (✓ 완료) |
| W2 | vLLM Prometheus + llm-d gateway access log + llm-d EPP `/metrics` 어댑터 (✓ 완료) |
| W3 | production-stack router adapter + BurstDetector 본구현 + lognormal fitting + window 튜닝 (✓ 완료) |
| W4 | HuggingFace + Azure LLM Trace + Mooncake adapter (lazy fetch) + LabeledCategorizer + TraceReplayGenerator (✓ 완료) |
| W5 | tenant/session/OTel context segmentation + golden round-trip + prefix_cache_hit_ratio + analyze CLI (✓ 완료) |
| W6 | discovered → curated 자동 promote (signature 그룹화) (✓ 완료); TRT-LLM adapter / OTLP receiver는 후순위 |
| W7 | dogfooding 트랙: LiteLLM proxy access log adapter (✓ 완료) — 본문 stripping + tenant/session 흡수 |
| W7+ | 의미기반 클러스터링 — HashEmbedder + prompt_embeddings 테이블 + SemanticClusterDiscoverer (KMeans on embeddings) (✓ MVP 완료); 옵션 sentence-transformers / HDBSCAN + 스케줄 자동화 |

W6-1 자동 promote는 (stage, multi_turn, log10-bucketed input/output p90) signature로 같은 워크로드를 인식. occurrences ≥ N · mean(silhouette) ≥ τ 두 임계를 모두 만족해야 승격. 기본은 dry-run, `workloads catalog auto-promote --apply` 로만 실제 변경.

W7 LiteLLM proxy adapter는 사내 dogfooding 트래픽 한정으로 prompt 본문은 어댑터 메모리 안에서만 사용 후 폐기 (raw에 텍스트 보존 X). 외부 고객 데이터 입력은 proxy 라우팅 단의 책임으로 둔다.

W7+ semantic 트랙은 동일 보안 정책 위에서 한 단계 더: `LitellmProxyAdapter(embedder=HashEmbedder())` 로 주입하면 prompt 본문을 폐기 *직전*에 한 번만 embed해 `prompt_embeddings` 테이블 (BLOB float32) 에만 영속한다. 텍스트는 어디에도 저장되지 않는다. `SemanticClusterDiscoverer`가 store에서 (req_id → vec) + token meta를 join해 KMeans + silhouette 자동 K로 클러스터링하고 discovered 케이스를 jsonl에 append. 기본 embedder는 sklearn HashingVectorizer 기반(외부 모델 의존성 0). 더 좋은 의미 분리가 필요하면 `Embedder` ABC를 구현해 swap (sentence-transformers/bge-m3 등은 옵션 extras로 추가 예정).

W5의 tenant/session/OTel 컬럼은 RawEvent → RequestRow → DuckDB까지 옵션 필드로 흐른다. DDL은 `ALTER TABLE IF NOT EXISTS`로 기존 store 자동 마이그레이션. HybridCategorizer는 default group_by에 tenant/route를 포함하지만 컬럼이 모두 NaN이면 자동 제외하므로 back-compat.

### 외부 trace dataset (W4)

Azure Public Dataset(Splitwise, CC-BY-4.0)과 Mooncake FAST'25 trace(Apache-2.0), HuggingFace dataset을 *labeled* 입력으로 흡수한다. 본문은 repo에 포함하지 않고 첫 호출 시 `~/.cache/lm-workloads/traces/` 로 fetch한다. 환경변수 `LM_WORKLOADS_CACHE` 로 cache 위치 override.

manifest entry는 `case_id`/`case_stage`를 가질 수 있다. `LabeledCategorizer`는 분류기를 우회하고 그 라벨을 그대로 cluster.case_id로 매핑하며, `TraceReplayGenerator`는 trace의 원본 URL을 spec.reproduction.replay_artifact에 첨부한다 (preferred="replay").

llm-d는 EPP가 모든 요청이 통과하는 자연스러운 수집 지점이라 vLLM 다음 우선순위. llm-d/production-stack 둘 다 router 단 패턴이라 W2~W3에서 공통 베이스 클래스로 재사용.

## 작성 가이드 (이 저장소 한정)

- `WorkloadSpec` 스키마 변경은 깨지는 변경 → `apiVersion: workloads/v1alpha2`로 bump하고 `migrations.py`에 자동 마이그레이션 함수 추가.
- 새 분포 family 추가 시 `analysis/stats.py`의 KS-test fitting + `spec/workload_spec.py`의 `DistFamily` Literal을 함께 갱신한다. 외부 도구 호환성은 변경 결정 기준이 아니다.
- 소비 도구별 변환 코드/매핑/문서/config를 본 repo에 추가하지 않는다 (NativeYamlExporter 외 새 exporter 추가 금지가 기본; 정말 필요하면 별도 논의).
