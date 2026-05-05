# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 프로젝트 개요

`lm-workloads`는 운영 LLM 서빙(vLLM, vLLM production-stack, KServe/llm-d, Dynamo, Triton, TRT-LLM)의 트래픽을 수집해 재현 가능한 워크로드 정의(`WorkloadSpec`, `apiVersion: workloads/v1alpha1`)를 자동 생성하는 솔루션이다. 출력은 인접 프로젝트 `lmtune`(autotuning 도구, `/home/jinmoo/ml_ai/benchmark`)의 `ProfileSpec`으로 변환되어 자동 튜닝 입력으로 쓰인다.

전체 설계 문서: `/home/jinmoo/.claude/plans/ml-ai-benchmark-linear-hamming.md`

## 빌드 / 실행 / 테스트

```bash
# editable install (dev extras 포함)
pip install -e ".[prom,trace,stl,dev]"

# entrypoint (pyproject.toml의 [project.scripts])
workloads run-cycle --source vllm-log --input examples/vllm_request_log/sample.ndjson --emit-lmtune /tmp/profiles

# 단위/통합 테스트
pytest tests/unit
pytest tests/integration/test_run_cycle.py -v

# lint / type
ruff check src tests
mypy src
```

생성된 lmtune ProfileSpec YAML은 인접 프로젝트로 검증한다:

```bash
cd /home/jinmoo/ml_ai/benchmark
lmtune run -p /tmp/profiles/<slug>.yaml -e configs/endpoints/local_vllm_autotune.yaml
```

## 아키텍처 (큰 그림)

데이터는 항상 다음 5개 레이어를 단방향으로 통과한다:

```
ingestion → normalize(DuckDB) → analysis(supervised+unsupervised) → synth → export
```

각 레이어는 ABC 1개를 정의하고 swap 가능한 1+ 구현체를 갖는다. 새 서빙 시스템/포맷을 추가할 때는 해당 레이어의 ABC만 구현한다:

| 레이어 | ABC | 1차 구현 | 입력 | 출력 |
|---|---|---|---|---|
| `ingestion/` | `IngestionAdapter` | `VllmRequestLogAdapter` | 로그 파일 / Prom URL / 라우터 dump | `RawEvent` / `MetricSample` |
| `normalize/` | `WorkloadStore` | `DuckDBStore` | RawEvent stream | DuckDB `requests` / `metrics_ts` |
| `analysis/` | `Categorizer` + `CaseDiscoverer` | `HybridCategorizer` + `KMeansDiscoverer` | DuckDB query | `WorkloadCluster` |
| `synth/` | `WorkloadGenerator` | `SyntheticGenerator` | `WorkloadCluster` | `WorkloadSpec` |
| `export/` | `SpecExporter` | `LmtuneProfileExporter` / `AiperfArgsExporter` / `NativeYamlExporter` | `WorkloadSpec` | YAML / CLI args |

분류는 두 트랙이 결합된다 — supervised(카탈로그 매칭) + unsupervised(잔여 데이터 클러스터링). 사용자 검토를 거쳐 discovered → curated로 promote한다.

핵심 결정:

- **aiperf가 1차 검증 경로**: lmtune 내부 runner 중 guidellm은 운영 환경에서 동작이 불안정하므로 aiperf를 우선시한다. WorkloadSpec → lmtune Profile은 가능하면 `runner=aiperf, mode=concurrency|user_centric`로 떨어뜨리고, aiperf 표현 불가(diurnal/burst/replay)일 때만 `raw_openai`로 폴백한다. `WorkloadSpec → AiperfArgsExporter` 직접 경로도 함께 노출한다 (lmtune 우회용). `GuidellmArgsExporter`는 placeholder만(W4+).
- **`WorkloadSpec` master, lmtune은 변환 대상**: lmtune의 `ProfileSpec`(`apiVersion: lmtune/v1alpha1`)은 표현력이 제한적이라 본 프로젝트가 schema 주도권을 가진다. 손실되는 정보(다중 quantile, anomaly notes, 분포 family 등)는 `runner_overrides.lmtune_extensions` escape hatch로 보존한다 (`ConversionWarning`로 stderr emit + `*.warnings.json` sidecar).
- **카탈로그는 데이터, 코드 아님**: `configs/catalog/cases.yaml`이 단일 진실 소스. 코드 빌드 없이 운영 중 추가/수정한다. 비지도 클러스터링이 발견한 케이스는 `data/discovered/cases.jsonl`에 append-only 적재되며, 사람이 검토 후 `workloads catalog promote <case_id>`로 curated로 승격한다.
- **lmtune `requests` 테이블 컬럼명 일치**: `normalize/ddl.sql`은 `/home/jinmoo/ml_ai/benchmark/src/lmtune/storage/schema.sql`의 `requests` 테이블과 컬럼명이 동일하다. 두 DB의 cross-query/통합 비용이 0이도록 설계됐다 — DDL 수정 시 lmtune 쪽 스키마와 의도적으로 정렬된 컬럼은 함부로 바꾸지 않는다.
- **Plugin entry_points**: 새 ingestion adapter / exporter는 `pyproject.toml`의 `lm_workloads.adapters` / `lm_workloads.exporters` group에 등록한다. 외부 패키지로도 추가 가능하므로 코어 모듈 import는 plugin 코드를 경유하지 않는다.
- **룰 기반 분류 우선**: `configs/thresholds/stage_rules.yaml`에 외부화된 룰이 분류기의 단일 진실. 새 카테고리 추가 시 코드보다 YAML을 먼저 본다. 비지도 클러스터링은 후속(W4+).
- **CLI는 idempotent**: cron/스케줄 책임은 호출자(시스템 cron, lmtune orchestrate)에게 미룬다. `run-cycle`을 두 번 호출해도 같은 결과여야 한다.

## 변환 매핑 (WorkloadSpec → lmtune ProfileSpec)

`export/lmtune_profile.py`가 mode/runner/SLO를 자동 결정한다:

- `turns.turn_count.mean ≥ 2` → `mode=user_centric`, runner=aiperf (또는 raw_openai for replay/diurnal/burst)
- `arrival.kind ∈ {diurnal, burst, replay}` → runner=raw_openai 강제 (aiperf 미지원)
- `slo.ttft_ms.p99` × 1.2 (safety margin) → `slo.ttft_p99_ms`
- `snowball.slope·turn.p99 + intercept` → `expected_kv_usage_tok`
- 표현 불가 필드 전부 → `runner_overrides.lmtune_extensions` (escape hatch)

골든 변환 reference: `/home/jinmoo/ml_ai/benchmark/configs/profiles/stage3_agent/profile_c_agent.yaml` (snowball 패턴).

## 마일스톤

운영 타겟 우선순위: **vLLM (단독) → llm-d → production-stack → TensorRT-LLM**.

| 주 | 범위 |
|---|---|
| W1 | vLLM request log adapter + 룰 기반 분류 + synthetic + lmtune/aiperf exporter (✓ 완료) |
| **W2** | **llm-d gateway access log + EPP `/metrics` 어댑터** + vLLM Prometheus 어댑터 |
| W3 | production-stack router adapter + BurstDetector 본구현 + lognormal fitting + window 튜닝 |
| W4 | TensorRT-LLM (Triton) adapter + TraceReplayGenerator + golden round-trip |
| W4+ | tenant/session segmentation + OTel context + 비지도 자동 promote + 스케줄 자동화 |

llm-d는 EPP가 모든 요청이 통과하는 자연스러운 수집 지점이라 vLLM 다음 우선순위. llm-d/production-stack 둘 다 router 단 패턴이라 W2~W3에서 공통 베이스 클래스로 재사용.

## 작성 가이드 (이 저장소 한정)

- `WorkloadSpec` 스키마 변경은 깨지는 변경 → `apiVersion: workloads/v1alpha2`로 bump하고 `migrations.py`에 자동 마이그레이션 함수 추가.
- 새 분포 family 추가 시 `analysis/stats.py`의 KS-test fitting + `spec/workload_spec.py`의 `DistFamily` Literal + `export/lmtune_profile.py`의 매핑 표를 함께 갱신한다.
- 손실 정보가 발생하는 export는 반드시 `ConversionWarning`으로 emit한다 — 침묵 손실 금지.
