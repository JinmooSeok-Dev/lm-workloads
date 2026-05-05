# lm-workloads

운영 LLM 서빙(vLLM, llm-d, vLLM production-stack 등)의 트래픽을 수집해 재현 가능한 워크로드 정의 `WorkloadSpec`(`apiVersion: workloads/v1alpha1`)으로 변환하는 도구입니다. 본 프로젝트의 책임은 **운영 트래픽 → WorkloadSpec(YAML)** 까지이며, 이 spec을 외부 도구가 어떻게 소비하든 그것은 소비 측 책임입니다.

## 빠른 시작

```bash
# 설치 (editable)
pip install -e ".[prom,trace,stl,dev]"

# 합성 NDJSON 픽스처로 e2e — out/native/<id>.yaml 생성
workloads run-cycle \
    --source vllm-log \
    --input examples/vllm_request_log/sample.ndjson \
    --out out

# Prometheus / 게이트웨이 로그를 store에만 적재
workloads ingest --source vllm-prom      --input http://localhost:8000/metrics
workloads ingest --source llm-d-gateway  --input examples/llmd_gateway/sample.ndjson
workloads ingest --source llm-d-epp      --input http://epp:9090/metrics
```

## 출력 포맷

- `apiVersion: workloads/v1alpha1`, kind `WorkloadSpec`
- 분류(category/stage/role), 트래픽(arrival kind/rate/burst), 페이로드 분포(input/output tokens, dist family + quantiles), 턴 분포, SLO 관측, anomaly flag, replay artifact reference 등을 손실 없이 표현
- 스키마 정의: `src/lm_workloads/spec/workload_spec.py`

## CLI

```
workloads ingest    --source <adapter> --input <path|url> [--store path]
workloads run-cycle --source <adapter> --input <path>     [--out dir]
workloads catalog list [--group ... | --source curated|discovered | --multi-turn]
workloads catalog promote <case_id>...
workloads info
```

등록된 adapter는 `workloads info`로 확인합니다.

## 라이선스

Apache-2.0
