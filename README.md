# lm-workloads

운영 LLM 서빙(vLLM, vLLM production-stack 등)의 트래픽을 수집해 재현 가능한 워크로드 정의(`WorkloadSpec`)로 변환하는 도구입니다. 출력은 인접 프로젝트 [lmtune](../benchmark)의 입력으로 사용되어 `운영 → 워크로드 추출 → 자동 튜닝 → 운영 반영` 사이클을 닫습니다.

## 빠른 시작

```bash
# 설치 (editable)
pip install -e ".[prom,trace,stl,dev]"

# 합성 NDJSON 픽스처로 e2e
workloads run-cycle \
    --source vllm-log \
    --input examples/vllm_request_log/sample.ndjson \
    --emit-lmtune /tmp/profiles
```

## 설계 문서

- 전체 설계: `/home/jinmoo/.claude/plans/ml-ai-benchmark-linear-hamming.md`
- 본 저장소 안내: `CLAUDE.md`

## CLI

```
workloads ingest   --source <vllm-log|vllm-prom|prodstack> --input <path|url> [--store path]
workloads analyze  [--store path] [--out report.md]
workloads list-clusters
workloads generate --cluster <id> --format <native|lmtune|aiperf|guidellm>
workloads run-cycle --source ... --input ... --emit-lmtune <dir>
```

## 라이선스

Apache-2.0
