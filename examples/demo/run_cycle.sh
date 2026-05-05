#!/usr/bin/env bash
# 데모: vLLM에 트래픽 발생 → 워크로드 추출 → lmtune Profile/aiperf args 출력
#
# 전제:
#   - 별도 터미널에서 `bash examples/demo/serve_vllm.sh`로 vLLM 띄움 (포트 8000)
#   - `pip install -e ".[dev]"` 완료 + httpx 설치
#
# 결과물:
#   examples/demo/traffic.ndjson    — 트래픽 로그 (NDJSON)
#   out/native/*.yaml                — workloads native YAML
#   out/lmtune/*.yaml                — lmtune ProfileSpec
#   out/aiperf/*.args                — aiperf CLI 인자

set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
BASE_URL="${BASE_URL:-http://localhost:8000}"
REQUESTS="${REQUESTS:-60}"

echo "[1/3] traffic 발생 → ${REQUESTS} requests"
python examples/demo/send_traffic.py \
    --base-url "${BASE_URL}" \
    --model "${MODEL}" \
    --requests "${REQUESTS}" \
    --out examples/demo/traffic.ndjson

echo
echo "[2/3] run-cycle: ingest → analyze → generate → export"
workloads run-cycle \
    --source vllm-log \
    --input examples/demo/traffic.ndjson \
    --store data/db/workloads.duckdb \
    --out out \
    --aiperf-url "${BASE_URL}"

echo
echo "[3/3] 생성된 lmtune ProfileSpec:"
ls -la out/lmtune/
echo
echo "검증 — 한 spec을 lmtune으로 실행 (별도 진행):"
echo "  cd /home/jinmoo/ml_ai/benchmark"
echo "  lmtune run -p $(realpath out/lmtune/$(ls out/lmtune/ | head -1)) \\"
echo "             -e configs/endpoints/local_vllm_autotune.yaml"
