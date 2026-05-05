#!/usr/bin/env bash
# 가장 간단한 vLLM 서빙 — 작은 모델, default 설정.
# 사용 전제: GPU 1장 + vllm 설치 (`pip install vllm`).
#
# 사용법:
#   bash examples/demo/serve_vllm.sh
#   (포트 8000으로 OpenAI 호환 endpoint 노출)

set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
PORT="${PORT:-8000}"
MAX_LEN="${MAX_LEN:-4096}"

echo "[serve] model=${MODEL} port=${PORT} max-model-len=${MAX_LEN}"
exec vllm serve "${MODEL}" \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --max-model-len "${MAX_LEN}" \
    --enforce-eager
