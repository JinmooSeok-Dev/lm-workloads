"""작은 트래픽 발생기 — vLLM endpoint에 N개 요청 → NDJSON request log 생성.

run-cycle의 입력 픽스처(`vllm-log` 어댑터)와 동일 포맷이므로, 본 스크립트가 만든
NDJSON을 바로 `workloads run-cycle --source vllm-log`로 흘려넣을 수 있다.

세 가지 패턴을 섞어 발생시킨다 — 분류기/discoverer가 멀티 클러스터를 발견하는지
확인하기 위함:
  1) tab-complete 류 (짧은 input/output, 고QPS, single-turn)
  2) chat 류 (중간 input/output, single-turn)
  3) agent-loop 류 (긴 input, multi-turn 시뮬레이션)

사용법:
  pip install httpx
  python examples/demo/send_traffic.py \
      --base-url http://localhost:8000 \
      --model Qwen/Qwen2.5-0.5B-Instruct \
      --requests 60 \
      --out examples/demo/traffic.ndjson
"""

from __future__ import annotations

import argparse
import json
import random
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx


PATTERNS = [
    {
        "name": "tab-complete",
        "weight": 0.5,
        "input_words": (200, 400),
        "max_tokens": 32,
        "conv_share": 0.0,
    },
    {
        "name": "chat",
        "weight": 0.35,
        "input_words": (40, 120),
        "max_tokens": 200,
        "conv_share": 0.0,
    },
    {
        "name": "agent-loop",
        "weight": 0.15,
        "input_words": (300, 800),
        "max_tokens": 300,
        "conv_share": 1.0,        # 한 conversation에 여러 turn
    },
]


def pick_pattern() -> dict:
    r = random.random()
    cumul = 0.0
    for p in PATTERNS:
        cumul += p["weight"]
        if r <= cumul:
            return p
    return PATTERNS[-1]


def make_prompt(words_min: int, words_max: int) -> str:
    n = random.randint(words_min, words_max)
    return " ".join(["lorem"] * n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--requests", type=int, default=60)
    ap.add_argument("--out", default="examples/demo/traffic.ndjson")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    client = httpx.Client(timeout=120)
    url = f"{args.base_url.rstrip('/')}/v1/chat/completions"

    with out_path.open("w", encoding="utf-8") as fh:
        for i in range(args.requests):
            pat = pick_pattern()
            prompt = make_prompt(*pat["input_words"])
            req_id = f"req-{i:04d}"
            conv_id = (
                f"conv-{i // 4:04d}" if pat["conv_share"] > 0 else None
            )

            t0 = time.perf_counter()
            try:
                resp = client.post(
                    url,
                    json={
                        "model": args.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": pat["max_tokens"],
                        "temperature": 0.0,
                        "stream": False,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                e2e_ms = (time.perf_counter() - t0) * 1000.0

                usage = data.get("usage", {})
                row = {
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "request_id": req_id,
                    "conversation_id": conv_id,
                    "model": data.get("model", args.model),
                    "route": "/v1/chat/completions",
                    "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                    "completion_tokens": int(usage.get("completion_tokens", 0)),
                    "e2e_ms": e2e_ms,
                    "status": "success",
                    "_pattern": pat["name"],
                }
            except Exception as e:
                row = {
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "request_id": req_id,
                    "model": args.model,
                    "status": "error",
                    "error": str(e),
                }

            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[{i+1}/{args.requests}] {row.get('_pattern', 'err')}  "
                  f"e2e={row.get('e2e_ms', 0):.0f}ms  "
                  f"out={row.get('completion_tokens', 0)}tok",
                  flush=True)

            # 단순 trickle — burst가 아니라면 좀 띄워서
            time.sleep(random.uniform(0.05, 0.3))

    print(f"\nNDJSON saved → {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
