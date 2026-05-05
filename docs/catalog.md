# 워크로드 카탈로그

운영 트래픽을 분류할 때 라벨로 부여하는 워크로드 케이스 카탈로그. 단일 진실 소스는
`src/lm_workloads/spec/catalog.py`의 `CATALOG` 상수다. 본 문서는 그 내용을 사람이
읽기 쉬운 형태로 정리한 것이다.

## 그룹 (도메인 대분류)

| Group | 설명 | 멀티턴 비중 |
|---|---|---|
| `coding-assistant` | IDE 통합 코드 도우미 (Tab, Chat, Agent) | 일부 멀티턴 |
| `customer-service` | 고객지원 챗봇, FAQ | 멀티턴 위주 |
| `content-creation` | 블로그/카피/번역/요약 | 싱글턴 위주 |
| `search-rag` | RAG 기반 Q&A | 양쪽 |
| `multi-agent` | planner/executor/critic loop | 전부 멀티턴 |
| `reasoning` | CoT, deep thinking, math | 싱글턴 long-output |
| `data-processing` | 분류/추출/번역 | 싱글턴 |
| `batch-offline` | 야간 배치 작업 | 싱글턴, throughput-sensitive |
| `embedding` | 임베딩 벡터 산출 | 싱글턴, high-QPS |
| `tool-use` | 단발 function call | 싱글턴 |

## 멀티턴 케이스 (사용자 강조)

`multi_turn=True`인 케이스는 lmtune `mode=user_centric`으로 변환된다. Token snowball
패턴(turn별 input 토큰 선형 증가)이 자주 동반된다.

| Case ID | Group | Turns | Input p90 | Output p90 | Role | 비고 |
|---|---|---|---|---|---|---|
| `code.ide-chat` | coding-assistant | 3-8 | 2500 | 600 | solo | IDE 채팅 |
| `code.agent-loop` | coding-assistant | 8-50 | 8000 | 400 | planner | snowball, SWE-bench |
| `code.multi-file-edit` | coding-assistant | 3-10 | 8000 | 1500 | solo | 리팩토링 |
| `code.code-review` | coding-assistant | 2-6 | 5000 | 800 | reasoner | PR 리뷰 |
| `code.test-gen` | coding-assistant | 2-8 | 4000 | 1200 | solo | 테스트 생성 |
| `cs.support-chatbot` | customer-service | 3-12 | 800 | 300 | solo | 고객지원 챗봇 |
| `cs.complaint-resolution` | customer-service | 5-25 | 2500 | 400 | solo | 불만 처리 long-context |
| `rag.conversational-qa` | search-rag | 2-7 | 6000 | 600 | solo | 대화형 RAG |
| `rag.code-search-qa` | search-rag | 2-6 | 10000 | 800 | reasoner | 코드 RAG |
| `multi-agent.planner-executor` | multi-agent | 6-30 | 6000 | 800 | planner | snowball |
| `multi-agent.critic-loop` | multi-agent | 3-10 | 5000 | 1200 | verifier | generator+critic |
| `multi-agent.tool-orchestrator` | multi-agent | 4-20 | 6000 | 400 | tool_executor | 다중 tool call |

## 싱글턴 케이스

| Case ID | Group | Stage | Input p90 | Output p90 | 비고 |
|---|---|---|---|---|---|
| `code.tab-complete` | coding-assistant | 1 | 2000 | 50 | TTFT < 200ms, 매우 high QPS |
| `code.fim-completion` | coding-assistant | 1 | 3000 | 100 | FIM 변형 |
| `code.quick-chat` | coding-assistant | 1 | 500 | 300 | 단발 코딩 질문 |
| `code.commit-msg` | coding-assistant | 2 | 2500 | 200 | 커밋 메시지 |
| `code.long-cot-thinking` | coding-assistant | 3 | 3000 | 8000 | extended thinking |
| `cs.faq-singleshot` | customer-service | 1 | 400 | 150 | FAQ 응답 |
| `content.long-form-article` | content-creation | 2 | 1200 | 3500 | 블로그 본문 |
| `content.short-copy` | content-creation | 1 | 250 | 200 | 광고 카피 |
| `content.summarization` | content-creation | 2 | 12000 | 600 | 문서 요약 |
| `content.translation` | content-creation | 2 | 2000 | 2000 | 번역 |
| `rag.single-shot-qa` | search-rag | 1 | 3500 | 300 | 단발 RAG |
| `reasoning.math-cot` | reasoning | 3 | 500 | 6000 | 수학 CoT |
| `reasoning.deep-thinking` | reasoning | 3 | 1500 | 16000 | 매우 긴 thinking |
| `reasoning.verifier` | reasoning | 2 | 4000 | 200 | 답변 검증 |
| `data.classification` | data-processing | 1 | 800 | 20 | 분류 |
| `data.extraction` | data-processing | 2 | 3000 | 300 | 구조화 추출 |
| `data.translation-batch` | data-processing | 2 | 1000 | 1000 | 배치 번역 |
| `batch.doc-summarize` | batch-offline | 3 | 16000 | 800 | 야간 요약 |
| `batch.security-scan` | batch-offline | 3 | 6000 | 400 | 코드/보안 스캔 |
| `batch.embedding-bulk` | batch-offline | 1 | 800 | 0 | 대량 임베딩 |
| `embedding.semantic-search` | embedding | 1 | 80 | 0 | 검색 query 임베딩 |
| `tool-use.single-function-call` | tool-use | 2 | 1000 | 200 | 단발 함수 호출 |

## lmtune 17 케이스와의 매핑

`workloads/_데이터셋_가이드_v3.md`의 케이스 ID는 `WorkloadCase.lmtune_case_id`에 보존된다.
없는 매핑은 `LMTUNE_CASE_HINT[(category, stage)]`로 폴백한다.

## 추가 정책

- 새 워크로드를 카탈로그에 추가할 때는 multi_turn 여부를 가장 먼저 확정한다 — 이 한 필드가
  exporter의 `mode` 결정과 변환 손실 추정을 좌우한다.
- 기존 케이스의 `typical_turns`/`input_tokens`/`output_tokens` 범위는 운영 데이터 분포가
  변화하면 보정한다. 분류 룰은 `configs/thresholds/stage_rules.yaml` 외부 파일로 분리해
  둔다 — 코드 수정 없이 운영 중 보정 가능하게 하기 위함.
