-- DuckDB DDL — 정규화된 요청/메트릭 저장
CREATE TABLE IF NOT EXISTS requests (
  source            VARCHAR NOT NULL,
  req_id            VARCHAR NOT NULL,
  conversation_id   VARCHAR,
  turn_idx          INTEGER,
  started_at        TIMESTAMP NOT NULL,
  completed_at      TIMESTAMP,
  input_tokens      INTEGER,
  output_tokens     INTEGER,
  cached_tokens     INTEGER,
  ttft_ms           DOUBLE,
  e2e_ms            DOUBLE,
  itl_ms            DOUBLE,
  status            VARCHAR,
  model             VARCHAR,
  route             VARCHAR,
  tenant            VARCHAR,
  session_id        VARCHAR,
  trace_id          VARCHAR,
  span_id           VARCHAR,
  PRIMARY KEY (source, req_id, started_at)
);

-- W5 schema migration: 기존 store에 컬럼이 없으면 추가
ALTER TABLE requests ADD COLUMN IF NOT EXISTS tenant     VARCHAR;
ALTER TABLE requests ADD COLUMN IF NOT EXISTS session_id VARCHAR;
ALTER TABLE requests ADD COLUMN IF NOT EXISTS trace_id   VARCHAR;
ALTER TABLE requests ADD COLUMN IF NOT EXISTS span_id    VARCHAR;

CREATE INDEX IF NOT EXISTS requests_started_idx ON requests(started_at);
CREATE INDEX IF NOT EXISTS requests_conv_idx ON requests(conversation_id);
CREATE INDEX IF NOT EXISTS requests_tenant_idx ON requests(tenant);

CREATE TABLE IF NOT EXISTS metrics_ts (
  source            VARCHAR NOT NULL,
  ts                TIMESTAMP NOT NULL,
  name              VARCHAR NOT NULL,
  labels            VARCHAR,           -- JSON
  value             DOUBLE
);

CREATE INDEX IF NOT EXISTS metrics_ts_idx ON metrics_ts(ts);

-- W7+ semantic clustering: prompt 본문 임베딩 (벡터만 저장, 텍스트 X)
CREATE TABLE IF NOT EXISTS prompt_embeddings (
  source            VARCHAR NOT NULL,
  req_id            VARCHAR NOT NULL,
  model_id          VARCHAR NOT NULL,
  dim               INTEGER NOT NULL,
  vec               BLOB    NOT NULL,
  PRIMARY KEY (source, req_id, model_id)
);
CREATE INDEX IF NOT EXISTS prompt_embeddings_src_idx ON prompt_embeddings(source);
