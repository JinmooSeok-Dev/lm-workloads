-- DuckDB DDL — lmtune requests 테이블과 컬럼명 일치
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
  PRIMARY KEY (source, req_id, started_at)
);

CREATE INDEX IF NOT EXISTS requests_started_idx ON requests(started_at);
CREATE INDEX IF NOT EXISTS requests_conv_idx ON requests(conversation_id);

CREATE TABLE IF NOT EXISTS metrics_ts (
  source            VARCHAR NOT NULL,
  ts                TIMESTAMP NOT NULL,
  name              VARCHAR NOT NULL,
  labels            VARCHAR,           -- JSON
  value             DOUBLE
);

CREATE INDEX IF NOT EXISTS metrics_ts_idx ON metrics_ts(ts);
