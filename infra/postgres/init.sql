-- Serving-layer schema for retail-attention-volatility

CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id          TEXT PRIMARY KEY,
    layer           TEXT NOT NULL,
    status          TEXT NOT NULL,
    records_read    BIGINT DEFAULT 0,
    records_written BIGINT DEFAULT 0,
    started_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at     TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS gold_attention_features (
    window_start    TIMESTAMPTZ NOT NULL,
    window_end      TIMESTAMPTZ NOT NULL,
    ticker          TEXT NOT NULL,
    mentions        INTEGER NOT NULL,
    unique_authors  INTEGER NOT NULL,
    engagement      DOUBLE PRECISION NOT NULL,
    avg_sentiment   DOUBLE PRECISION,
    sentiment_disp  DOUBLE PRECISION,
    attention_score DOUBLE PRECISION,
    is_spike        BOOLEAN DEFAULT FALSE,
    PRIMARY KEY (window_start, ticker)
);

CREATE TABLE IF NOT EXISTS gold_market_features (
    ts_date         DATE NOT NULL,
    ticker          TEXT NOT NULL,
    open_price      DOUBLE PRECISION,
    high_price      DOUBLE PRECISION,
    low_price       DOUBLE PRECISION,
    close_price     DOUBLE PRECISION,
    volume          BIGINT,
    realized_vol    DOUBLE PRECISION,
    parkinson_vol   DOUBLE PRECISION,
    idio_vol        DOUBLE PRECISION,
    abnormal_volume DOUBLE PRECISION,
    PRIMARY KEY (ts_date, ticker)
);

CREATE INDEX IF NOT EXISTS idx_attention_ticker_time
    ON gold_attention_features (ticker, window_start DESC);

CREATE INDEX IF NOT EXISTS idx_market_ticker_date
    ON gold_market_features (ticker, ts_date DESC);
