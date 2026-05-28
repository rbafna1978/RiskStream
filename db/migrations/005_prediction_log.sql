-- Phase 6: Prediction logging for dashboard live feed

CREATE TABLE IF NOT EXISTS prediction_log (
    id              SERIAL PRIMARY KEY,
    transaction_id  UUID NOT NULL,
    card_id         VARCHAR,
    merchant_id     VARCHAR,
    amount          NUMERIC(12, 2),
    fraud_score     NUMERIC(8, 6),
    is_fraud        BOOLEAN,
    risk_level      VARCHAR,
    model_version   VARCHAR,
    latency_ms      NUMERIC(8, 3),
    scored_at       TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_prediction_log_scored_at ON prediction_log(scored_at DESC);
