CREATE TABLE IF NOT EXISTS merchant_features (
    merchant_id  VARCHAR PRIMARY KEY,
    fraud_rate   NUMERIC(8, 6) NOT NULL,
    tx_count     INTEGER NOT NULL,
    computed_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
