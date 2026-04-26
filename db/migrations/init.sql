CREATE TABLE IF NOT EXISTS cards (
    card_id       VARCHAR PRIMARY KEY,
    card_type     VARCHAR NOT NULL,
    credit_limit  NUMERIC(12, 2) NOT NULL,
    country       VARCHAR(3) NOT NULL
);

CREATE TABLE IF NOT EXISTS transactions (
    transaction_id   UUID PRIMARY KEY,
    card_id          VARCHAR NOT NULL REFERENCES cards(card_id),
    merchant_id      VARCHAR NOT NULL,
    merchant_category VARCHAR NOT NULL,
    amount           NUMERIC(12, 2) NOT NULL,
    currency         VARCHAR(3) NOT NULL DEFAULT 'USD',
    timestamp        TIMESTAMPTZ NOT NULL,
    is_fraud         BOOLEAN NOT NULL,
    ingested_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_transactions_card_id   ON transactions(card_id);
CREATE INDEX IF NOT EXISTS idx_transactions_timestamp ON transactions(timestamp);
CREATE INDEX IF NOT EXISTS idx_transactions_is_fraud  ON transactions(is_fraud);
