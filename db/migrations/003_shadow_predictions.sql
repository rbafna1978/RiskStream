CREATE TABLE IF NOT EXISTS shadow_predictions (
    id               SERIAL PRIMARY KEY,
    transaction_id   UUID NOT NULL,
    primary_score    NUMERIC(8, 6),
    shadow_score     NUMERIC(8, 6),
    primary_verdict  BOOLEAN,
    shadow_verdict   BOOLEAN,
    agreed           BOOLEAN,
    primary_version  VARCHAR,
    shadow_version   VARCHAR,
    scored_at        TIMESTAMPTZ DEFAULT now()
);
