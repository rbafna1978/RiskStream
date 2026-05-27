-- Phase 5: Drift monitoring tables

CREATE TABLE IF NOT EXISTS drift_reports (
    id              SERIAL PRIMARY KEY,
    run_id          UUID NOT NULL,
    feature_name    VARCHAR NOT NULL,
    psi_score       NUMERIC(10, 6) NOT NULL,
    drift_detected  BOOLEAN NOT NULL,
    bucket_count    INTEGER NOT NULL,
    computed_at     TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_drift_reports_run_id ON drift_reports(run_id);
CREATE INDEX IF NOT EXISTS idx_drift_reports_computed_at ON drift_reports(computed_at);

CREATE TABLE IF NOT EXISTS drift_run_summary (
    run_id              UUID PRIMARY KEY,
    total_features      INTEGER NOT NULL,
    drifted_features    INTEGER NOT NULL,
    max_psi_score       NUMERIC(10, 6) NOT NULL,
    retraining_triggered BOOLEAN NOT NULL,
    window_start        TIMESTAMPTZ NOT NULL,
    window_end          TIMESTAMPTZ NOT NULL,
    completed_at        TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS retraining_log (
    id                  SERIAL PRIMARY KEY,
    trigger_run_id      UUID NOT NULL,
    triggered_at        TIMESTAMPTZ DEFAULT now(),
    new_model_version   VARCHAR,
    new_pr_auc          NUMERIC(8, 6),
    previous_pr_auc     NUMERIC(8, 6),
    status              VARCHAR NOT NULL,
    completed_at        TIMESTAMPTZ
);
