"""
Drift detection orchestrator.

Runs nightly (or on demand) to compute PSI on all monitored features
over the most recent transaction window, writes results to Postgres, and
triggers retraining if any feature exceeds the PSI threshold.

Run directly:
    python -m monitoring.drift.detector
"""

from __future__ import annotations

import bisect
import logging
import math
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
from sqlalchemy import text

from config.settings import settings
from db.session import get_engine
from features.feature_definitions import (
    DEFAULT_TIME_SINCE_LAST_TX,
    FEATURE_NAMES,
    WINDOW_24H_SECS,
    compute_7d_deviation_features,
    compute_behavioral_deviation_features,
    compute_card_rolling_features,
)
from features.merchant_history import load_merchant_history
from monitoring.drift.baseline import load_baseline
from monitoring.drift.psi import BINARY_FEATURES, PSI_MODERATE_DRIFT, classify_drift, compute_psi

logger = logging.getLogger(__name__)

_CONTEXT_HOURS: int = 8 * 24  # 8 days of history so 7-day rolling aggregates are accurate

_TX_QUERY = text("""
    SELECT
        t.card_id,
        t.merchant_id,
        t.amount::double precision,
        EXTRACT(EPOCH FROM t.timestamp)::double precision AS ts_epoch,
        c.credit_limit::double precision
    FROM transactions t
    JOIN cards c ON t.card_id = c.card_id
    WHERE t.timestamp >= :context_start AND t.timestamp <= :window_end
    ORDER BY t.timestamp ASC, t.transaction_id ASC
""")

_INSERT_DRIFT_REPORT = text("""
    INSERT INTO drift_reports
        (run_id, feature_name, psi_score, drift_detected, bucket_count)
    VALUES
        (:run_id, :feature_name, :psi_score, :drift_detected, :bucket_count)
""")

_INSERT_DRIFT_SUMMARY = text("""
    INSERT INTO drift_run_summary
        (run_id, total_features, drifted_features, max_psi_score,
         retraining_triggered, window_start, window_end)
    VALUES
        (:run_id, :total_features, :drifted_features, :max_psi_score,
         :retraining_triggered, :window_start, :window_end)
""")


def _compute_features_for_window(
    window_hours: int,
    iso_forest: Any | None,
) -> tuple[np.ndarray | None, datetime, datetime]:
    """
    Compute features for transactions in the last window_hours.

    Loads an extra _CONTEXT_HOURS of history before the target window to
    ensure rolling aggregates are computed point-in-time correctly.

    Returns:
        (feature_matrix, window_start, window_end)
        feature_matrix shape: (n, 13 or 14) — None if too few transactions.
    """
    now = datetime.now(tz=timezone.utc)
    window_start = now - timedelta(hours=window_hours)
    context_start = window_start - timedelta(hours=_CONTEXT_HOURS)

    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(_TX_QUERY, {"context_start": context_start, "window_end": now}).fetchall()

    if not rows:
        logger.warning("No transactions found in the query window.")
        return None, window_start, now

    logger.info(
        "Loaded %d transactions (context+target, from %s).", len(rows), context_start.isoformat()
    )

    merchant_history = load_merchant_history()

    window_start_epoch = window_start.timestamp()

    # Per-entity rolling histories (sorted ascending, built up as we iterate)
    card_ts: dict[str, list[float]] = {}
    card_amt: dict[str, list[float]] = {}
    merch_ts: dict[str, list[float]] = {}

    # Accumulate features only for the target window
    rows_out: list[list[float]] = []

    for row in rows:
        card_id, merch_id, amount, ts_epoch, credit_limit = (
            row[0], row[1], row[2], row[3], row[4],
        )

        c_ts = card_ts.setdefault(card_id, [])
        c_amt = card_amt.setdefault(card_id, [])
        m_ts = merch_ts.setdefault(merch_id, [])

        # Transaction-level features
        import datetime as _dt
        ts_dt = _dt.datetime.fromtimestamp(ts_epoch, tz=timezone.utc)
        amount_log = math.log1p(amount)
        hour_of_day = float(ts_dt.hour)
        day_of_week = float(ts_dt.weekday())
        is_weekend = float(ts_dt.weekday() >= 5)
        amount_to_limit_ratio = amount / credit_limit if credit_limit > 0 else 0.0

        # Card rolling features (using history strictly before this tx)
        rolling = compute_card_rolling_features(c_ts, c_amt, ts_epoch)

        # Behavioral deviation (24h) + 7-day personalization features
        deviation = compute_behavioral_deviation_features(
            amount=amount,
            avg_24h=rolling["tx_amount_avg_24h"],
            std_24h=rolling["tx_amount_std_24h"],
            count_24h=rolling["tx_count_24h"],
            count_1h=rolling["tx_count_1h"],
        )
        deviation_7d = compute_7d_deviation_features(
            amount=amount,
            avg_7d=rolling["tx_amount_avg_7d"],
            std_7d=rolling["tx_amount_std_7d"],
            count_7d=rolling["tx_count_7d"],
        )

        # Merchant features
        merchant_fraud_rate = merchant_history.rate(merch_id, ts_epoch)
        lo_24h = bisect.bisect_left(m_ts, ts_epoch - WINDOW_24H_SECS)
        merchant_tx_count_24h = float(len(m_ts) - lo_24h)

        # Append to histories AFTER computing features (point-in-time correct)
        c_ts.append(ts_epoch)
        c_amt.append(amount)
        m_ts.append(ts_epoch)

        # Only collect rows inside the target window. Build a name→value dict and
        # emit in FEATURE_NAMES order so X columns align with the serving contract.
        if ts_epoch >= window_start_epoch:
            feat_vals: dict[str, float] = {
                "amount_log":                    amount_log,
                "hour_of_day":                   hour_of_day,
                "day_of_week":                   day_of_week,
                "is_weekend":                    is_weekend,
                "amount_to_limit_ratio":         amount_to_limit_ratio,
                "tx_count_1h":                   float(rolling["tx_count_1h"]),
                "tx_count_24h":                  float(rolling["tx_count_24h"]),
                "tx_amount_sum_1h":              float(rolling["tx_amount_sum_1h"]),
                "tx_amount_avg_24h":             float(rolling["tx_amount_avg_24h"]),
                "tx_amount_std_24h":             float(rolling["tx_amount_std_24h"]),
                "time_since_last_tx":            float(rolling["time_since_last_tx"]),
                "tx_count_7d":                   float(rolling["tx_count_7d"]),
                "tx_amount_avg_7d":              float(rolling["tx_amount_avg_7d"]),
                "tx_amount_std_7d":              float(rolling["tx_amount_std_7d"]),
                "merchant_fraud_rate_historical": float(merchant_fraud_rate),
                "merchant_tx_count_24h":         merchant_tx_count_24h,
                "amount_vs_avg_ratio":           deviation["amount_vs_avg_ratio"],
                "amount_z_score":                deviation["amount_z_score"],
                "amount_vs_7d_avg":              deviation_7d["amount_vs_7d_avg"],
                "amount_7d_z_score":             deviation_7d["amount_7d_z_score"],
                "tx_velocity_ratio":             deviation["tx_velocity_ratio"],
                "is_round_amount":               1.0 if (amount % 100 == 0 and amount >= 100) else 0.0,
            }
            rows_out.append([feat_vals[name] for name in FEATURE_NAMES])

    if not rows_out:
        logger.warning("No transactions fall within the target window (%s — %s).", window_start, now)
        return None, window_start, now

    X = np.array(rows_out, dtype=float)
    logger.info("%d transactions in target window; feature matrix shape %s.", len(rows_out), X.shape)

    if iso_forest is not None:
        anomaly_scores = -iso_forest.decision_function(X).reshape(-1, 1)
        X = np.hstack([X, anomaly_scores])

    return X, window_start, now


def _matching_baseline_rows(baseline_weekdays: np.ndarray, window_weekdays: np.ndarray) -> np.ndarray:
    """
    Indices of baseline rows, resampled to the window's weekday mix.

    A 24h window holds one or two weekdays and the baseline holds all seven. Compared
    directly, the calendar features and the anomaly score built on them always drift.
    """
    weights = np.zeros(len(baseline_weekdays))
    for day in np.unique(window_weekdays):
        same_day = baseline_weekdays == day
        if same_day.any():
            weights[same_day] = (window_weekdays == day).sum() / same_day.sum()
    if not weights.any():
        logger.warning("Baseline has none of the window's weekdays, comparing with all of it.")
        return np.arange(len(baseline_weekdays))
    rng = np.random.default_rng(42)
    return rng.choice(len(weights), size=len(weights), p=weights / weights.sum())


def _write_results(
    run_id: str,
    feature_results: dict[str, dict],
    window_start: datetime,
    window_end: datetime,
    retraining_triggered: bool,
) -> None:
    drifted_count = sum(1 for r in feature_results.values() if r["drift_detected"])
    max_psi = max(r["psi"] for r in feature_results.values())
    total = len(feature_results)

    engine = get_engine()
    with engine.begin() as conn:
        report_rows = [
            {
                "run_id": run_id,
                "feature_name": name,
                "psi_score": round(info["psi"], 6),
                "drift_detected": info["drift_detected"],
                "bucket_count": info["bucket_count"],
            }
            for name, info in feature_results.items()
        ]
        conn.execute(_INSERT_DRIFT_REPORT, report_rows)
        conn.execute(
            _INSERT_DRIFT_SUMMARY,
            {
                "run_id": run_id,
                "total_features": total,
                "drifted_features": drifted_count,
                "max_psi_score": round(max_psi, 6),
                "retraining_triggered": retraining_triggered,
                "window_start": window_start,
                "window_end": window_end,
            },
        )


def _print_summary_table(feature_results: dict[str, dict], run_id: str) -> None:
    header = f"{'Feature':<40} {'PSI':>8}  {'Level':<8}  {'Drift?'}"
    separator = "─" * len(header)
    print(f"\n{separator}")
    print(f"Drift Detection Run: {run_id}")
    print(separator)
    print(header)
    print(separator)
    for name, info in feature_results.items():
        drift_marker = "⚠ YES" if info["drift_detected"] else "  no"
        print(
            f"{name:<40} {info['psi']:>8.4f}  {info['drift_level']:<8}  {drift_marker}"
        )
    print(separator)
    drifted = [n for n, r in feature_results.items() if r["drift_detected"]]
    print(f"Drifted features ({len(drifted)}): {drifted if drifted else 'none'}\n")


def run_drift_detection(window_hours: int = 24) -> dict:
    """
    Run PSI drift detection over the last window_hours of transactions.

    Writes results to drift_reports and drift_run_summary tables.
    Triggers retraining if any feature has PSI ≥ settings.psi_drift_threshold.

    Returns:
        Summary dict with run_id, drifted_features, max_psi, retraining_triggered,
        feature_results.
    """
    run_id = str(uuid.uuid4())
    logger.info("Starting drift detection run %s (window=%dh)", run_id, window_hours)

    # Load baseline
    baseline = load_baseline(settings.baseline_path)
    baseline_feature_names = list(baseline.keys())

    # Load iso_forest if anomaly_score is in the baseline
    iso_forest: Any | None = None
    if "anomaly_score" in baseline_feature_names:
        try:
            from models.serving.loader import load_isolation_forest
            iso_forest = load_isolation_forest()
        except Exception as exc:
            logger.warning("Could not load isolation forest (%s) — skipping anomaly_score.", exc)
            baseline_feature_names = [n for n in baseline_feature_names if n != "anomaly_score"]

    # Compute features for the target window
    X, window_start, window_end = _compute_features_for_window(window_hours, iso_forest)

    if X is None or len(X) < 10:
        logger.warning("Insufficient data for drift detection (%s rows). Skipping.", len(X) if X is not None else 0)
        return {
            "run_id": run_id,
            "drifted_features": [],
            "max_psi": 0.0,
            "retraining_triggered": False,
            "feature_results": {},
            "error": "insufficient_data",
        }

    # FEATURE_NAMES order is the column order in X (base features + optional anomaly_score)
    current_feature_names = list(FEATURE_NAMES) + (["anomaly_score"] if iso_forest is not None else [])
    # Only keep features that exist in both current data and baseline
    monitored = [n for n in current_feature_names if n in baseline]

    feature_results: dict[str, dict] = {}
    buckets = 10

    # Every baseline feature was sampled from the same rows, so one index fits them all.
    matching = _matching_baseline_rows(
        np.array(baseline["day_of_week"]["values"]), X[:, FEATURE_NAMES.index("day_of_week")]
    )

    for name in monitored:
        col_idx = current_feature_names.index(name)  # X column for this feature
        baseline_vals = np.array(baseline[name]["values"], dtype=float)[matching]
        current_vals = X[:, col_idx]
        is_binary = name in BINARY_FEATURES

        psi, breakdown = compute_psi(
            baseline_vals, current_vals, buckets=buckets, is_binary=is_binary
        )
        drift_level = classify_drift(psi)
        drift_detected = psi >= settings.psi_drift_threshold

        if drift_level == "YELLOW":
            logger.warning("Moderate drift on feature '%s': PSI=%.4f", name, psi)

        feature_results[name] = {
            "psi": psi,
            "drift_level": drift_level,
            "drift_detected": drift_detected,
            "bucket_count": len(breakdown) if not is_binary else 2,
        }

    _print_summary_table(feature_results, run_id)

    drifted_features = [n for n, r in feature_results.items() if r["drift_detected"]]
    max_psi = max(r["psi"] for r in feature_results.values()) if feature_results else 0.0
    max_psi_feature = max(feature_results, key=lambda n: feature_results[n]["psi"]) if feature_results else ""

    # The public demo server is too small to train on, so it only reports drift.
    retraining_triggered = len(drifted_features) > 0 and not settings.public_demo

    # Persist results
    try:
        _write_results(run_id, feature_results, window_start, window_end, retraining_triggered)
        logger.info("Drift results written to Postgres (run_id=%s).", run_id)
    except Exception as exc:
        logger.error("Failed to write drift results to Postgres: %s", exc)

    # Trigger retraining if needed
    if retraining_triggered:
        from monitoring.alerts.handler import trigger_retraining
        summary = {
            "run_id": run_id,
            "drifted_features": drifted_features,
            "max_psi": max_psi,
            "max_psi_feature": max_psi_feature,
        }
        trigger_retraining(summary)

    return {
        "run_id": run_id,
        "window_start": window_start.isoformat(),
        "window_end": window_end.isoformat(),
        "total_transactions": len(X),
        "drifted_features": drifted_features,
        "max_psi": max_psi,
        "max_psi_feature": max_psi_feature,
        "retraining_triggered": retraining_triggered,
        "feature_results": {
            name: {"psi": r["psi"], "drift_level": r["drift_level"], "drift_detected": r["drift_detected"]}
            for name, r in feature_results.items()
        },
    }


if __name__ == "__main__":
    import argparse
    import logging as _logging

    _logging.basicConfig(
        level=_logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )

    parser = argparse.ArgumentParser(description="Run PSI drift detection")
    parser.add_argument(
        "--window-hours",
        type=int,
        default=24,
        help="Hours of recent transactions to analyse (default: 24). "
             "Use 2160 (90 days) to cover the full synthetic dataset.",
    )
    args = parser.parse_args()

    result = run_drift_detection(window_hours=args.window_hours)
    print(f"Run complete. run_id={result['run_id']}")
    print(f"Retraining triggered: {result['retraining_triggered']}")
