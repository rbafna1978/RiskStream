"""
Phase 5 test suite — drift detection and monitoring.

All tests are fully isolated (no real Postgres, MLflow, or Redis required).
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from features.merchant_history import MerchantFraudHistory
from monitoring.drift.psi import (
    PSI_MODERATE_DRIFT,
    PSI_NO_DRIFT,
    classify_drift,
    compute_psi,
)
from monitoring.drift.baseline import build_baseline, load_baseline, save_baseline


# ── PSI computation tests ─────────────────────────────────────────────────────


class TestComputePsi:
    def test_identical_distributions_yields_near_zero(self):
        rng = np.random.default_rng(0)
        data = rng.normal(0, 1, 1000)
        psi, breakdown = compute_psi(data, data)
        assert psi < 0.01, f"Expected PSI≈0 for identical distributions, got {psi}"
        assert len(breakdown) > 0

    def test_completely_different_distributions_yields_high_psi(self):
        baseline = np.zeros(1000)
        current = np.ones(1000) * 100.0
        psi, _ = compute_psi(baseline, current)
        assert psi > PSI_MODERATE_DRIFT, f"Expected PSI>{PSI_MODERATE_DRIFT} for disjoint distributions, got {psi}"

    def test_shifted_normal_moderate_psi(self):
        rng = np.random.default_rng(42)
        baseline = rng.normal(0, 1, 5000)
        # Shift mean by 1 standard deviation — should produce moderate drift
        current = rng.normal(1.5, 1, 5000)
        psi, _ = compute_psi(baseline, current)
        assert psi > PSI_NO_DRIFT, f"Expected PSI>{PSI_NO_DRIFT} for shifted normal, got {psi}"

    def test_same_sample_different_draw_yields_low_psi(self):
        rng = np.random.default_rng(7)
        baseline = rng.normal(0, 1, 2000)
        current = rng.normal(0, 1, 2000)
        psi, _ = compute_psi(baseline, current)
        assert psi < PSI_NO_DRIFT, f"Expected PSI<{PSI_NO_DRIFT} for same distribution, got {psi}"

    def test_binary_feature_no_drift(self):
        baseline = np.array([0.0, 1.0] * 500)
        current = np.array([0.0, 1.0] * 500)
        psi, breakdown = compute_psi(baseline, current, is_binary=True)
        assert psi < 0.01
        assert len(breakdown) == 2  # always 2 buckets for binary

    def test_binary_feature_full_drift(self):
        # Baseline: 50/50 split. Current: all 0s.
        baseline = np.array([0.0, 1.0] * 500)
        current = np.zeros(1000)
        psi, _ = compute_psi(baseline, current, is_binary=True)
        assert psi > PSI_MODERATE_DRIFT

    def test_bucket_breakdown_keys(self):
        rng = np.random.default_rng(1)
        data = rng.exponential(scale=1.0, size=500)
        _, breakdown = compute_psi(data, data)
        for entry in breakdown:
            assert "bucket" in entry
            assert "expected_pct" in entry
            assert "actual_pct" in entry
            assert "psi" in entry

    def test_psi_total_matches_bucket_sum(self):
        rng = np.random.default_rng(3)
        baseline = rng.normal(0, 1, 1000)
        current = rng.normal(0.5, 1, 1000)
        psi, breakdown = compute_psi(baseline, current)
        bucket_sum = sum(b["psi"] for b in breakdown)
        assert abs(psi - bucket_sum) < 1e-9


# ── Drift level classification tests ─────────────────────────────────────────


class TestClassifyDrift:
    def test_green(self):
        assert classify_drift(0.0) == "GREEN"
        assert classify_drift(0.05) == "GREEN"
        assert classify_drift(0.09) == "GREEN"

    def test_yellow(self):
        assert classify_drift(0.1) == "YELLOW"
        assert classify_drift(0.15) == "YELLOW"
        assert classify_drift(0.19) == "YELLOW"

    def test_red(self):
        assert classify_drift(0.2) == "RED"
        assert classify_drift(0.5) == "RED"
        assert classify_drift(1.0) == "RED"

    def test_threshold_boundaries(self):
        # Exactly at PSI_NO_DRIFT boundary
        assert classify_drift(PSI_NO_DRIFT) == "YELLOW"
        # Exactly at PSI_MODERATE_DRIFT boundary
        assert classify_drift(PSI_MODERATE_DRIFT) == "RED"


# ── Baseline build / save / load roundtrip ────────────────────────────────────


class TestBaselineRoundtrip:
    def _make_fake_parquet(self, tmp_path: str, n: int = 200) -> str:
        """Write a minimal parquet file with all 13 FEATURE_NAMES columns."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        from features.feature_definitions import FEATURE_NAMES

        rng = np.random.default_rng(0)
        data = {}
        for name in FEATURE_NAMES:
            if name == "is_weekend":
                data[name] = rng.integers(0, 2, n).tolist()
            else:
                data[name] = rng.normal(0, 1, n).tolist()
        data["is_fraud"] = rng.integers(0, 2, n).tolist()

        path = os.path.join(tmp_path, "training_features.parquet")
        pq.write_table(pa.table(data), path)
        return path

    def test_build_returns_all_feature_names(self, tmp_path):
        from features.feature_definitions import FEATURE_NAMES
        parquet_path = self._make_fake_parquet(str(tmp_path))
        baseline = build_baseline(parquet_path)
        for name in FEATURE_NAMES:
            assert name in baseline, f"Feature {name} missing from baseline"

    def test_baseline_uses_only_the_newest_rows(self, tmp_path):
        """The merchant rate starts at 0 for everyone. Early rows would look like drift."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        from features.feature_definitions import FEATURE_NAMES
        path = os.path.join(str(tmp_path), "ordered.parquet")
        pq.write_table(pa.table({name: np.arange(1000.0) for name in FEATURE_NAMES}), path)
        assert build_baseline(path)["merchant_fraud_rate_historical"]["min"] == 800.0

    def test_build_with_iso_forest_includes_anomaly_score(self, tmp_path):
        parquet_path = self._make_fake_parquet(str(tmp_path))
        mock_iso = MagicMock()
        mock_iso.decision_function.return_value = np.zeros(200)
        baseline = build_baseline(parquet_path, iso_forest=mock_iso)
        assert "anomaly_score" in baseline

    def test_baseline_entry_has_required_keys(self, tmp_path):
        parquet_path = self._make_fake_parquet(str(tmp_path))
        baseline = build_baseline(parquet_path)
        for name, info in baseline.items():
            for key in ("values", "edges", "mean", "std", "min", "max", "is_binary"):
                assert key in info, f"Key '{key}' missing for feature '{name}'"

    def test_save_and_load_roundtrip(self, tmp_path):
        parquet_path = self._make_fake_parquet(str(tmp_path))
        baseline = build_baseline(parquet_path)

        json_path = os.path.join(str(tmp_path), "baseline.json")
        save_baseline(baseline, json_path)

        loaded = load_baseline(json_path)
        assert set(loaded.keys()) == set(baseline.keys())
        for name in baseline:
            assert abs(loaded[name]["mean"] - baseline[name]["mean"]) < 1e-9
            assert loaded[name]["values"] == baseline[name]["values"]

    def test_is_weekend_is_flagged_as_binary(self, tmp_path):
        parquet_path = self._make_fake_parquet(str(tmp_path))
        baseline = build_baseline(parquet_path)
        assert baseline["is_weekend"]["is_binary"] is True

    def test_sampled_values_length_bounded(self, tmp_path):
        parquet_path = self._make_fake_parquet(str(tmp_path), n=50)
        baseline = build_baseline(parquet_path)
        for info in baseline.values():
            assert len(info["values"]) <= 50


# ── Detector summary structure test ──────────────────────────────────────────


class TestDetectorSummaryStructure:
    """Verify run_drift_detection returns the expected dict shape using all mocks."""

    def _fake_baseline(self) -> dict:
        """Build an in-memory baseline from synthetic arrays."""
        from features.feature_definitions import FEATURE_NAMES

        rng = np.random.default_rng(0)
        baseline = {}
        for name in FEATURE_NAMES:
            vals = rng.normal(0, 1, 200).tolist()
            baseline[name] = {
                "values": vals,
                "edges": np.percentile(vals, np.linspace(0, 100, 11)).tolist(),
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "is_binary": name == "is_weekend",
            }
        return baseline

    def _fake_rows(self, n: int = 100):
        """Produce fake DB rows: (card_id, merchant_id, amount, ts_epoch, credit_limit)."""
        import time
        base_ts = time.time() - 3600
        return [
            (
                f"CARD_{i % 10:04d}",
                f"MER_{i % 20:04d}",
                float(50 + i),
                base_ts + i * 10,
                5000.0,
            )
            for i in range(n)
        ]

    def test_returns_required_keys(self):
        from monitoring.drift.detector import run_drift_detection

        fake_baseline = self._fake_baseline()
        fake_rows = self._fake_rows()

        mock_result = MagicMock()
        mock_result.fetchall.return_value = fake_rows

        mock_conn = MagicMock()
        mock_conn.__enter__ = MagicMock(return_value=mock_conn)
        mock_conn.__exit__ = MagicMock(return_value=False)
        mock_conn.execute.return_value = mock_result

        mock_engine = MagicMock()
        mock_engine.connect.return_value = mock_conn
        mock_engine.begin.return_value = mock_conn

        with (
            patch("monitoring.drift.detector.load_baseline", return_value=fake_baseline),
            patch("monitoring.drift.detector.get_engine", return_value=mock_engine),
            patch("monitoring.drift.detector.load_merchant_history", return_value=MerchantFraudHistory()),
            patch("monitoring.drift.detector._write_results"),
            # Unpatched, this trains and registers a real model on every test run.
            patch("monitoring.alerts.handler.trigger_retraining") as retrain,
        ):
            result = run_drift_detection(window_hours=1)

        assert result["retraining_triggered"] is True
        retrain.assert_called_once()
        assert retrain.call_args[0][0]["drifted_features"] == result["drifted_features"]

        assert "run_id" in result
        assert "drifted_features" in result
        assert "max_psi" in result
        assert "retraining_triggered" in result
        assert "feature_results" in result
        assert isinstance(result["drifted_features"], list)
        assert isinstance(result["max_psi"], float)

    def test_public_demo_reports_drift_but_never_retrains(self, monkeypatch):
        from config.settings import settings
        from monitoring.drift.detector import run_drift_detection

        monkeypatch.setattr(settings, "public_demo", True)

        fake_baseline = self._fake_baseline()
        fake_rows = self._fake_rows()

        mock_result = MagicMock()
        mock_result.fetchall.return_value = fake_rows

        mock_conn = MagicMock()
        mock_conn.__enter__ = MagicMock(return_value=mock_conn)
        mock_conn.__exit__ = MagicMock(return_value=False)
        mock_conn.execute.return_value = mock_result

        mock_engine = MagicMock()
        mock_engine.connect.return_value = mock_conn
        mock_engine.begin.return_value = mock_conn

        with (
            patch("monitoring.drift.detector.load_baseline", return_value=fake_baseline),
            patch("monitoring.drift.detector.get_engine", return_value=mock_engine),
            patch("monitoring.drift.detector.load_merchant_history", return_value=MerchantFraudHistory()),
            patch("monitoring.drift.detector._write_results"),
            # Unpatched, this trains and registers a real model on every test run.
            patch("monitoring.alerts.handler.trigger_retraining") as retrain,
        ):
            result = run_drift_detection(window_hours=1)

        assert result["drifted_features"]
        assert result["retraining_triggered"] is False
        retrain.assert_not_called()

    @pytest.mark.parametrize("amount_shift, expected", [(0.0, []), (3.0, ["amount_log"])])
    def test_an_ordinary_saturday_is_not_drift_but_shifted_amounts_are(self, amount_shift, expected):
        """A 24h window holds one or two weekdays. It must be compared with the same weekdays,
        including for features that depend on the weekday, such as the anomaly score."""
        from datetime import datetime, timezone

        from features.feature_definitions import FEATURE_NAMES
        from monitoring.drift.detector import run_drift_detection

        rng = np.random.default_rng(0)

        def rows(weekdays: np.ndarray) -> np.ndarray:
            X = rng.normal(0, 1, (len(weekdays), len(FEATURE_NAMES)))
            X[:, FEATURE_NAMES.index("day_of_week")] = weekdays
            X[:, FEATURE_NAMES.index("is_weekend")] = weekdays >= 5
            X[:, FEATURE_NAMES.index("tx_velocity_ratio")] += 5 * (weekdays >= 5)
            return X

        reference = rows(np.arange(14_000) % 7)
        baseline = {name: {"values": reference[:, i]} for i, name in enumerate(FEATURE_NAMES)}
        # The 02:00 job sees most of Friday and the first two hours of Saturday, or the reverse.
        window = rows(np.where(np.arange(5_000) % 12 == 0, 4, 5))
        window[:, FEATURE_NAMES.index("amount_log")] += amount_shift
        now = datetime.now(tz=timezone.utc)

        with (
            patch("monitoring.drift.detector.load_baseline", return_value=baseline),
            patch("monitoring.drift.detector._compute_features_for_window", return_value=(window, now, now)),
            patch("monitoring.drift.detector._write_results"),
            patch("monitoring.alerts.handler.trigger_retraining") as retrain,
        ):
            result = run_drift_detection()

        assert result["drifted_features"] == expected
        assert retrain.called is bool(expected)

    def test_insufficient_data_returns_error_key(self):
        from monitoring.drift.detector import run_drift_detection

        fake_baseline = self._fake_baseline()
        mock_result = MagicMock()
        mock_result.fetchall.return_value = []

        mock_conn = MagicMock()
        mock_conn.__enter__ = MagicMock(return_value=mock_conn)
        mock_conn.__exit__ = MagicMock(return_value=False)
        mock_conn.execute.return_value = mock_result

        mock_engine = MagicMock()
        mock_engine.connect.return_value = mock_conn

        with (
            patch("monitoring.drift.detector.load_baseline", return_value=fake_baseline),
            patch("monitoring.drift.detector.get_engine", return_value=mock_engine),
            patch("monitoring.drift.detector.load_merchant_history", return_value=MerchantFraudHistory()),
        ):
            result = run_drift_detection(window_hours=1)

        assert result.get("error") == "insufficient_data"
        assert result["retraining_triggered"] is False


# ── Simulate drift PSI increase test ─────────────────────────────────────────


class TestSimulateDriftPsiIncrease:
    """Verify that multiplying amounts by 3x produces PSI ≥ 0.2 for affected features."""

    def test_amount_log_drift_after_3x_multiplier(self):
        import math

        rng = np.random.default_rng(42)
        # Synthetic amounts drawn from exponential distribution (realistic transaction amounts)
        baseline_amounts = rng.exponential(scale=100, size=5000)
        drifted_amounts = baseline_amounts[:1000] * 3.0  # 3x drift on a subset

        baseline_log = np.log1p(baseline_amounts)
        drifted_log = np.log1p(drifted_amounts)

        psi, _ = compute_psi(baseline_log, drifted_log)
        assert psi >= PSI_MODERATE_DRIFT, (
            f"Expected PSI ≥ {PSI_MODERATE_DRIFT} for 3x amount drift on amount_log, got {psi:.4f}"
        )

    def test_amount_to_limit_ratio_drift_after_3x_multiplier(self):
        rng = np.random.default_rng(42)
        amounts = rng.exponential(scale=100, size=5000)
        limits = rng.uniform(1000, 10000, size=5000)

        baseline_ratios = amounts / limits
        drifted_ratios = (amounts[:1000] * 3.0) / limits[:1000]

        psi, _ = compute_psi(baseline_ratios, drifted_ratios)
        assert psi >= PSI_MODERATE_DRIFT, (
            f"Expected PSI ≥ {PSI_MODERATE_DRIFT} for 3x amount drift on amount_to_limit_ratio, got {psi:.4f}"
        )

    def test_no_drift_baseline_vs_same_distribution(self):
        rng = np.random.default_rng(99)
        amounts = rng.exponential(scale=100, size=10000)
        baseline_log = np.log1p(amounts[:5000])
        current_log = np.log1p(amounts[5000:])

        psi, _ = compute_psi(baseline_log, current_log)
        assert psi < PSI_NO_DRIFT, (
            f"Expected PSI < {PSI_NO_DRIFT} for identical distribution, got {psi:.4f}"
        )
