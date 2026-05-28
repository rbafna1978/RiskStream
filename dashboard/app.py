"""
RiskStream Streamlit Dashboard — 5 pages:
  1. System Overview
  2. Live Scoring
  3. Model Performance
  4. Drift Monitor
  5. Retraining History
"""

from __future__ import annotations

import os
import time
import uuid
from datetime import datetime, timezone

import httpx
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import text

from db.session import get_engine

# ── Config ─────────────────────────────────────────────────────────────────
API_URL = os.environ.get("API_URL", "http://localhost:8000")
_HTTP_TIMEOUT = 5.0
_REFRESH_INTERVAL = 30

st.set_page_config(
    page_title="RiskStream",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar navigation + auto-refresh ──────────────────────────────────────
st.sidebar.title("🔍 RiskStream")
st.sidebar.caption("Real-time fraud detection")

page = st.sidebar.radio(
    "Navigation",
    [
        "System Overview",
        "Live Scoring",
        "Model Performance",
        "Drift Monitor",
        "Retraining History",
    ],
)

st.sidebar.divider()

if "last_refresh" not in st.session_state:
    st.session_state.last_refresh = time.time()

elapsed = time.time() - st.session_state.last_refresh
remaining = max(0, _REFRESH_INTERVAL - int(elapsed))
st.sidebar.caption(f"Auto-refresh in {remaining}s")

if elapsed >= _REFRESH_INTERVAL:
    st.session_state.last_refresh = time.time()
    st.rerun()


# ── Helpers ────────────────────────────────────────────────────────────────

def _api_get(path: str) -> dict | None:
    try:
        r = httpx.get(f"{API_URL}{path}", timeout=_HTTP_TIMEOUT)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.warning(f"⚠️ API unavailable ({exc}). Some data may be stale.")
        return None


def _api_post(path: str, json: dict | None = None) -> dict | None:
    try:
        r = httpx.post(f"{API_URL}{path}", json=json or {}, timeout=_HTTP_TIMEOUT)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.error(f"API call failed: {exc}")
        return None


def _db_query(sql: str, params: dict | None = None) -> list[dict]:
    try:
        engine = get_engine()
        with engine.connect() as conn:
            rows = conn.execute(text(sql), params or {}).fetchall()
        return [dict(row._mapping) for row in rows]
    except Exception as exc:
        st.warning(f"Database query failed: {exc}")
        return []


@st.cache_data(ttl=30)
def _cached_health() -> dict | None:
    return _api_get("/health")


@st.cache_data(ttl=30)
def _cached_recent_predictions(n: int = 20) -> list[dict]:
    return _db_query(
        """
        SELECT transaction_id, card_id, merchant_id, amount::float,
               fraud_score::float, is_fraud, risk_level, model_version,
               latency_ms::float, scored_at
        FROM prediction_log
        ORDER BY scored_at DESC
        LIMIT :n
        """,
        {"n": n},
    )


@st.cache_data(ttl=60)
def _cached_drift_summary() -> list[dict]:
    return _db_query(
        """
        SELECT run_id::text, total_features, drifted_features,
               max_psi_score::float, retraining_triggered, completed_at
        FROM drift_run_summary
        ORDER BY completed_at DESC
        LIMIT 10
        """
    )


@st.cache_data(ttl=60)
def _cached_drift_reports(run_id: str) -> list[dict]:
    return _db_query(
        """
        SELECT feature_name, psi_score::float, drift_detected
        FROM drift_reports
        WHERE run_id = :run_id
        ORDER BY psi_score DESC
        """,
        {"run_id": run_id},
    )


@st.cache_data(ttl=60)
def _cached_retraining_log() -> list[dict]:
    return _db_query(
        """
        SELECT id, trigger_run_id::text, triggered_at, status,
               new_model_version, new_pr_auc::float, previous_pr_auc::float,
               completed_at
        FROM retraining_log
        ORDER BY triggered_at DESC
        LIMIT 50
        """
    )


@st.cache_data(ttl=120)
def _cached_mlflow_run_metrics(model_version: str) -> dict:
    try:
        import mlflow
        from config.settings import settings

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        client = mlflow.MlflowClient()
        versions = client.search_model_versions(f"name='{settings.model_name}'")
        if not versions:
            return {}
        target = next(
            (v for v in versions if v.version == model_version), versions[-1]
        )
        run = mlflow.get_run(target.run_id)
        return dict(run.data.metrics)
    except Exception:
        return {}


@st.cache_data(ttl=120)
def _cached_feature_importance(model_version: str) -> list[dict]:
    try:
        import json
        import mlflow
        from config.settings import settings

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        client = mlflow.MlflowClient()
        versions = client.search_model_versions(f"name='{settings.model_name}'")
        if not versions:
            return []
        target = next(
            (v for v in versions if v.version == model_version), versions[-1]
        )
        artifacts = client.list_artifacts(target.run_id, "artifacts")
        fi_artifact = next(
            (a for a in artifacts if a.path.startswith("artifacts/feature_importance")),
            None,
        )
        if fi_artifact is None:
            return []
        local_path = mlflow.artifacts.download_artifacts(
            f"runs:/{target.run_id}/{fi_artifact.path}"
        )
        with open(local_path) as fh:
            data = json.load(fh)
        raw = data.get("all", data)
        features = [{"feature": k, "importance": v} for k, v in raw.items()]
        return sorted(features, key=lambda x: x.get("importance", 0), reverse=True)
    except Exception:
        return []


# ── Risk level badge ────────────────────────────────────────────────────────

def _risk_badge(level: str) -> str:
    colours = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🔴"}
    return f"{colours.get(level, '⚪')} {level}"


# ══════════════════════════════════════════════════════════════════════════════
# Page 1 — System Overview
# ══════════════════════════════════════════════════════════════════════════════

def page_overview() -> None:
    st.title("System Overview")

    health = _cached_health()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        status = "🟢 Online" if health else "🔴 Offline"
        st.metric("API Status", status)
    with col2:
        version = health.get("primary_model_version", "—") if health else "—"
        st.metric("Model Version", f"v{version}")
    with col3:
        redis = health.get("redis", "unknown") if health else "unknown"
        st.metric("Redis", "🟢 Connected" if redis == "connected" else "🔴 " + redis)
    with col4:
        uptime = health.get("uptime_seconds", 0) if health else 0
        mins = int(uptime // 60)
        st.metric("API Uptime", f"{mins}m {int(uptime % 60)}s")

    st.divider()

    st.subheader("Architecture")
    st.code(
        """
  ┌──────────────────────────────────────────────────────────────────────┐
  │                           RiskStream                                  │
  │                                                                        │
  │  ┌─────────────┐    ┌──────────────────┐    ┌─────────────────────┐  │
  │  │ Transaction │───▶│ Feature Pipeline  │───▶│  XGBoost +          │  │
  │  │  Generator  │    │  Offline: Parquet │    │  Isolation Forest   │  │
  │  │  (500k rows)│    │  Online:  Redis   │    │  + Platt Calibration│  │
  │  └─────────────┘    └──────────────────┘    └─────────────────────┘  │
  │         │                                             │               │
  │         ▼                                             ▼               │
  │   ┌───────────┐                             ┌────────────────┐        │
  │   │ PostgreSQL│                             │     MLflow     │        │
  │   │  (system  │◀────────prediction_log──────│    Registry    │        │
  │   │ of record)│                             └────────────────┘        │
  │   └───────────┘                                       │               │
  │                                                       ▼               │
  │                                             ┌────────────────┐        │
  │  ┌──────────────┐    REST API calls         │    FastAPI     │        │
  │  │   Streamlit  │◀─────────────────────────▶│   /predict     │        │
  │  │   Dashboard  │                           │   p99 < 50ms   │        │
  │  └──────────────┘                           └────────────────┘        │
  │                                                       │               │
  │  ┌──────────────┐                                     ▼               │
  │  │  PSI Drift   │◀──────────── Nightly APScheduler (02:00)            │
  │  │  Detector    │                                                      │
  │  └──────────────┘                                                      │
  │         │ PSI ≥ 0.2                                                    │
  │         ▼                                                              │
  │  ┌──────────────┐                                                      │
  │  │  Auto Retrain│──────────────────────────── /admin/reload ──────────│
  │  └──────────────┘                                                      │
  └──────────────────────────────────────────────────────────────────────┘
        """,
        language=None,
    )

    st.divider()
    st.subheader("Last Retraining")
    retrain_rows = _cached_retraining_log()
    if retrain_rows:
        last = retrain_rows[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Status", last.get("status", "—"))
        pr_auc = last.get("new_pr_auc")
        c2.metric("PR-AUC", f"{pr_auc:.4f}" if pr_auc else "—")
        triggered = last.get("triggered_at")
        c3.metric("Triggered", str(triggered)[:19] if triggered else "—")
    else:
        st.info("No retraining history yet.")


# ══════════════════════════════════════════════════════════════════════════════
# Page 2 — Live Scoring
# ══════════════════════════════════════════════════════════════════════════════

def page_live_scoring() -> None:
    st.title("Live Scoring")

    with st.form("score_form"):
        st.subheader("Submit a transaction")
        col1, col2 = st.columns(2)
        with col1:
            card_id = st.text_input("Card ID", value="CARD_0001")
            merchant_id = st.text_input("Merchant ID", value="MER_0042")
            amount = st.number_input("Amount ($)", min_value=0.01, value=150.00, step=0.01)
        with col2:
            merchant_category = st.selectbox(
                "Merchant Category",
                ["grocery", "electronics", "travel", "restaurant", "gas_station",
                 "online_retail", "entertainment", "healthcare", "cash_advance", "other"],
            )
            credit_limit = st.number_input("Card Credit Limit ($)", min_value=1.0, value=5000.0, step=100.0)

        submitted = st.form_submit_button("Score Transaction", type="primary")

    if submitted:
        payload = {
            "transaction_id": str(uuid.uuid4()),
            "card_id": card_id,
            "merchant_id": merchant_id,
            "merchant_category": merchant_category,
            "amount": amount,
            "card_credit_limit": credit_limit,
        }
        with st.spinner("Scoring…"):
            result = _api_post("/predict", payload)

        if result:
            st.divider()
            c1, c2, c3, c4 = st.columns(4)
            fraud_score = result.get("fraud_score", 0.0)
            c1.metric("Fraud Score", f"{fraud_score:.4f}")
            c2.metric("Risk Level", _risk_badge(result.get("risk_level", "—")))
            c3.metric("Is Fraud", "Yes ⚠️" if result.get("is_fraud") else "No ✅")
            c4.metric("Latency", f"{result.get('latency_ms', 0):.1f} ms")

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=fraud_score,
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Fraud Probability"},
                gauge={
                    "axis": {"range": [0, 1]},
                    "bar": {"color": "crimson" if fraud_score > 0.7 else "orange" if fraud_score > 0.3 else "green"},
                    "steps": [
                        {"range": [0, 0.3], "color": "rgba(0,200,0,0.15)"},
                        {"range": [0.3, 0.7], "color": "rgba(255,165,0,0.15)"},
                        {"range": [0.7, 1], "color": "rgba(220,0,0,0.15)"},
                    ],
                    "threshold": {"line": {"color": "red", "width": 4}, "thickness": 0.75, "value": 0.5},
                },
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Recent Predictions")
    recent = _cached_recent_predictions(20)
    if recent:
        display = [
            {
                "Time": str(r.get("scored_at", ""))[:19],
                "Card": r.get("card_id", ""),
                "Merchant": r.get("merchant_id", ""),
                "Amount": f"${r.get('amount', 0):.2f}",
                "Score": f"{r.get('fraud_score', 0):.4f}",
                "Risk": r.get("risk_level", ""),
                "Fraud": "Yes" if r.get("is_fraud") else "No",
                "Latency": f"{r.get('latency_ms', 0):.1f}ms",
                "Model": f"v{r.get('model_version', '')}",
            }
            for r in recent
        ]
        st.dataframe(display, use_container_width=True, hide_index=True)
    else:
        st.info("No predictions logged yet. Submit a transaction above to see it here.")


# ══════════════════════════════════════════════════════════════════════════════
# Page 3 — Model Performance
# ══════════════════════════════════════════════════════════════════════════════

def page_model_performance() -> None:
    st.title("Model Performance")

    health = _cached_health()
    model_version = health.get("primary_model_version", "1") if health else "1"
    st.caption(f"Active model: v{model_version}")

    metrics = _cached_mlflow_run_metrics(model_version)

    if metrics:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("PR-AUC", f"{metrics.get('pr_auc', 0):.4f}")
        c2.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.4f}")
        c3.metric("Best F1", f"{metrics.get('best_f1', 0):.4f}")
        c4.metric("F1 @ 0.5", f"{metrics.get('f1_at_0.5', 0):.4f}")

        st.divider()
        st.subheader("Precision / Recall at Best Threshold")
        best_threshold = metrics.get("best_threshold", 0)
        precision_best = metrics.get("precision_at_best", 0)
        recall_best = metrics.get("recall_at_best", 0)
        precision_05 = metrics.get("precision_at_0.5", 0)
        recall_05 = metrics.get("recall_at_0.5", 0)
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name="threshold=0.5",
            x=["Precision", "Recall"],
            y=[precision_05, recall_05],
            marker_color="steelblue",
        ))
        fig.add_trace(go.Bar(
            name=f"best threshold ({best_threshold:.2f})",
            x=["Precision", "Recall"],
            y=[precision_best, recall_best],
            marker_color="crimson",
        ))
        fig.update_layout(barmode="group", height=300, yaxis=dict(range=[0, 1]))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Could not load model metrics from MLflow.")

    st.divider()
    st.subheader("Feature Importance (top 14)")
    importance = _cached_feature_importance(model_version)
    if importance:
        names = [f["feature"] for f in importance[:14]]
        values = [f["importance"] for f in importance[:14]]
        fig = go.Figure(go.Bar(
            x=values[::-1],
            y=names[::-1],
            orientation="h",
            marker_color="steelblue",
        ))
        fig.update_layout(
            xaxis_title="Importance",
            height=450,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Feature importance not available — check MLflow artifacts.")


# ══════════════════════════════════════════════════════════════════════════════
# Page 4 — Drift Monitor
# ══════════════════════════════════════════════════════════════════════════════

def page_drift_monitor() -> None:
    st.title("Drift Monitor")

    col_btn, col_space = st.columns([1, 4])
    with col_btn:
        if st.button("▶ Run Drift Detection Now", type="primary"):
            with st.spinner("Running PSI drift detection…"):
                result = _api_post("/admin/drift/run")
            if result:
                drifted = result.get("drifted_features", [])
                if drifted:
                    st.error(f"Drift detected on: {', '.join(drifted)}")
                else:
                    st.success("No drift detected.")
                st.cache_data.clear()
                st.rerun()

    summaries = _cached_drift_summary()

    if not summaries:
        st.info("No drift detection runs yet. Click 'Run Drift Detection Now' above.")
        return

    latest = summaries[0]
    st.caption(f"Latest run: {str(latest.get('completed_at', ''))[:19]}  |  "
               f"Drifted features: {latest.get('drifted_features', 0)} / {latest.get('total_features', 0)}")

    reports = _cached_drift_reports(latest["run_id"])

    if reports:
        st.subheader("PSI by Feature (latest run)")

        names = [r["feature_name"] for r in reports]
        psi_vals = [r["psi_score"] for r in reports]
        colours = [
            "red" if p >= 0.2 else "orange" if p >= 0.1 else "mediumseagreen"
            for p in psi_vals
        ]

        fig = go.Figure(go.Bar(
            x=psi_vals[::-1],
            y=names[::-1],
            orientation="h",
            marker_color=colours[::-1],
        ))
        fig.add_vline(x=0.1, line_dash="dash", line_color="orange", annotation_text="0.1 warn")
        fig.add_vline(x=0.2, line_dash="dash", line_color="red", annotation_text="0.2 retrain")
        fig.update_layout(
            xaxis_title="PSI Score",
            height=500,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.caption("🟢 < 0.1 no drift   🟡 0.1–0.2 moderate   🔴 ≥ 0.2 significant")

    if len(summaries) > 1:
        st.divider()
        st.subheader("PSI Trend (last 10 runs)")

        run_dates = [str(s.get("completed_at", ""))[:16] for s in summaries[::-1]]
        max_psi_vals = [s.get("max_psi_score", 0) for s in summaries[::-1]]

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=run_dates, y=max_psi_vals,
            mode="lines+markers",
            name="Max PSI",
            line=dict(color="steelblue"),
        ))
        fig2.add_hline(y=0.1, line_dash="dash", line_color="orange")
        fig2.add_hline(y=0.2, line_dash="dash", line_color="red")
        fig2.update_layout(yaxis_title="Max PSI", height=300)
        st.plotly_chart(fig2, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# Page 5 — Retraining History
# ══════════════════════════════════════════════════════════════════════════════

def page_retraining_history() -> None:
    st.title("Retraining History")

    col_btn, col_space = st.columns([1, 4])
    with col_btn:
        if st.button("🔄 Trigger Retraining Now", type="secondary"):
            confirm = st.session_state.get("confirm_retrain", False)
            if not confirm:
                st.session_state.confirm_retrain = True
                st.warning("Click again to confirm — this will retrain the model.")
                st.stop()
            else:
                st.session_state.confirm_retrain = False
                with st.spinner("Triggering retraining… this may take several minutes."):
                    result = _api_post("/admin/retrain")
                if result:
                    st.success(f"Retraining triggered. trigger_run_id={result.get('trigger_run_id')}")
                    st.cache_data.clear()
                    st.rerun()

    rows = _cached_retraining_log()

    if not rows:
        st.info("No retraining runs yet.")
        return

    st.subheader("Retraining Log")
    display = []
    for r in rows:
        prev = r.get("previous_pr_auc")
        new = r.get("new_pr_auc")
        delta = f"+{(new - prev):.4f}" if (new and prev) else "—"
        display.append({
            "Triggered": str(r.get("triggered_at", ""))[:19],
            "Status": r.get("status", ""),
            "New Version": r.get("new_model_version") or "—",
            "Prev PR-AUC": f"{prev:.4f}" if prev else "—",
            "New PR-AUC": f"{new:.4f}" if new else "—",
            "Delta": delta,
            "Completed": str(r.get("completed_at", ""))[:19] if r.get("completed_at") else "—",
        })
    st.dataframe(display, use_container_width=True, hide_index=True)

    completed = [r for r in rows if r.get("status") == "COMPLETED" and r.get("new_pr_auc")]
    if len(completed) > 1:
        st.divider()
        st.subheader("PR-AUC Over Model Versions")
        versions = [r.get("new_model_version", "") for r in completed[::-1]]
        pr_aucs = [r.get("new_pr_auc", 0) for r in completed[::-1]]
        fig = go.Figure(go.Scatter(
            x=versions, y=pr_aucs,
            mode="lines+markers",
            marker=dict(size=8, color="steelblue"),
            line=dict(color="steelblue"),
        ))
        fig.update_layout(
            xaxis_title="Model Version",
            yaxis_title="PR-AUC",
            yaxis=dict(range=[0.8, 1.0]),
            height=300,
        )
        st.plotly_chart(fig, use_container_width=True)


# ── Router ─────────────────────────────────────────────────────────────────

_PAGES = {
    "System Overview": page_overview,
    "Live Scoring": page_live_scoring,
    "Model Performance": page_model_performance,
    "Drift Monitor": page_drift_monitor,
    "Retraining History": page_retraining_history,
}

_PAGES[page]()
