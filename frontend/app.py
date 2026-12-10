"""
PropVal Analytics — slim Streamlit front-end card
=================================================
Talks to the FastAPI backend over HTTP only (API_BASE_URL). It never imports
joblib and never reads model files.

    streamlit run frontend/app.py --server.port 8501
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = httpx.Timeout(30.0)

# Defaults = first row of the California Housing dataset.
DEFAULTS = {
    "MedInc": 8.3252,
    "HouseAge": 41.0,
    "AveRooms": 6.9841,
    "AveBedrms": 1.0238,
    "Population": 322.0,
    "AveOccup": 2.5556,
    "Latitude": 37.88,
    "Longitude": -122.23,
}
HELP = {
    "MedInc": "Median income in tens of thousands of USD (must be > 0)",
    "HouseAge": "Median house age in years (>= 0)",
    "AveRooms": "Average rooms per household (> 0)",
    "AveBedrms": "Average bedrooms per household (> 0)",
    "Population": "Block group population (> 0)",
    "AveOccup": "Average household members (> 0)",
    "Latitude": "California latitude, 32.0 – 42.5",
    "Longitude": "California longitude, -125.0 – -114.0",
}


def call_api(method: str, path: str, **kwargs):
    """Return (status_code, json_or_text) or (None, error message) on connection errors."""
    try:
        resp = httpx.request(method, f"{API_BASE_URL}{path}", timeout=TIMEOUT, **kwargs)
    except httpx.HTTPError as exc:
        return None, f"Cannot reach API at {API_BASE_URL}: {exc}"
    try:
        return resp.status_code, resp.json()
    except ValueError:
        return resp.status_code, resp.text


def render_validation_errors(body) -> None:
    st.error("HTTP 422 — the API rejected the input:")
    for err in body.get("detail", []) if isinstance(body, dict) else []:
        field = ".".join(str(p) for p in err.get("loc", [])[1:]) or "body"
        st.markdown(f"- **{field}**: {err.get('msg')} (got `{err.get('input')}`)")


st.set_page_config(page_title="PropVal Valuation Card", page_icon="🏠", layout="centered")
st.title("PropVal — Housing Valuation Card")
st.caption(f"Backend: `{API_BASE_URL}`")

status, health = call_api("GET", "/health")
if status == 200:
    st.success(f"API online · champion v{health.get('model_version')} loaded")
else:
    st.error(health if status is None else f"/health returned {status}: {health}")

# ----------------------------------------------------------------- Predict
st.subheader("1 · Predict a property")
with st.form("predict_form"):
    cols = st.columns(2)
    values = {}
    for i, (name, default) in enumerate(DEFAULTS.items()):
        # No min/max here on purpose: invalid values are sent to FastAPI so the
        # Pydantic 422 handling can be demonstrated.
        values[name] = cols[i % 2].number_input(
            name, value=float(default), step=0.1, format="%.4f", help=HELP[name]
        )
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    code, body = call_api("POST", "/predict", json=values)
    if code == 200:
        value = body["predicted_median_value"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted median value", f"${value * 100_000:,.0f}", f"{value:.4f} ×$100k",
                  delta_color="off")
        m2.metric("Model version", body["model_version"])
        m3.metric("Latency (ms)", body["latency_ms"])
        st.caption(f"inference_source: `{body['inference_source']}`")
    elif code == 422:
        render_validation_errors(body)
    else:
        st.error(f"Request failed ({code}): {body}")

# ----------------------------------------------------------------- Stats card
st.subheader("2 · Model & Batch Stats")
if st.button("Refresh stats"):
    st.rerun()

info_code, info = call_api("GET", "/model/info")
stats_code, stats = call_api("GET", "/stats")

left, right = st.columns(2)
with left:
    st.markdown("**Active champion** (`GET /model/info`)")
    if info_code == 200:
        st.markdown(
            f"- Version: **{info['model_version']}**\n"
            f"- Family: {info['model_family']}\n"
            f"- RMSE: {info['metrics']['rmse']} · MAE: {info['metrics']['mae']} · "
            f"R²: **{info['metrics']['r2']}**\n"
            f"- Promoted at: {info['promoted_at']}\n"
            f"- Inference mode: `{info['inference_mode']}`"
        )
    else:
        st.warning(f"/model/info unavailable: {info}")

with right:
    st.markdown("**Live serving** (`GET /stats`)")
    if stats_code == 200:
        serving = stats["serving"]
        st.metric("Predictions served", serving["total_predictions"])
        st.metric("Requests", serving["total_requests"])
        st.metric("Mean latency (ms)", serving["mean_latency_ms"] if serving["mean_latency_ms"] is not None else "—")
    else:
        st.warning(f"/stats unavailable: {stats}")

st.markdown("**Latest Airflow batch scoring** (`artifacts/batch_stats.json`)")
batch = stats.get("batch_scoring") if stats_code == 200 else None
if batch:
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Records", batch["record_count"])
    b2.metric("Mean pred", batch["mean_prediction"])
    b3.metric("Min / Max", f"{batch['min_prediction']} / {batch['max_prediction']}")
    b4.metric("Extreme preds", batch["extreme_prediction_count"])
    st.caption(f"model v{batch['model_version']} · generated_at {batch['generated_at']}")
else:
    st.info("No batch_stats.json yet — trigger the batch_scoring_pipeline DAG in Airflow.")

# ----------------------------------------------------------------- Reload
st.subheader("3 · Reload champion model")
if st.button("Reload Champion Model"):
    code, body = call_api("POST", "/model/reload")
    if code == 200:
        st.success(
            f"Reloaded: v{body['previous_model_version']} → v{body['new_model_version']} "
            f"({body['model_family']}) at {body['reloaded_at']}"
        )
    else:
        st.error(f"Reload failed ({code}): {body}")
