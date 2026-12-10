"""
PropVal Analytics — FastAPI inference service
=============================================
Run locally:
    uvicorn app.main:app --host 0.0.0.0 --port 8000

Endpoints: GET /health, POST /predict, POST /predict/batch, GET /model/info,
GET /stats, POST /model/reload. Swagger UI at /docs.

INFERENCE_MODE=local      -> predict with the in-memory champion (model.joblib)
INFERENCE_MODE=sagemaker  -> forward to the SageMaker Serverless endpoint
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException

from app.config import Settings
from app.schemas import (
    FEATURE_NAMES,
    BatchPredictRequest,
    BatchPredictResponse,
    BatchSummary,
    EvalMetrics,
    HealthResponse,
    HousingFeatures,
    ModelInfoResponse,
    PredictResponse,
    ReloadResponse,
    ServingStats,
    StatsResponse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
log = logging.getLogger("propval.api")


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------------------------------- #
# Model state
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LoadedModel:
    model: Any
    metadata: Dict[str, Any]
    loaded_at: str

    @property
    def version(self) -> str:
        return str(self.metadata.get("model_version", "unknown"))


def load_champion(model_path: Path, metadata_path: Path) -> LoadedModel:
    """Load model.joblib + metrics.json from disk; raise a clear error if missing."""
    for path in (model_path, metadata_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Required champion artifact not found: '{path}'. "
                "Run the starter pipeline / Airflow retraining DAG first."
            )
    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    # Warm-up: the first predict() of tree ensembles pays a one-off thread-pool /
    # import cost. Pay it at load time so the first user request is not slow.
    warmup = pd.DataFrame([[3.0, 30.0, 5.0, 1.0, 1000.0, 3.0, 36.0, -119.0]], columns=FEATURE_NAMES)
    model.predict(warmup)
    return LoadedModel(model=model, metadata=metadata, loaded_at=_utcnow())


class AppState:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.champion: Optional[LoadedModel] = None
        self.reload_lock = threading.Lock()
        self.session_id = uuid.uuid4().hex
        self.started_at = _utcnow()
        self.sagemaker_client = None
        self.log_lock = threading.Lock()


state: Optional[AppState] = None


def get_state() -> AppState:
    if state is None or state.champion is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return state


# --------------------------------------------------------------------------- #
# Lifespan: load once at startup, fail fast if artifacts are missing
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(app: FastAPI):
    global state
    settings = Settings.from_env()
    state = AppState(settings)
    try:
        state.champion = load_champion(settings.model_path, settings.metadata_path)
    except Exception as exc:
        log.error("STARTUP FAILED - could not load champion model: %s", exc)
        raise RuntimeError(f"Cannot start PropVal API: {exc}") from exc

    if settings.inference_mode == "sagemaker":
        if not settings.sagemaker_endpoint_name or not settings.aws_region:
            msg = "INFERENCE_MODE=sagemaker requires SAGEMAKER_ENDPOINT_NAME and AWS_REGION"
            log.error("STARTUP FAILED - %s", msg)
            raise RuntimeError(msg)
        import boto3  # imported lazily: local mode never needs AWS

        state.sagemaker_client = boto3.client("sagemaker-runtime", region_name=settings.aws_region)

    log.info(
        "Champion v%s (%s) loaded from %s | inference_mode=%s",
        state.champion.version,
        state.champion.metadata.get("model_family"),
        settings.model_path,
        settings.inference_mode,
    )
    yield
    log.info("PropVal API shutting down.")


app = FastAPI(
    title="PropVal Analytics — Housing Valuation API",
    version="1.0.0",
    description="Serves the Airflow-promoted champion model for California median house values "
    "(target in units of $100,000).",
    lifespan=lifespan,
)


# --------------------------------------------------------------------------- #
# Inference helpers
# --------------------------------------------------------------------------- #
def _predict_local(champion: LoadedModel, records: List[HousingFeatures]) -> List[float]:
    frame = pd.DataFrame([r.as_row() for r in records], columns=FEATURE_NAMES)
    return [round(float(p), 4) for p in champion.model.predict(frame)]


def _predict_sagemaker(st: AppState, records: List[HousingFeatures]) -> tuple[List[float], str]:
    body = json.dumps({"instances": [r.model_dump() for r in records]})
    try:
        response = st.sagemaker_client.invoke_endpoint(
            EndpointName=st.settings.sagemaker_endpoint_name,
            ContentType="application/json",
            Accept="application/json",
            Body=body,
        )
        payload = json.loads(response["Body"].read())
    except Exception as exc:  # botocore errors, timeouts, bad JSON
        log.error("SageMaker invocation failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"SageMaker endpoint error: {exc}") from exc
    preds = [round(float(p), 4) for p in payload["predictions"]]
    version = str(payload.get("model_version", st.champion.version))
    return preds, version


def _run_inference(st: AppState, records: List[HousingFeatures]) -> tuple[List[float], str, str]:
    """Return (predictions, model_version, inference_source)."""
    if st.settings.inference_mode == "sagemaker":
        preds, version = _predict_sagemaker(st, records)
        return preds, version, "sagemaker"
    champion = st.champion  # snapshot: a concurrent reload cannot swap mid-request
    return _predict_local(champion, records), champion.version, "local"


def _append_audit_log(st: AppState, entry: Dict[str, Any]) -> None:
    """Background task: append one JSON line to the prediction audit log."""
    path = st.settings.prediction_log_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with st.log_lock, path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def _read_session_log(st: AppState) -> List[Dict[str, Any]]:
    path = st.settings.prediction_log_path
    if not path.exists():
        return []
    entries = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("session_id") == st.session_id:
                entries.append(entry)
    return entries


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@app.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    loaded = state is not None and state.champion is not None
    return HealthResponse(
        status="ok",
        model_loaded=loaded,
        model_version=state.champion.version if loaded else None,
    )


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
def predict(record: HousingFeatures, background_tasks: BackgroundTasks) -> PredictResponse:
    st = get_state()
    start = time.perf_counter()
    preds, version, source = _run_inference(st, [record])
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    background_tasks.add_task(
        _append_audit_log,
        st,
        {
            "timestamp": _utcnow(),
            "session_id": st.session_id,
            "endpoint": "/predict",
            "model_version": version,
            "inference_source": source,
            "latency_ms": latency_ms,
            "predicted_value": preds[0],
            "n_predictions": 1,
        },
    )
    return PredictResponse(
        predicted_median_value=preds[0],
        model_version=version,
        latency_ms=latency_ms,
        inference_source=source,
    )


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["inference"])
def predict_batch(request: BatchPredictRequest, background_tasks: BackgroundTasks) -> BatchPredictResponse:
    st = get_state()
    start = time.perf_counter()
    preds, version, source = _run_inference(st, request.records)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    summary = BatchSummary(
        count=len(preds),
        mean=round(sum(preds) / len(preds), 4),
        min=min(preds),
        max=max(preds),
    )
    background_tasks.add_task(
        _append_audit_log,
        st,
        {
            "timestamp": _utcnow(),
            "session_id": st.session_id,
            "endpoint": "/predict/batch",
            "model_version": version,
            "inference_source": source,
            "latency_ms": latency_ms,
            "batch_size": len(preds),
            "n_predictions": len(preds),
        },
    )
    return BatchPredictResponse(
        predictions=preds,
        summary=summary,
        model_version=version,
        latency_ms=latency_ms,
        inference_source=source,
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["model"])
def model_info() -> ModelInfoResponse:
    st = get_state()
    meta = st.champion.metadata
    return ModelInfoResponse(
        model_version=st.champion.version,
        model_family=str(meta.get("model_family", "unknown")),
        feature_names=list(meta.get("feature_names", FEATURE_NAMES)),
        metrics=EvalMetrics(rmse=meta["rmse"], mae=meta["mae"], r2=meta["r2"]),
        promoted_at=meta.get("promoted_at") or meta.get("trained_at"),
        trained_at=meta.get("trained_at"),
        inference_mode=st.settings.inference_mode,
        loaded_at=st.champion.loaded_at,
    )


@app.get("/stats", response_model=StatsResponse, tags=["monitoring"])
def stats() -> StatsResponse:
    st = get_state()
    entries = _read_session_log(st)
    latencies = [float(e["latency_ms"]) for e in entries if "latency_ms" in e]
    serving = ServingStats(
        server_started_at=st.started_at,
        total_requests=len(entries),
        total_predictions=sum(int(e.get("n_predictions", 1)) for e in entries),
        mean_latency_ms=round(sum(latencies) / len(latencies), 2) if latencies else None,
    )

    batch_stats = None
    if st.settings.batch_stats_path.exists():
        try:
            batch_stats = json.loads(st.settings.batch_stats_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            log.warning("batch_stats.json is not valid JSON; ignoring.")
    return StatsResponse(serving=serving, batch_scoring=batch_stats)


@app.post("/model/reload", response_model=ReloadResponse, tags=["model"])
def reload_model() -> ReloadResponse:
    st = get_state()
    with st.reload_lock:
        previous = st.champion.version
        try:
            new_champion = load_champion(st.settings.model_path, st.settings.metadata_path)
        except Exception as exc:
            log.error("Reload failed, keeping v%s in memory: %s", previous, exc)
            raise HTTPException(status_code=500, detail=f"Reload failed: {exc}") from exc
        st.champion = new_champion  # atomic reference swap
    log.info("Model reloaded: v%s -> v%s", previous, new_champion.version)
    return ReloadResponse(
        status="reloaded",
        previous_model_version=previous,
        new_model_version=new_champion.version,
        model_family=str(new_champion.metadata.get("model_family", "unknown")),
        reloaded_at=new_champion.loaded_at,
    )


if __name__ == "__main__":  # convenience: python -m app.main
    import uvicorn

    cfg = Settings.from_env()
    uvicorn.run("app.main:app", host=cfg.api_host, port=cfg.api_port)
