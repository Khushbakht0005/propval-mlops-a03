"""
DAG 2 — Scheduled Batch Inference and Monitoring Summary
========================================================
check_inputs_and_model -> run_batch_inference
    -> [save_batch_predictions || compute_monitoring_stats]   (fan-out)

Runs every six hours, independent of the daily retraining DAG. The monitoring
summary it writes (artifacts/batch_stats.json) is served by FastAPI GET /stats.

Failure demo: rename data/incoming_scoring.csv, trigger the DAG and watch
check_inputs_and_model fail, retry twice (30 s apart) and go red. Restore the
file and trigger again (or "Clear" the failed task) for a clean recovery run.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import joblib
import pandas as pd
from airflow.sdk import dag, get_current_context, task

from include.ml import registry
from include.ml.preprocess import FEATURE_COLUMNS, validate_dataframe

log = logging.getLogger(__name__)

EXTREME_LOW = 0.5    # predictions below $50k
EXTREME_HIGH = 5.0   # predictions above $500k


@dag(
    dag_id="batch_scoring_pipeline",
    schedule="0 */6 * * *",
    start_date=datetime(2026, 12, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "propval-mlops",
        "retries": 2,
        "retry_delay": timedelta(seconds=30),
    },
    tags=["propval", "inference", "milestone-1"],
    doc_md=__doc__,
)
def batch_scoring_pipeline():

    @task
    def check_inputs_and_model() -> dict:
        """Pre-flight guard: model, metadata and scoring CSV exist and match schema."""
        missing = [
            str(p)
            for p in (
                registry.CHAMPION_MODEL_PATH,
                registry.CHAMPION_METRICS_PATH,
                registry.INCOMING_SCORING_CSV,
            )
            if not p.exists()
        ]
        if missing:
            raise FileNotFoundError(f"Pre-flight check failed, missing files: {missing}")

        metrics = registry.load_champion_metrics()  # validates required keys
        feature_names = metrics.get("feature_names", FEATURE_COLUMNS)
        if list(feature_names) != FEATURE_COLUMNS:
            raise ValueError(f"Champion feature_names {feature_names} != {FEATURE_COLUMNS}")

        df = pd.read_csv(registry.INCOMING_SCORING_CSV)
        validate_dataframe(df, require_target=False)  # columns, nulls, dtypes, ranges

        log.info("Pre-flight OK: champion v%s (%s), %d scoring rows",
                 metrics["model_version"], metrics["model_family"], len(df))
        return {"model_version": metrics["model_version"],
                "model_family": metrics["model_family"],
                "input_rows": len(df)}

    @task
    def run_batch_inference(preflight: dict) -> dict:
        """Load the active champion and score every row of incoming_scoring.csv."""
        model = joblib.load(registry.CHAMPION_MODEL_PATH)
        df = pd.read_csv(registry.INCOMING_SCORING_CSV)
        preds = model.predict(df[FEATURE_COLUMNS])

        scored = df[FEATURE_COLUMNS].copy()
        scored["predicted_median_value"] = preds.round(4)

        run_id = get_current_context()["run_id"]
        staging = registry.STAGING_DIR / registry.safe_run_id(run_id)
        staging.mkdir(parents=True, exist_ok=True)
        raw_path = staging / "batch_predictions_raw.csv"
        scored.to_csv(raw_path, index=False)

        log.info("Scored %d rows with champion v%s -> %s",
                 len(scored), preflight["model_version"], raw_path)
        return {"raw_path": str(raw_path), "rows": len(scored),
                "model_version": preflight["model_version"],
                "model_family": preflight["model_family"],
                "run_id": run_id}

    @task
    def save_batch_predictions(inference: dict) -> str:
        """Write timestamped predictions to artifacts/predictions/batch_<run_id>.csv."""
        df = pd.read_csv(inference["raw_path"])
        df["model_version"] = inference["model_version"]
        df["scored_at"] = datetime.now(timezone.utc).isoformat()

        registry.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        out = registry.PREDICTIONS_DIR / f"batch_{registry.safe_run_id(inference['run_id'])}.csv"
        df.to_csv(out, index=False)
        log.info("Saved %d predictions to %s", len(df), out)
        return str(out)

    @task
    def compute_monitoring_stats(inference: dict) -> dict:
        """Summarise the batch and write artifacts/batch_stats.json for the API."""
        preds = pd.read_csv(inference["raw_path"])["predicted_median_value"]
        stats = {
            "record_count": int(preds.count()),
            "mean_prediction": round(float(preds.mean()), 4),
            "min_prediction": round(float(preds.min()), 4),
            "max_prediction": round(float(preds.max()), 4),
            "extreme_prediction_count": int(((preds < EXTREME_LOW) | (preds > EXTREME_HIGH)).sum()),
            "model_version": inference["model_version"],
            "model_family": inference["model_family"],
            "run_id": inference["run_id"],
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
        registry.write_json(registry.BATCH_STATS_PATH, stats)
        log.info("Monitoring stats written to %s: %s", registry.BATCH_STATS_PATH, stats)
        return stats

    inference = run_batch_inference(check_inputs_and_model())
    save_batch_predictions(inference)
    compute_monitoring_stats(inference)


batch_scoring_pipeline()
