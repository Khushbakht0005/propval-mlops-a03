"""
PropVal Analytics — lightweight file-based model registry helpers
=================================================================
Shared by both Airflow DAGs. Everything lives on disk under PROJECT_ROOT:

    data/                         CSV splits produced by load_data.py
    artifacts/champion/           active model.joblib + metrics.json
    artifacts/archive/v<ver>/     previous champions
    artifacts/candidates/<run>/   challenger models trained by DAG 1
    artifacts/staging/<run>/      intermediate tables passed between tasks
    artifacts/predictions/        batch scoring outputs from DAG 2
    artifacts/batch_stats.json    latest monitoring summary from DAG 2

PROJECT_ROOT defaults to the repository root (the parent of include/), which
inside the Astro containers is /usr/local/airflow.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(
    os.environ.get("PROPVAL_PROJECT_ROOT", Path(__file__).resolve().parents[2])
)
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHAMPION_DIR = ARTIFACTS_DIR / "champion"
ARCHIVE_DIR = ARTIFACTS_DIR / "archive"
CANDIDATES_DIR = ARTIFACTS_DIR / "candidates"
STAGING_DIR = ARTIFACTS_DIR / "staging"
PREDICTIONS_DIR = ARTIFACTS_DIR / "predictions"

CHAMPION_MODEL_PATH = CHAMPION_DIR / "model.joblib"
CHAMPION_METRICS_PATH = CHAMPION_DIR / "metrics.json"
BATCH_STATS_PATH = ARTIFACTS_DIR / "batch_stats.json"

BASELINE_TRAIN_CSV = DATA_DIR / "baseline_train.csv"
NEW_BATCH_CSV = DATA_DIR / "new_batch.csv"
EVAL_HOLDOUT_CSV = DATA_DIR / "eval_holdout.csv"
INCOMING_SCORING_CSV = DATA_DIR / "incoming_scoring.csv"

REQUIRED_METRIC_KEYS = ("model_version", "model_family", "rmse", "mae", "r2")


def safe_run_id(run_id: str) -> str:
    """Make an Airflow run_id safe for file names (no ':' or '+', Windows-friendly)."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", run_id)


def read_json(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, payload: Dict[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(out)  # atomic swap so readers never see a half-written file
    return out


def load_champion_metrics() -> Dict[str, Any]:
    if not CHAMPION_METRICS_PATH.exists():
        raise FileNotFoundError(f"Champion metadata not found: {CHAMPION_METRICS_PATH}")
    metrics = read_json(CHAMPION_METRICS_PATH)
    missing = [k for k in REQUIRED_METRIC_KEYS if k not in metrics]
    if missing:
        raise ValueError(f"Champion metrics.json missing keys: {missing}")
    return metrics


def bump_major_version(version: str) -> str:
    """'1.0.0' -> '2.0.0'. Promotion of a new champion is a major release."""
    major = int(str(version).split(".")[0])
    return f"{major + 1}.0.0"


def archive_current_champion() -> Path:
    """Copy the current champion files into artifacts/archive/v<version>/."""
    metrics = load_champion_metrics()
    target = ARCHIVE_DIR / f"v{metrics['model_version']}"
    target.mkdir(parents=True, exist_ok=True)
    for name in ("model.joblib", "metrics.json"):
        src = CHAMPION_DIR / name
        if src.exists():
            shutil.copy2(src, target / name)
    return target
