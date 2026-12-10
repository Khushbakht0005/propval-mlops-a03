"""
PropVal Analytics — SageMaker AI training + inference script
============================================================
Used as the `entry_point` of a SageMaker scikit-learn estimator
(see aws/sagemaker_deploy.py). Self-contained: no imports from include/.

Training (runs inside the managed Training Job container):
    channels:  train -> baseline_train.csv + new_batch.csv
               eval  -> eval_holdout.csv
    output:    $SM_MODEL_DIR/model.joblib + metrics.json  -> model.tar.gz in S3

Inference (runs inside the Serverless Inference endpoint):
    model_fn / input_fn / predict_fn / output_fn
    request : {"instances": [{8 features}, ...]}  or one record dict  or a list
    response: {"predictions": [...], "model_version": "...", "model_family": "..."}
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]
TARGET_COLUMN = "MedHouseVal"
JSON_CONTENT_TYPES = ("application/json", "application/x-json")


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def build_pipeline(args: argparse.Namespace) -> Pipeline:
    if args.model_name == "hist_gb":
        estimator = HistGradientBoostingRegressor(
            max_iter=args.max_iter,
            learning_rate=args.learning_rate,
            max_leaf_nodes=args.max_leaf_nodes,
            min_samples_leaf=args.min_samples_leaf,
            l2_regularization=args.l2_regularization,
            random_state=args.random_state,
        )
    elif args.model_name == "random_forest":
        estimator = RandomForestRegressor(
            n_estimators=args.n_estimators,
            min_samples_leaf=2,
            max_features=0.5,
            random_state=args.random_state,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unsupported model_name: {args.model_name}")
    return Pipeline([
        ("preprocessor", Pipeline([("imputer", SimpleImputer(strategy="median")),
                                   ("scaler", StandardScaler())])),
        ("model", estimator),
    ])


def read_channel(channel_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(channel_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(f"No CSV files in channel directory {channel_dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    missing = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing} in {channel_dir}")
    if df[FEATURE_COLUMNS + [TARGET_COLUMN]].isnull().any().any():
        raise ValueError(f"Null values found in {channel_dir}")
    print(f"Loaded {len(df):,} rows from {[os.path.basename(f) for f in files]}")
    return df


def train(args: argparse.Namespace) -> None:
    train_df = read_channel(args.train)
    eval_df = read_channel(args.eval)

    pipeline = build_pipeline(args)
    start = time.perf_counter()
    pipeline.fit(train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN])
    train_seconds = time.perf_counter() - start

    preds = pipeline.predict(eval_df[FEATURE_COLUMNS])
    y = eval_df[TARGET_COLUMN]
    metrics = {
        "model_version": args.model_version,
        "model_family": type(pipeline.named_steps["model"]).__name__,
        "feature_names": FEATURE_COLUMNS,
        "train_rows": int(len(train_df)),
        "eval_rows": int(len(eval_df)),
        "rmse": round(float(np.sqrt(mean_squared_error(y, preds))), 4),
        "mae": round(float(mean_absolute_error(y, preds)), 4),
        "r2": round(float(r2_score(y, preds)), 4),
        "random_state": args.random_state,
        "train_seconds": round(train_seconds, 2),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "trained_on": "sagemaker-training-job",
    }
    # SageMaker parses these lines into training-job metrics in the console.
    print(f"eval_rmse={metrics['rmse']}; eval_mae={metrics['mae']}; eval_r2={metrics['r2']};")

    os.makedirs(args.model_dir, exist_ok=True)
    joblib.dump(pipeline, os.path.join(args.model_dir, "model.joblib"))
    with open(os.path.join(args.model_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    print(json.dumps(metrics, indent=2))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    # hyper-parameters (passed by the estimator)
    p.add_argument("--model-name", default="hist_gb", choices=["hist_gb", "random_forest"])
    p.add_argument("--model-version", default="2.0.0")
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--max-iter", type=int, default=500)
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--max-leaf-nodes", type=int, default=63)
    p.add_argument("--min-samples-leaf", type=int, default=20)
    p.add_argument("--l2-regularization", type=float, default=1.0)
    p.add_argument("--n-estimators", type=int, default=200)
    # SageMaker environment
    p.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "model"))
    p.add_argument("--train", default=os.environ.get("SM_CHANNEL_TRAIN", "data/train"))
    p.add_argument("--eval", default=os.environ.get("SM_CHANNEL_EVAL", "data/eval"))
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Inference handlers (SageMaker scikit-learn serving container)
# --------------------------------------------------------------------------- #
def model_fn(model_dir: str) -> dict:
    model = joblib.load(os.path.join(model_dir, "model.joblib"))
    metadata = {}
    meta_path = os.path.join(model_dir, "metrics.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as fh:
            metadata = json.load(fh)
    return {"model": model, "metadata": metadata}


def input_fn(request_body, request_content_type: str) -> pd.DataFrame:
    content_type = (request_content_type or "").split(";")[0].strip().lower()
    if isinstance(request_body, (bytes, bytearray)):
        request_body = request_body.decode("utf-8")

    if content_type in JSON_CONTENT_TYPES:
        payload = json.loads(request_body)
        if isinstance(payload, dict) and "instances" in payload:
            records = payload["instances"]
        elif isinstance(payload, dict) and "records" in payload:
            records = payload["records"]
        elif isinstance(payload, dict):
            records = [payload]
        else:
            records = payload
        df = pd.DataFrame(records)
        missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing feature keys: {missing}")
        return df[FEATURE_COLUMNS].astype(float)

    if content_type == "text/csv":
        rows = [list(map(float, line.split(","))) for line in request_body.strip().splitlines()]
        return pd.DataFrame(rows, columns=FEATURE_COLUMNS)

    raise ValueError(f"Unsupported content type: {request_content_type}")


def predict_fn(input_data: pd.DataFrame, model_bundle: dict) -> dict:
    preds = model_bundle["model"].predict(input_data)
    meta = model_bundle["metadata"]
    return {
        "predictions": [round(float(p), 4) for p in preds],
        "model_version": meta.get("model_version", "unknown"),
        "model_family": meta.get("model_family", "unknown"),
    }


def output_fn(prediction: dict, accept: str):
    return json.dumps(prediction), "application/json"


if __name__ == "__main__":
    train(parse_args())
