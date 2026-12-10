"""Environment-driven settings for the FastAPI service (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:  # optional: load a local .env file when present (never committed)
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


@dataclass(frozen=True)
class Settings:
    model_path: Path
    metadata_path: Path
    batch_stats_path: Path
    prediction_log_path: Path
    api_host: str
    api_port: int
    inference_mode: str
    sagemaker_endpoint_name: str | None
    aws_region: str | None

    @classmethod
    def from_env(cls) -> "Settings":
        mode = os.getenv("INFERENCE_MODE", "local").strip().lower()
        if mode not in {"local", "sagemaker"}:
            raise ValueError(f"INFERENCE_MODE must be 'local' or 'sagemaker', got '{mode}'")
        return cls(
            model_path=Path(os.getenv("MODEL_PATH", "artifacts/champion/model.joblib")),
            metadata_path=Path(os.getenv("METADATA_PATH", "artifacts/champion/metrics.json")),
            batch_stats_path=Path(os.getenv("BATCH_STATS_PATH", "artifacts/batch_stats.json")),
            prediction_log_path=Path(
                os.getenv("PREDICTION_LOG_PATH", "artifacts/prediction_log.jsonl")
            ),
            api_host=os.getenv("API_HOST", "0.0.0.0"),
            api_port=int(os.getenv("API_PORT", "8000")),
            inference_mode=mode,
            sagemaker_endpoint_name=os.getenv("SAGEMAKER_ENDPOINT_NAME") or None,
            aws_region=os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or None,
        )
