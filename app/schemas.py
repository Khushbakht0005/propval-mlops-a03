"""Pydantic v2 request/response models for the PropVal API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

FEATURE_NAMES: List[str] = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

_EXAMPLE = {
    "MedInc": 8.3252,
    "HouseAge": 41.0,
    "AveRooms": 6.9841,
    "AveBedrms": 1.0238,
    "Population": 322.0,
    "AveOccup": 2.5556,
    "Latitude": 37.88,
    "Longitude": -122.23,
}


class HousingFeatures(BaseModel):
    """One California census block group. Missing or out-of-range fields -> HTTP 422."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [_EXAMPLE]})

    MedInc: float = Field(..., gt=0, le=20, description="Median income (tens of thousands USD)")
    HouseAge: float = Field(..., ge=0, le=100, description="Median house age (years)")
    AveRooms: float = Field(..., gt=0, le=200, description="Average rooms per household")
    AveBedrms: float = Field(..., gt=0, le=100, description="Average bedrooms per household")
    Population: float = Field(..., gt=0, le=50_000, description="Block group population")
    AveOccup: float = Field(..., gt=0, le=2_000, description="Average household members")
    Latitude: float = Field(..., ge=32.0, le=42.5, description="Latitude (California range)")
    Longitude: float = Field(..., ge=-125.0, le=-114.0, description="Longitude (California range)")

    def as_row(self) -> List[float]:
        return [getattr(self, name) for name in FEATURE_NAMES]


class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: List[HousingFeatures] = Field(..., min_length=1, max_length=50)


InferenceSource = Literal["local", "sagemaker"]


class PredictResponse(BaseModel):
    predicted_median_value: float
    model_version: str
    latency_ms: float
    inference_source: InferenceSource


class BatchSummary(BaseModel):
    count: int
    mean: float
    min: float
    max: float


class BatchPredictResponse(BaseModel):
    predictions: List[float]
    summary: BatchSummary
    model_version: str
    latency_ms: float
    inference_source: InferenceSource


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str]


class EvalMetrics(BaseModel):
    rmse: float
    mae: float
    r2: float


class ModelInfoResponse(BaseModel):
    model_version: str
    model_family: str
    feature_names: List[str]
    metrics: EvalMetrics
    promoted_at: Optional[str]
    trained_at: Optional[str]
    inference_mode: str
    loaded_at: str


class ServingStats(BaseModel):
    server_started_at: str
    total_requests: int
    total_predictions: int
    mean_latency_ms: Optional[float]
    source: str = "prediction_log.jsonl"


class StatsResponse(BaseModel):
    serving: ServingStats
    batch_scoring: Optional[Dict[str, Any]]


class ReloadResponse(BaseModel):
    status: str
    previous_model_version: Optional[str]
    new_model_version: str
    model_family: str
    reloaded_at: str
