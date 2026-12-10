"""
DAG 1 — Automated Retraining and Champion-Challenger Promotion
==============================================================
merge_training_data -> validate_training_data
    -> [train_model_a (RandomForest) || train_model_b (HistGradientBoosting)]
    -> [evaluate_model_a || evaluate_model_b]
    -> select_best_challenger -> decide_promotion (@task.branch)
        -> promote_challenger | keep_current_champion
    -> log_pipeline_summary (NONE_FAILED_MIN_ONE_SUCCESS)

Only small JSON summaries and file paths travel through XCom; DataFrames and
fitted models are always written to disk under artifacts/.
"""

from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path
from datetime import datetime, timedelta, timezone

import pandas as pd

try:
    from airflow.sdk import TriggerRule, dag, get_current_context, task
except ImportError:  # older Airflow 3.0.x keeps TriggerRule here
    from airflow.sdk import dag, get_current_context, task
    from airflow.utils.trigger_rule import TriggerRule

from include.ml import registry
from include.ml.evaluate import evaluate_model
from include.ml.preprocess import FEATURE_COLUMNS, TARGET_COLUMN, validate_dataframe
from include.ml.train import MODEL_FAMILIES, train_model

log = logging.getLogger(__name__)

RANDOM_STATE = 42
MIN_R2 = 0.78          # absolute quality gate for a challenger
MIN_R2_GAIN = 0.005    # required improvement over the current champion


def _run_dir(base: Path) -> Path:
    run_id = get_current_context()["run_id"]
    path = base / registry.safe_run_id(run_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


@dag(
    dag_id="retrain_and_promote_pipeline",
    schedule="@daily",
    start_date=datetime(2026, 12, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "propval-mlops",
        "retries": 2,
        "retry_delay": timedelta(minutes=1),
    },
    tags=["propval", "training", "milestone-1"],
    doc_md=__doc__,
)
def retrain_and_promote_pipeline():

    @task
    def merge_training_data() -> dict:
        """Merge baseline_train.csv + new_batch.csv and persist the raw combined table."""
        baseline = pd.read_csv(registry.BASELINE_TRAIN_CSV)
        new_batch = pd.read_csv(registry.NEW_BATCH_CSV)
        combined = pd.concat([baseline, new_batch], ignore_index=True)

        out_path = _run_dir(registry.STAGING_DIR) / "train_combined_raw.csv"
        combined.to_csv(out_path, index=False)
        log.info(
            "Merged baseline (%d rows) + new_batch (%d rows) -> %d rows at %s",
            len(baseline), len(new_batch), len(combined), out_path,
        )
        return {
            "raw_path": str(out_path),
            "baseline_rows": len(baseline),
            "new_batch_rows": len(new_batch),
            "combined_rows": len(combined),
        }

    @task
    def validate_training_data(merge_info: dict) -> dict:
        """Check all 8 features + MedHouseVal exist, zero nulls, numeric, in range."""
        df = pd.read_csv(merge_info["raw_path"])
        validate_dataframe(df, require_target=True)  # raises ValueError on any issue

        validated_path = _run_dir(registry.STAGING_DIR) / "train_validated.csv"
        df[FEATURE_COLUMNS + [TARGET_COLUMN]].to_csv(validated_path, index=False)
        log.info("Validation passed: %d rows, %d nulls. Saved %s",
                 len(df), int(df.isnull().sum().sum()), validated_path)
        return {
            "train_path": str(validated_path),
            "rows": len(df),
            "target_mean": round(float(df[TARGET_COLUMN].mean()), 4),
        }

    def _train(model_name: str, train_info: dict) -> dict:
        out_path = _run_dir(registry.CANDIDATES_DIR) / f"{model_name}.joblib"
        start = time.perf_counter()
        train_model(
            data_path=train_info["train_path"],
            output_path=out_path,
            model_name=model_name,
            random_state=RANDOM_STATE,
        )
        seconds = round(time.perf_counter() - start, 2)
        log.info("Trained %s in %.2fs -> %s", model_name, seconds, out_path)
        return {
            "model_name": model_name,
            "model_family": MODEL_FAMILIES[model_name],
            "model_path": str(out_path),
            "train_seconds": seconds,
            "train_rows": train_info["rows"],
        }

    @task
    def train_model_a(train_info: dict) -> dict:
        """Model A: RandomForestRegressor pipeline (random_state=42)."""
        return _train("random_forest", train_info)

    @task
    def train_model_b(train_info: dict) -> dict:
        """Model B: HistGradientBoostingRegressor pipeline (random_state=42)."""
        return _train("hist_gb", train_info)

    @task
    def evaluate_candidate(candidate: dict) -> dict:
        """Score a candidate on the fixed eval_holdout.csv; return a lightweight summary."""
        metrics = evaluate_model(
            model_path=candidate["model_path"],
            eval_path=registry.EVAL_HOLDOUT_CSV,
            metrics_path=None,
            model_version="candidate",
            model_family=candidate["model_family"],
            random_state=RANDOM_STATE,
        )
        summary = {
            **candidate,
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            "r2": metrics["r2"],
            "eval_rows": metrics["eval_rows"],
        }
        log.info("Evaluation summary: %s", summary)
        return summary

    @task
    def select_best_challenger(eval_a: dict, eval_b: dict) -> dict:
        """Pick the challenger with the highest held-out R² and attach champion stats."""
        best = max((eval_a, eval_b), key=lambda m: m["r2"])
        champion = registry.load_champion_metrics()
        result = {
            "best": best,
            "candidates": [
                {k: e[k] for k in ("model_family", "rmse", "mae", "r2", "train_seconds")}
                for e in (eval_a, eval_b)
            ],
            "champion_version": champion["model_version"],
            "champion_family": champion["model_family"],
            "champion_r2": float(champion["r2"]),
            "champion_rmse": float(champion["rmse"]),
            "champion_mae": float(champion["mae"]),
            "r2_gain": round(best["r2"] - float(champion["r2"]), 4),
        }
        log.info(
            "Best challenger: %s (R2=%.4f) vs champion v%s %s (R2=%.4f) -> dR2=%+.4f",
            best["model_family"], best["r2"], result["champion_version"],
            result["champion_family"], result["champion_r2"], result["r2_gain"],
        )
        return result

    @task.branch
    def decide_promotion(comparison: dict) -> str:
        """Promote only if R² >= 0.78 AND it beats the champion by >= 0.005."""
        best_r2 = comparison["best"]["r2"]
        gain = comparison["r2_gain"]
        if best_r2 >= MIN_R2 and gain >= MIN_R2_GAIN:
            log.info("Gate PASSED (R2=%.4f >= %.2f, dR2=%+.4f >= %.3f) -> promote",
                     best_r2, MIN_R2, gain, MIN_R2_GAIN)
            return "promote_challenger"
        log.info("Gate FAILED (R2=%.4f, dR2=%+.4f) -> keep current champion", best_r2, gain)
        return "keep_current_champion"

    @task
    def promote_challenger(comparison: dict) -> dict:
        """Archive the old champion, install the winner, write bumped metrics.json."""
        best = comparison["best"]
        old_version = comparison["champion_version"]
        new_version = registry.bump_major_version(old_version)

        archive_path = registry.archive_current_champion()
        log.info("Archived champion v%s to %s", old_version, archive_path)

        registry.CHAMPION_DIR.mkdir(parents=True, exist_ok=True)
        tmp_model = registry.CHAMPION_DIR / "model.joblib.tmp"
        shutil.copy2(best["model_path"], tmp_model)
        tmp_model.replace(registry.CHAMPION_MODEL_PATH)

        now = datetime.now(timezone.utc).isoformat()
        metadata = {
            "model_version": new_version,
            "model_family": best["model_family"],
            "feature_names": FEATURE_COLUMNS,
            "eval_rows": best["eval_rows"],
            "rmse": best["rmse"],
            "mae": best["mae"],
            "r2": best["r2"],
            "random_state": RANDOM_STATE,
            "train_rows": best["train_rows"],
            "trained_at": now,
            "promoted_at": now,
            "promoted_by_run": get_current_context()["run_id"],
            "previous_version": old_version,
            "previous_r2": comparison["champion_r2"],
        }
        registry.write_json(registry.CHAMPION_METRICS_PATH, metadata)
        log.info("Promoted %s as champion v%s (R2 %.4f -> %.4f)",
                 best["model_family"], new_version, comparison["champion_r2"], best["r2"])
        return {"action": "promoted", "new_version": new_version,
                "old_version": old_version, "archive_path": str(archive_path)}

    @task
    def keep_current_champion(comparison: dict) -> dict:
        """Log why promotion was skipped. artifacts/champion/ is left untouched."""
        best = comparison["best"]
        reasons = []
        if best["r2"] < MIN_R2:
            reasons.append(f"best R2 {best['r2']:.4f} < required {MIN_R2}")
        if comparison["r2_gain"] < MIN_R2_GAIN:
            reasons.append(f"dR2 {comparison['r2_gain']:+.4f} < required {MIN_R2_GAIN}")
        log.info("Champion v%s kept. Comparison: champion R2=%.4f | %s R2=%.4f. Reason: %s",
                 comparison["champion_version"], comparison["champion_r2"],
                 best["model_family"], best["r2"], "; ".join(reasons))
        return {"action": "kept", "version": comparison["champion_version"],
                "reason": "; ".join(reasons)}

    @task(trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)
    def log_pipeline_summary(comparison: dict) -> dict:
        """Join task: runs whichever branch was taken."""
        champion = registry.load_champion_metrics()
        lines = [
            "=" * 72,
            "PropVal retrain_and_promote_pipeline summary",
            f"{'Model':<32}{'RMSE':>10}{'MAE':>10}{'R2':>10}",
            f"{'Champion v' + comparison['champion_version'] + ' (' + comparison['champion_family'] + ')':<32}"
            f"{comparison['champion_rmse']:>10.4f}{comparison['champion_mae']:>10.4f}"
            f"{comparison['champion_r2']:>10.4f}",
        ]
        for c in comparison["candidates"]:
            lines.append(f"{c['model_family']:<32}{c['rmse']:>10.4f}{c['mae']:>10.4f}{c['r2']:>10.4f}")
        lines += [
            f"Active champion after run: v{champion['model_version']} ({champion['model_family']}, "
            f"R2={champion['r2']})",
            "=" * 72,
        ]
        for line in lines:
            log.info(line)
        return {
            "active_version": champion["model_version"],
            "active_family": champion["model_family"],
            "active_r2": champion["r2"],
        }

    merged = merge_training_data()
    validated = validate_training_data(merged)

    eval_a = evaluate_candidate.override(task_id="evaluate_model_a")(train_model_a(validated))
    eval_b = evaluate_candidate.override(task_id="evaluate_model_b")(train_model_b(validated))

    comparison = select_best_challenger(eval_a, eval_b)
    decision = decide_promotion(comparison)
    promoted = promote_challenger(comparison)
    kept = keep_current_champion(comparison)
    decision >> [promoted, kept]

    summary = log_pipeline_summary(comparison)
    [promoted, kept] >> summary


retrain_and_promote_pipeline()
