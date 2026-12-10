# MLOps Assignment 03: End-to-End ML Pipeline Orchestration, Local Serving, and AWS Deployment

**Name:** `<your name>`  **Roll No:** `<roll number>`  **Section:** `<section>`
**GitHub repository:** `https://github.com/<your-user>/propval-mlops-a03`

> Fill every `⟨…⟩` with your own results, and paste the screenshots from `docs/RUNBOOK.md` where you see `[SCREENSHOT …]`. Delete this note, then export the file as `MLOps_A03_<RollNumber>.pdf`.

---

## Prerequisites (ungraded)

[SCREENSHOT 0a — terminal: `load_data.py`, `train.py`, `evaluate.py` with Ridge metrics]

[SCREENSHOT 0b — Airflow UI at localhost:8080, both DAGs listed, no import errors]

---

## Milestone 1: Workflow Orchestration with Airflow and Astro

### Task 1: Retraining and champion-challenger promotion DAG

`retrain_and_promote_pipeline` runs `@daily` with `catchup=False` and `retries=2`. Its flow is:

1. `merge_training_data` merges baseline and new_batch.
2. `validate_training_data` checks the schema, nulls and ranges.
3. RandomForest and HistGradientBoosting train in parallel.
4. Both are evaluated on `eval_holdout`.
5. `select_best_challenger` picks the better one.
6. `decide_promotion` (`@task.branch`) routes to `promote_challenger` or `keep_current_champion`.
7. `log_pipeline_summary` runs with `NONE_FAILED_MIN_ONE_SUCCESS`.

XComs carry only file paths and metric dictionaries.

**Table 1: Model Candidate Evaluation and Promotion Benchmark**

| Model | RMSE | MAE | R² | Promotion Decision |
|---|---|---|---|---|
| Champion v1.0 (Ridge Baseline) | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ | Baseline Champion |
| Model A (RandomForestRegressor) | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ | ⟨Not selected / Promoted⟩ |
| Model B (HistGradientBoostingRegressor) | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ | ⟨Promoted → v2.0.0 / Not selected⟩ |

Promotion gate: R² ≥ 0.78 **and** ΔR² ≥ 0.005 over the current champion. Observed ΔR² = ⟨ ⟩.

[SCREENSHOT 1a — DAG 1 Graph view: parallel training, branch routing, join task]

[SCREENSHOT 1b — DAG 1 Grid/Run view]

[SCREENSHOT 1b-xcom — XCom values (`select_best_challenger` / `evaluate_model_*`)]

### Task 2: Scheduled batch scoring and monitoring DAG, with failure recovery

`batch_scoring_pipeline` runs on the cron `0 */6 * * *` with `retries=2`. Its flow is:

1. `check_inputs_and_model`
2. `run_batch_inference`
3. A fan-out to `save_batch_predictions` and `compute_monitoring_stats`, which writes `batch_stats.json`.

[SCREENSHOT 1c — DAG 2 Graph view (fan-out)]

**Failure demo:** `data/incoming_scoring.csv` was renamed, so `check_inputs_and_model` raised `FileNotFoundError` and failed after ⟨3⟩ attempts. After the file was restored, the recovery run succeeded.

[SCREENSHOT 1d-1 — failure log with retry attempts]

[SCREENSHOT 1d-2 — failed run followed by successful recovery run]

---

## Milestone 2: FastAPI Local Serving and Slim Frontend

### Task 3: FastAPI inference service

The service has these properties:

- The model is loaded through `lifespan` and fails fast if artifacts are missing.
- Six endpoints are validated with Pydantic v2, so bad input returns 422.
- A `BackgroundTasks` JSONL audit log records each prediction.
- `/model/reload` hot-reloads the model.

[SCREENSHOT 2a-1 — Uvicorn startup logs]

[SCREENSHOT 2a-2 — Swagger UI /docs]

### Task 4: Slim frontend card and manual testing

| # | Test | Result |
|---|---|---|
| a | Valid property prediction | ⟨value, version, latency⟩ |
| b | Invalid input (MedInc = −1) | 422 shown cleanly: ⟨message⟩ |
| c | Live counter and batch summary update | ⟨before → after count⟩ |
| d | Reload Champion Model | ⟨vX → vY⟩ |

[SCREENSHOT 2b-1] [SCREENSHOT 2b-2] [SCREENSHOT 2b-3] [SCREENSHOT 2b-4]

### Task 5: Local hosting, automated client and containerisation

**Table 2: FastAPI Endpoint Verification Matrix**

| Endpoint | Method | Test Case Description | Expected Status | Actual Status | Latency (ms) |
|---|---|---|---|---|---|
| /health | GET | Server readiness and active model verification | 200 OK | ⟨ ⟩ | ⟨ ⟩ |
| /predict | POST | Valid single property input record | 200 OK | ⟨ ⟩ | ⟨ ⟩ |
| /predict | POST | Invalid feature value (MedInc <= 0 or missing key) | 422 Unprocessable | ⟨ ⟩ | ⟨ ⟩ |
| /predict/batch | POST | Valid multi-record property payload (>= 3 items) | 200 OK | ⟨ ⟩ | ⟨ ⟩ |
| /model/info | GET | Fetch champion model metadata and R² metric | 200 OK | ⟨ ⟩ | ⟨ ⟩ |
| /stats | GET | Retrieve serving statistics and Airflow summary | 200 OK | ⟨ ⟩ | ⟨ ⟩ |
| /model/reload | POST | Trigger hot reload of updated champion artifact | 200 OK | ⟨ ⟩ | ⟨ ⟩ |

[SCREENSHOT 2c — `python client/test_client.py` all PASS]

[SCREENSHOT 2d — local Docker container serving a valid /predict]

---

## Milestone 3: Cloud Deployment on AWS Free Tier

### Task 6: SageMaker AI training and serverless inference

The training job ran on ⟨ml.m5.xlarge⟩ and took ⟨ ⟩ s. The model was saved to `⟨s3://…/model.tar.gz⟩`. The serverless endpoint `propval-serverless-endpoint` uses ⟨2048⟩ MB with max concurrency 2, in region ⟨us-east-1⟩.

[SCREENSHOT 3a-1 — Endpoint InService] [SCREENSHOT 3a-2 — boto3 invoke output]

### Task 7: EC2 containerised FastAPI deployment

[SCREENSHOT 3b-1 instance summary] [SCREENSHOT 3b-2 SG inbound rules] [SCREENSHOT 3b-3 docker ps]

[SCREENSHOT 3b-4 test_client → EC2 (local mode)] [SCREENSHOT 3b-5 test_client → EC2 (sagemaker mode)]

### Task 8: Lambda proxy, cost teardown and written analysis

[SCREENSHOT 3c-1 — curl valid (200) + invalid (400)] [SCREENSHOT 3c-2 — CloudWatch log]

**Table 3: End-to-End Latency and Behavioural Performance Comparison**

| Deployment Path | Cold/First Request Latency (ms) | Warm Request Latency (ms) | Observed Behaviour |
|---|---|---|---|
| Local FastAPI | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ |
| EC2 FastAPI (Local Mode) | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ |
| EC2 FastAPI → SageMaker Serverless | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ |
| Lambda Function URL → EC2 | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ |

**Teardown confirmation**

[SCREENSHOT 3d-1 teardown.py output] [SCREENSHOT 3d-2 no SageMaker endpoints] [SCREENSHOT 3d-3 EC2 stopped/terminated]

**Written analysis (max 150 words)**

> Rewrite this in your own words using your Table 3 numbers. It must reflect your observations.

(a) Local in-process inference took about ⟨X⟩ ms because the model sits in memory beside the API. Calling SageMaker Serverless from EC2 added a network hop plus serialisation, about ⟨Y⟩ ms warm. The first call after idling paid a cold start of about ⟨Z⟩ s while the container was provisioned. In exchange, SageMaker scales to zero and handles concurrency independently of the t3.micro. Local serving is fastest, but it is bound to one instance's CPU and RAM.

(b) Lambda only validates JSON and forwards it using the standard library. The package stays tiny, so it starts quickly, costs nothing when idle, and rejects bad requests (400) before they reach EC2. Training scikit-learn, or bundling large dependencies, would hit Lambda's package-size, memory and 15-minute limits and worsen cold starts. Heavy compute belongs on EC2 or SageMaker.
