# Runbook: what to run, and when to take each screenshot

Work through this list top to bottom. Each 📸 marks a screenshot for the report; its label (for example `1a`) matches the report template.

Two rules apply to every screenshot:

- **Terminal screenshots** must show the command *and* its output.
- **AWS Console screenshots** must show the resource name, the region (top-right) and the status.

Approximate time: local work takes 1–1.5 h and AWS takes 1–1.5 h.

## Commits (one per milestone at least)

| When | Commit message |
|---|---|
| After the starter kit and Astro init | `chore: starter kit + astro project scaffold` |
| After Milestone 1 works | `feat(m1): retraining + batch scoring DAGs` |
| After Milestone 2 works | `feat(m2): FastAPI service, Streamlit card, client, Dockerfile` |
| After Milestone 3 works | `feat(m3): SageMaker, EC2, Lambda scripts + teardown` |
| Last | `docs: README + report evidence` |

---

## Prerequisites

1. Run the three starter commands from the README, section 1.
   - 📸 **0a**: terminal output of `train.py` and `evaluate.py` showing the Ridge metrics. Copy those numbers into Table 1.
2. Run `docker build -t propval-airflow:1.0.0 airflow/`, then `astro dev start --image-name propval-airflow:1.0.0`.
   - 📸 **0b**: the Airflow UI at localhost:8080 with both DAGs listed and no import errors.

## Milestone 1

3. Trigger `retrain_and_promote_pipeline` and wait for it to finish (green).
   - 📸 **1a**: Graph view. Parallel `train_model_a` and `train_model_b`, `decide_promotion` routing to `promote_challenger` (the other branch skipped, shown pink), and `log_pipeline_summary` should all be visible.
   - 📸 **1b**: Grid view of the run.
   - 📸 **1b-xcom**: the XCom tab of `select_best_challenger`, plus one evaluate task.
   - Copy RMSE, MAE and R² for Model A and Model B from the `log_pipeline_summary` log into Table 1.
   - Optional: trigger it again to show the `keep_current_champion` branch, and screenshot that graph too.
4. Trigger `batch_scoring_pipeline`.
   - 📸 **1c**: Graph view showing `run_batch_inference` fanning out to `save_batch_predictions` and `compute_monitoring_stats`.
5. Run the failure demo (README section 2).
   - 📸 **1d-1**: logs of `check_inputs_and_model` showing the `FileNotFoundError`, with try numbers 1, 2 and 3 (retries).
   - 📸 **1d-2**: a failed run followed by a successful recovery run in the Grid view.

## Milestone 2

6. Start uvicorn and Streamlit (README section 3).
   - 📸 **2a-1**: the uvicorn terminal showing `Champion v2.0.0 ... loaded`.
   - 📸 **2a-2**: Swagger at `/docs`.
7. Run the 4 frontend tests at http://127.0.0.1:8501:
   - 📸 **2b-1**: a valid prediction, using the default values.
   - 📸 **2b-2**: set MedInc = `-1` and click Predict. A 422 error list should appear.
   - 📸 **2b-3**: after a few predictions, click "Refresh stats". The predictions counter and the Airflow batch card should update.
   - 📸 **2b-4**: click "Reload Champion Model" and capture the success message.
8. Run `python client/test_client.py`.
   - 📸 **2c**: the full PASS table. Copy the status codes and latencies into Table 2.
9. Stop uvicorn. Then run `docker build -t propval-api:1.0.0 .` and `docker run --rm -p 8000:8000 propval-api:1.0.0`, and send a `curl` to `/predict`.
   - 📸 **2d**: the `docker run` logs plus the curl response.
   - For Table 3, "Local FastAPI": the first `/predict` latency is the cold figure; the 2nd or 3rd is the warm figure.

## Milestone 3 (keep the session short, then tear down)

10. In SageMaker, run `sagemaker_deploy.py`, then `invoke_sagemaker_endpoint.py`.
    - 📸 **3a-1**: the console under Inference → Endpoints showing `propval-serverless-endpoint` as **InService**, with the region visible.
    - 📸 **3a-2**: the `invoke_sagemaker_endpoint.py` output (call 1 is cold, call 2 is warm).
11. Set up EC2 with `ec2_bootstrap.sh local`.
    - 📸 **3b-1**: the instance summary (name, t3.micro, running, region).
    - 📸 **3b-2**: the Security Group inbound rules (22 from My IP, 8000).
    - 📸 **3b-3**: `docker ps` on EC2.
    - 📸 **3b-4**: `test_client.py --base-url http://<IP>:8000` run from your laptop. This also gives the "EC2 FastAPI (Local Mode)" row of Table 3.
12. Run `ec2_bootstrap.sh sagemaker`, then the test client again.
    - 📸 **3b-5**: the output showing `src=sagemaker`. This gives the "EC2 → SageMaker" row of Table 3.
13. Create the Lambda function and its Function URL, then run the two curl commands.
    - 📸 **3c-1**: both curl responses (200 and 400).
    - 📸 **3c-2**: the CloudWatch log stream with the JSON log lines.
    - The 1st and 2nd calls give the "Lambda → EC2" row of Table 3.
14. Run `python aws/teardown.py ...`.
    - 📸 **3d-1**: the script output.
    - 📸 **3d-2**: the SageMaker Endpoints page (empty).
    - 📸 **3d-3**: EC2 showing *Stopped* or *Terminated*.
15. Fill in the report template and export it as `MLOps_A03_<RollNumber>.pdf`.
