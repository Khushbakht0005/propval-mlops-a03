# PropVal MLOps — Assignment 03

California house-price model with three layers:

1. **Airflow** retrains the model and scores batches.
2. **FastAPI + Streamlit** serve predictions.
3. **AWS** hosts it on SageMaker, EC2 and Lambda.

## Folder structure

```
dags/          Airflow DAGs (retraining, batch scoring)
include/ml/    data loading, preprocessing, training, evaluation
app/           FastAPI service
frontend/      Streamlit app
client/        API test script
aws/           SageMaker, EC2, Lambda, teardown scripts
airflow/       Airflow Docker image
Dockerfile     FastAPI Docker image
```

## 1. Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

## 2. Starter model (Champion v1.0)

```bash
python include/ml/load_data.py --output-dir data --seed 42
python include/ml/train.py --data-path data/baseline_train.csv --model-name ridge --output-path artifacts/champion/model.joblib
python include/ml/evaluate.py --model-path artifacts/champion/model.joblib --eval-path data/eval_holdout.csv --metrics-path artifacts/champion/metrics.json --model-version 1.0.0 --model-family Ridge
```

## 3. Airflow

```bash
docker build -t propval-airflow:1.0.0 airflow/
astro dev start --image-name propval-airflow:1.0.0
```

1. Open http://localhost:8080.
2. Unpause and trigger `retrain_and_promote_pipeline`, then `batch_scoring_pipeline`.

To stop Airflow: `astro dev stop`

## 4. FastAPI and frontend

Run each command in its own terminal:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
streamlit run frontend/app.py --server.port 8501
python client/test_client.py
```

- API docs: http://127.0.0.1:8000/docs
- Frontend: http://127.0.0.1:8501

## 5. Docker

```bash
docker build -t propval-api:1.0.0 .
docker run --rm -p 8000:8000 propval-api:1.0.0
```

## 6. AWS

**SageMaker.** Run this from a SageMaker notebook:

```bash
pip install -r aws/requirements-aws.txt
python aws/sagemaker_deploy.py --region us-east-1
python aws/invoke_sagemaker_endpoint.py --region us-east-1
```

**EC2.** Use Ubuntu 24.04 on a t3.micro. Open ports 22 and 8000, and attach an IAM role with `aws/ec2_sagemaker_invoke_policy.json`.

```bash
scp -i key.pem -r artifacts/champion ubuntu@<EC2_IP>:~/propval-mlops-a03/artifacts/
bash aws/ec2_bootstrap.sh local        # or: sagemaker
python client/test_client.py --base-url http://<EC2_IP>:8000
```

**Lambda.** Create a Python 3.13 function from `aws/lambda_function.py`. Set the environment variable `EC2_API_URL=http://<EC2_IP>:8000`, and create a Function URL with auth `NONE`.

**Teardown.** Run this when finished:

```bash
python aws/teardown.py --region us-east-1 --instance-id <i-xxxx>
```

## Notes

- `random_state=42` is used everywhere.
- All package versions are pinned.
- `.env`, keys, CSV data and model files are not committed to Git.
