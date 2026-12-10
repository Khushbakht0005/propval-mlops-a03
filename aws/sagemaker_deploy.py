"""
PropVal Analytics — launch SageMaker training + Serverless endpoint
===================================================================
Run from a SageMaker AI notebook / Studio (ml.t3.medium) or any machine with
AWS credentials and `pip install -r aws/requirements-aws.txt`.

    python aws/sagemaker_deploy.py --role-arn arn:aws:iam::<acct>:role/<SageMakerRole>

Steps:
 1. upload data/baseline_train.csv + new_batch.csv (train) and eval_holdout.csv
    (eval) to the default SageMaker session bucket
 2. run a short managed Training Job (ml.m5.xlarge, Free Tier eligible)
    with aws/sagemaker_train.py -> model.tar.gz in S3
 3. deploy a Serverless Inference endpoint (2048 MB, max concurrency 2)
 4. write aws/.deploy_state.json (names used by aws/teardown.py)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import sagemaker
from sagemaker.serverless import ServerlessInferenceConfig
from sagemaker.sklearn.estimator import SKLearn

ROOT = Path(__file__).resolve().parents[1]
STATE_FILE = Path(__file__).with_name(".deploy_state.json")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--role-arn", default=None,
                   help="SageMaker execution role ARN (omit inside a SageMaker notebook)")
    p.add_argument("--region", default=None)
    p.add_argument("--endpoint-name", default="propval-serverless-endpoint")
    p.add_argument("--instance-type", default="ml.m5.xlarge")
    p.add_argument("--framework-version", default="1.4-2",
                   help="SageMaker scikit-learn container version (fallback: 1.2-1)")
    p.add_argument("--memory-mb", type=int, default=2048, choices=[1024, 2048])
    p.add_argument("--max-concurrency", type=int, default=2)
    p.add_argument("--model-version", default="2.0.0")
    args = p.parse_args()

    boto_kwargs = {"region_name": args.region} if args.region else {}
    import boto3

    session = sagemaker.Session(boto_session=boto3.Session(**boto_kwargs))
    role = args.role_arn or sagemaker.get_execution_role()
    bucket = session.default_bucket()
    print(f"Region={session.boto_region_name} bucket={bucket} role={role}")

    data_dir = ROOT / "data"
    train_s3 = None
    for name in ("baseline_train.csv", "new_batch.csv"):
        train_s3 = session.upload_data(str(data_dir / name), bucket=bucket, key_prefix="propval/data/train")
    eval_s3 = session.upload_data(str(data_dir / "eval_holdout.csv"), bucket=bucket,
                                  key_prefix="propval/data/eval")
    train_prefix = train_s3.rsplit("/", 1)[0]
    eval_prefix = eval_s3.rsplit("/", 1)[0]
    print(f"Uploaded train -> {train_prefix}\nUploaded eval  -> {eval_prefix}")

    estimator = SKLearn(
        entry_point=str(Path(__file__).with_name("sagemaker_train.py")),
        role=role,
        instance_type=args.instance_type,
        instance_count=1,
        framework_version=args.framework_version,
        py_version="py3",
        base_job_name="propval-train",
        hyperparameters={"model-name": "hist_gb", "model-version": args.model_version,
                         "random-state": 42},
        metric_definitions=[
            {"Name": "eval:rmse", "Regex": r"eval_rmse=([0-9\.]+);"},
            {"Name": "eval:mae", "Regex": r"eval_mae=([0-9\.]+);"},
            {"Name": "eval:r2", "Regex": r"eval_r2=([0-9\.\-]+);"},
        ],
        max_run=900,
        sagemaker_session=session,
    )
    estimator.fit({"train": train_prefix, "eval": eval_prefix}, wait=True, logs="All")
    print(f"Model artifact: {estimator.model_data}")

    estimator.deploy(
        endpoint_name=args.endpoint_name,
        serverless_inference_config=ServerlessInferenceConfig(
            memory_size_in_mb=args.memory_mb, max_concurrency=args.max_concurrency
        ),
    )
    sm = session.sagemaker_client
    desc = sm.describe_endpoint(EndpointName=args.endpoint_name)
    state = {
        "region": session.boto_region_name,
        "endpoint_name": args.endpoint_name,
        "endpoint_config_name": desc["EndpointConfigName"],
        "model_name": sm.describe_endpoint_config(
            EndpointConfigName=desc["EndpointConfigName"]
        )["ProductionVariants"][0]["ModelName"],
        "model_data": estimator.model_data,
        "training_job": estimator.latest_training_job.name,
    }
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(f"Endpoint {args.endpoint_name} status: {desc['EndpointStatus']}")
    print(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()
