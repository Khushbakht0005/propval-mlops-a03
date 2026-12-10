"""
PropVal Analytics — mandatory AWS cost teardown (Task 8)
=======================================================
Deletes the SageMaker Serverless endpoint (+ endpoint config + model),
removes the Lambda Function URL (or the whole function with --delete-lambda),
and stops (or terminates with --terminate) the EC2 instance. Then prints a
verification report for the teardown screenshot.

    python aws/teardown.py --region us-east-1 \
        --endpoint-name propval-serverless-endpoint \
        --lambda-name propval-proxy \
        --instance-id i-0123456789abcdef0 [--terminate] [--delete-lambda]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

STATE_FILE = Path(__file__).with_name(".deploy_state.json")


def step(msg: str) -> None:
    print(f"\n>> {msg}")


def teardown_sagemaker(sm, endpoint_name: str) -> None:
    step(f"SageMaker: deleting endpoint '{endpoint_name}'")
    config_name = model_name = None
    try:
        desc = sm.describe_endpoint(EndpointName=endpoint_name)
        config_name = desc["EndpointConfigName"]
        cfg = sm.describe_endpoint_config(EndpointConfigName=config_name)
        model_name = cfg["ProductionVariants"][0]["ModelName"]
    except ClientError as exc:
        print(f"   endpoint lookup: {exc.response['Error']['Message']}")
        if STATE_FILE.exists():
            state = json.loads(STATE_FILE.read_text())
            config_name, model_name = state.get("endpoint_config_name"), state.get("model_name")

    for label, fn, kwargs in (
        ("endpoint", sm.delete_endpoint, {"EndpointName": endpoint_name}),
        ("endpoint config", sm.delete_endpoint_config, {"EndpointConfigName": config_name}),
        ("model", sm.delete_model, {"ModelName": model_name}),
    ):
        if not list(kwargs.values())[0]:
            continue
        try:
            fn(**kwargs)
            print(f"   deleted {label}: {list(kwargs.values())[0]}")
        except ClientError as exc:
            print(f"   {label}: {exc.response['Error']['Message']}")


def teardown_lambda(lam, function_name: str, delete_function: bool) -> None:
    step(f"Lambda: removing Function URL for '{function_name}'")
    try:
        lam.delete_function_url_config(FunctionName=function_name)
        print("   Function URL deleted")
    except ClientError as exc:
        print(f"   {exc.response['Error']['Message']}")
    if delete_function:
        try:
            lam.delete_function(FunctionName=function_name)
            print("   Function deleted")
        except ClientError as exc:
            print(f"   {exc.response['Error']['Message']}")


def teardown_ec2(ec2, instance_id: str, terminate: bool) -> None:
    action = "terminating" if terminate else "stopping"
    step(f"EC2: {action} instance {instance_id}")
    try:
        if terminate:
            ec2.terminate_instances(InstanceIds=[instance_id])
            ec2.get_waiter("instance_terminated").wait(InstanceIds=[instance_id])
        else:
            ec2.stop_instances(InstanceIds=[instance_id])
            ec2.get_waiter("instance_stopped").wait(InstanceIds=[instance_id])
        print("   done")
    except ClientError as exc:
        print(f"   {exc.response['Error']['Message']}")


def verify(sm, lam, ec2, args) -> None:
    step("Verification")
    endpoints = sm.list_endpoints(NameContains="propval")["Endpoints"]
    print(f"   SageMaker endpoints matching 'propval': {[e['EndpointName'] for e in endpoints] or 'NONE'}")
    if args.lambda_name:
        try:
            lam.get_function_url_config(FunctionName=args.lambda_name)
            print("   Lambda Function URL: STILL ACTIVE")
        except ClientError:
            print("   Lambda Function URL: NONE")
    if args.instance_id:
        try:
            inst = ec2.describe_instances(InstanceIds=[args.instance_id])["Reservations"][0]["Instances"][0]
            print(f"   EC2 {args.instance_id}: {inst['State']['Name']}")
        except ClientError as exc:
            print(f"   EC2: {exc.response['Error']['Message']}")
    running = [
        i["InstanceId"]
        for r in ec2.describe_instances(
            Filters=[{"Name": "instance-state-name", "Values": ["pending", "running"]}]
        )["Reservations"]
        for i in r["Instances"]
    ]
    print(f"   Running EC2 instances in {args.region}: {running or 'NONE'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--region", default="us-east-1")
    p.add_argument("--endpoint-name", default="propval-serverless-endpoint")
    p.add_argument("--lambda-name", default="propval-proxy")
    p.add_argument("--instance-id", default=None)
    p.add_argument("--terminate", action="store_true", help="terminate instead of stop")
    p.add_argument("--delete-lambda", action="store_true", help="delete the function, not just its URL")
    args = p.parse_args()

    sm = boto3.client("sagemaker", region_name=args.region)
    lam = boto3.client("lambda", region_name=args.region)
    ec2 = boto3.client("ec2", region_name=args.region)

    teardown_sagemaker(sm, args.endpoint_name)
    if args.lambda_name:
        teardown_lambda(lam, args.lambda_name, args.delete_lambda)
    if args.instance_id:
        teardown_ec2(ec2, args.instance_id, args.terminate)
    verify(sm, lam, ec2, args)


if __name__ == "__main__":
    main()
