"""
Invoke the PropVal SageMaker Serverless endpoint with boto3 (Task 6 verification).

    python aws/invoke_sagemaker_endpoint.py --endpoint-name propval-serverless-endpoint --region us-east-1

Calls the endpoint twice so the first (cold start) and second (warm) latencies
can be compared for Table 3.
"""

from __future__ import annotations

import argparse
import json
import time

import boto3

SAMPLE = {
    "MedInc": 8.3252, "HouseAge": 41.0, "AveRooms": 6.9841, "AveBedrms": 1.0238,
    "Population": 322.0, "AveOccup": 2.5556, "Latitude": 37.88, "Longitude": -122.23,
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint-name", default="propval-serverless-endpoint")
    p.add_argument("--region", default="us-east-1")
    p.add_argument("--calls", type=int, default=2)
    args = p.parse_args()

    runtime = boto3.client("sagemaker-runtime", region_name=args.region)
    status = boto3.client("sagemaker", region_name=args.region).describe_endpoint(
        EndpointName=args.endpoint_name)["EndpointStatus"]
    print(f"Endpoint {args.endpoint_name} ({args.region}) status: {status}")
    print(f"Payload: {json.dumps({'instances': [SAMPLE]})}")

    for i in range(1, args.calls + 1):
        start = time.perf_counter()
        resp = runtime.invoke_endpoint(
            EndpointName=args.endpoint_name,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps({"instances": [SAMPLE]}),
        )
        latency = (time.perf_counter() - start) * 1000
        body = json.loads(resp["Body"].read())
        print(f"call {i}: {latency:8.1f} ms -> {body}")


if __name__ == "__main__":
    main()
