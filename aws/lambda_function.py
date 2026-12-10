"""
PropVal Analytics — AWS Lambda validation proxy (Python 3.12/3.13, stdlib only)
==============================================================================
Lambda Function URL  ->  validate 8 feature keys  ->  POST <EC2_API_URL>/predict

Environment variables:
    EC2_API_URL      e.g. http://<EC2_PUBLIC_IP>:8000   (required)
    UPSTREAM_TIMEOUT seconds, default 15

Responses:
    200  {"proxy": {...}, "upstream_status": 200, "result": {FastAPI /predict body}}
    400  invalid JSON / missing or non-numeric feature keys
    502  EC2 unreachable or returned an error
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request

REQUIRED_FEATURES = (
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
)


def _response(status: int, body: dict) -> dict:
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body),
    }


def _log(**fields) -> None:
    # One JSON line per invocation -> easy to read/filter in CloudWatch Logs.
    print(json.dumps({"source": "propval-lambda-proxy", **fields}))


def _parse_body(event: dict):
    body = event.get("body")
    if body is None:
        # direct console "Test" invocations may pass the record as the event itself
        return {k: v for k, v in event.items() if k in REQUIRED_FEATURES} or None
    if event.get("isBase64Encoded"):
        body = base64.b64decode(body).decode("utf-8")
    return json.loads(body) if isinstance(body, str) else body


def lambda_handler(event, context):
    request_id = getattr(context, "aws_request_id", "local")
    ec2_url = os.environ.get("EC2_API_URL", "").rstrip("/")
    if not ec2_url:
        _log(request_id=request_id, status=500, error="EC2_API_URL not configured")
        return _response(500, {"error": "EC2_API_URL environment variable is not set"})

    # ---- validate ----------------------------------------------------------
    try:
        payload = _parse_body(event)
    except (ValueError, TypeError) as exc:
        _log(request_id=request_id, status=400, error=f"invalid JSON: {exc}")
        return _response(400, {"error": "Request body must be valid JSON", "detail": str(exc)})

    if not isinstance(payload, dict):
        _log(request_id=request_id, status=400, error="body is not a JSON object")
        return _response(400, {"error": "Request body must be a JSON object with the 8 housing features",
                               "required_features": list(REQUIRED_FEATURES)})

    missing = [k for k in REQUIRED_FEATURES if k not in payload]
    non_numeric = [k for k in REQUIRED_FEATURES
                   if k in payload and (isinstance(payload[k], bool)
                                        or not isinstance(payload[k], (int, float)))]
    if missing or non_numeric:
        _log(request_id=request_id, status=400, missing=missing, non_numeric=non_numeric)
        return _response(400, {
            "error": "Invalid housing record",
            "missing_features": missing,
            "non_numeric_features": non_numeric,
            "required_features": list(REQUIRED_FEATURES),
        })

    record = {k: payload[k] for k in REQUIRED_FEATURES}

    # ---- forward -------------------------------------------------------------
    req = urllib.request.Request(
        f"{ec2_url}/predict",
        data=json.dumps(record).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    timeout = float(os.environ.get("UPSTREAM_TIMEOUT", "15"))
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            upstream_status = resp.status
            upstream_body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        detail = exc.read().decode("utf-8", errors="replace")
        _log(request_id=request_id, status=exc.code, upstream_latency_ms=latency_ms, error=detail[:300])
        status = exc.code if exc.code in (400, 422) else 502
        return _response(status, {"error": "Upstream API returned an error",
                                   "upstream_status": exc.code, "detail": detail,
                                   "proxy": {"upstream_latency_ms": latency_ms}})
    except (urllib.error.URLError, TimeoutError) as exc:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        _log(request_id=request_id, status=502, upstream_latency_ms=latency_ms, error=str(exc))
        return _response(502, {"error": f"Could not reach EC2 API at {ec2_url}", "detail": str(exc)})

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    _log(request_id=request_id, status=upstream_status, upstream_latency_ms=latency_ms,
         model_version=upstream_body.get("model_version"),
         inference_source=upstream_body.get("inference_source"))
    return _response(200, {
        "proxy": {
            "handled_by": "aws-lambda",
            "request_id": request_id,
            "upstream_url": f"{ec2_url}/predict",
            "upstream_latency_ms": latency_ms,
        },
        "upstream_status": upstream_status,
        "result": upstream_body,
    })
