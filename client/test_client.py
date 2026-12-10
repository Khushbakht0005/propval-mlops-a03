"""
PropVal Analytics — automated API verification client
=====================================================
    python client/test_client.py                                   # local
    python client/test_client.py --base-url http://<EC2_IP>:8000   # EC2

Checks /health, /model/info, 3 valid /predict, 1 invalid /predict (expects 422),
/predict/batch (3 records), /stats and /model/reload, then prints a pass/fail
table with status codes and client-side latencies. Exit code 1 if any check fails.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import httpx

VALID_RECORDS = [
    # Rows from the California Housing dataset (Bay Area, Central Valley, LA).
    {"MedInc": 8.3252, "HouseAge": 41.0, "AveRooms": 6.9841, "AveBedrms": 1.0238,
     "Population": 322.0, "AveOccup": 2.5556, "Latitude": 37.88, "Longitude": -122.23},
    {"MedInc": 2.1250, "HouseAge": 25.0, "AveRooms": 4.8000, "AveBedrms": 1.0500,
     "Population": 1200.0, "AveOccup": 3.1000, "Latitude": 36.75, "Longitude": -119.80},
    {"MedInc": 5.6431, "HouseAge": 30.0, "AveRooms": 5.8172, "AveBedrms": 1.0731,
     "Population": 558.0, "AveOccup": 2.5479, "Latitude": 34.05, "Longitude": -118.25},
]
INVALID_RECORD = {**VALID_RECORDS[0], "MedInc": -1.5}  # MedInc must be > 0


@dataclass
class Result:
    name: str
    method: str
    path: str
    expected: int
    actual: Optional[int]
    latency_ms: float
    passed: bool
    note: str = ""


def run_check(
    client: httpx.Client,
    name: str,
    method: str,
    path: str,
    expected: int,
    payload: Any = None,
    validate: Optional[Callable[[dict], str]] = None,
) -> Result:
    start = time.perf_counter()
    try:
        resp = client.request(method, path, json=payload)
    except httpx.HTTPError as exc:
        latency = (time.perf_counter() - start) * 1000
        return Result(name, method, path, expected, None, latency, False, f"connection error: {exc}")
    latency = (time.perf_counter() - start) * 1000

    passed = resp.status_code == expected
    note = ""
    if passed and validate is not None:
        try:
            note = validate(resp.json())
        except Exception as exc:  # assertion or KeyError -> fail
            passed, note = False, f"bad body: {exc!r}"
    elif not passed:
        note = resp.text[:120]
    return Result(name, method, path, expected, resp.status_code, latency, passed, note)


def check_health(body: dict) -> str:
    assert body["status"] == "ok" and body["model_loaded"] is True
    return f"model v{body['model_version']}"


def check_info(body: dict) -> str:
    assert {"rmse", "mae", "r2"} <= set(body["metrics"])
    assert len(body["feature_names"]) == 8
    return f"{body['model_family']} v{body['model_version']} R2={body['metrics']['r2']}"


def check_predict(body: dict) -> str:
    assert set(body) == {"predicted_median_value", "model_version", "latency_ms", "inference_source"}
    return f"pred={body['predicted_median_value']} src={body['inference_source']} srv={body['latency_ms']}ms"


def check_422(body: dict) -> str:
    fields = [".".join(map(str, e["loc"][1:])) for e in body["detail"]]
    return f"rejected: {', '.join(fields)}"


def check_batch(body: dict) -> str:
    s = body["summary"]
    assert s["count"] == len(body["predictions"]) >= 3
    return f"count={s['count']} mean={s['mean']} min={s['min']} max={s['max']}"


def check_stats(body: dict) -> str:
    sv = body["serving"]
    batch = "yes" if body.get("batch_scoring") else "none"
    return f"served={sv['total_predictions']} mean_lat={sv['mean_latency_ms']}ms batch_stats={batch}"


def check_reload(body: dict) -> str:
    return f"v{body['previous_model_version']} -> v{body['new_model_version']}"


def main() -> int:
    parser = argparse.ArgumentParser(description="PropVal FastAPI verification client")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=60.0,
                        help="Per-request timeout in seconds (SageMaker cold starts can be slow)")
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    print(f"PropVal API verification against {base_url}\n")
    results = []
    with httpx.Client(base_url=base_url, timeout=args.timeout) as client:
        results.append(run_check(client, "health", "GET", "/health", 200, validate=check_health))
        results.append(run_check(client, "model info", "GET", "/model/info", 200, validate=check_info))
        for i, rec in enumerate(VALID_RECORDS, start=1):
            results.append(run_check(client, f"predict valid #{i}", "POST", "/predict", 200,
                                     payload=rec, validate=check_predict))
        results.append(run_check(client, "predict invalid (MedInc<0)", "POST", "/predict", 422,
                                 payload=INVALID_RECORD, validate=check_422))
        results.append(run_check(client, "predict batch (3 records)", "POST", "/predict/batch", 200,
                                 payload={"records": VALID_RECORDS}, validate=check_batch))
        time.sleep(0.3)  # let the background audit-log writes land before /stats
        results.append(run_check(client, "stats", "GET", "/stats", 200, validate=check_stats))
        results.append(run_check(client, "model reload", "POST", "/model/reload", 200,
                                 validate=check_reload))

    header = f"{'RESULT':<7}{'CHECK':<29}{'METHOD':<7}{'PATH':<16}{'EXP':>4}{'GOT':>5}{'LAT(ms)':>10}  DETAILS"
    print(header)
    print("-" * len(header))
    for r in results:
        got = str(r.actual) if r.actual is not None else "ERR"
        print(f"{'PASS' if r.passed else 'FAIL':<7}{r.name:<29}{r.method:<7}{r.path:<16}"
              f"{r.expected:>4}{got:>5}{r.latency_ms:>10.2f}  {r.note}")

    passed = sum(r.passed for r in results)
    print("-" * len(header))
    print(f"Summary: {passed}/{len(results)} checks passed "
          f"| mean client latency {sum(r.latency_ms for r in results) / len(results):.2f} ms")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
