"""Measure local end-to-end HTTP latency. Requires an already running Uvicorn process."""

import argparse
import json
import platform
from time import perf_counter_ns

import httpx
import numpy as np

from .schema import REPORTS, ROOT


def benchmark(url, count):
    samples = [
        json.loads(p.read_text()) for p in sorted((ROOT / "examples").glob("*.json"))
    ]
    latencies = []
    with httpx.Client(base_url=url, timeout=10, trust_env=False) as client:
        health = client.get("/health").raise_for_status().json()
        for i in range(20 + count):
            start = perf_counter_ns()
            response = client.post("/predict", json=samples[i % len(samples)])
            elapsed = (perf_counter_ns() - start) / 1e6
            prediction = response.raise_for_status().json()
            if prediction["version"] != health["version"]:
                raise RuntimeError("Model changed during run")
            if i >= 20:
                latencies.append(elapsed)
    return {
        **health,
        "os": platform.system(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "requests": count,
        "warmup": 20,
        "concurrency": 1,
        "transport": "loopback HTTP, one persistent httpx client, synthetic payloads",
        **{
            f"p{p}_ms": round(float(np.percentile(latencies, p)), 3)
            for p in (50, 95, 99)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--requests", type=int, default=500)
    args = parser.parse_args()
    if args.requests <= 0:
        parser.error("--requests must be positive")
    result = benchmark(f"http://127.0.0.1:{args.port}", args.requests)
    print(result)
    (REPORTS / "latency.json").write_text(json.dumps(result, indent=2) + "\n")
