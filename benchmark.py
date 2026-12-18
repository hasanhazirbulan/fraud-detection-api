"""Measure warmed, sequential HTTP latency with a persistent connection."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse

import httpx
import numpy as np


def worker(count):
    sample = json.loads(Path("example.json").read_text())
    meta = json.loads(Path("bundle/metadata.json").read_text())
    timings = []
    with httpx.Client(base_url="http://127.0.0.1:8000", trust_env=False) as client:
        assert client.get("/health").raise_for_status().json()["run"] == meta["run"]
        assert client.post("/predict", json={}).status_code == 422
        for i in range(count + 50):
            sample["Amount"] = (i * 13.17) % 1000
            start = time.perf_counter()
            result = client.post("/predict", json=sample).raise_for_status().json()
            elapsed = 1000 * (time.perf_counter() - start)
            assert result["run"] == meta["run"]
            assert result["flag"] == (result["score"] >= meta["metrics"]["threshold"])
            if i >= 50:
                timings.append(elapsed)
    return timings


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--clients", type=int, choices=[1, 4], default=1)
    n = parser.parse_args().clients
    with ThreadPoolExecutor(n) as pool:
        values = np.concatenate(list(pool.map(worker, [1000 // n] * n)))
    print("clients", n, "requests", len(values), "p50/p95/p99/max ms",
          np.percentile(values, [50, 95, 99, 100]), ">=50 ms", sum(values >= 50))
    if values.max() >= 50:
        raise SystemExit("Latency budget exceeded")
