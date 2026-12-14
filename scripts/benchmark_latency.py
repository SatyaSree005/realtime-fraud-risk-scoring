"""Replay the sampled validation payloads against a running API and report latency.

Start the server first (uvicorn app.main:app), then from the project root:
    python scripts/benchmark_latency.py

Requests are sent one at a time, so the figures are the round trip a single client sees,
including validation, scoring and the audit write. Each request is logged by the API, so
every run adds 500 rows to its audit database.
"""

import asyncio
import json
import sys
import time
from collections import Counter
from pathlib import Path

import httpx
import numpy as np

PAYLOADS_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "test_payloads.json"
SCORE_URL = "http://127.0.0.1:8000/api/v1/score"
DECISIONS = ("APPROVE", "MANUAL_REVIEW", "BLOCK")


async def replay(payloads: list[dict]) -> tuple[Counter, list[float]]:
    """Score every payload and return the decision counts and round-trip times in ms."""
    decisions: Counter = Counter()
    latencies = []
    async with httpx.AsyncClient(timeout=30) as client:
        for payload in payloads:
            started = time.perf_counter()
            response = await client.post(SCORE_URL, json=payload)
            latencies.append((time.perf_counter() - started) * 1000)
            response.raise_for_status()
            decisions[response.json()["decision"]] += 1
    return decisions, latencies


def main() -> None:
    payloads = json.loads(PAYLOADS_PATH.read_text(encoding="utf-8"))
    try:
        decisions, latencies = asyncio.run(replay(payloads))
    except httpx.ConnectError:
        sys.exit(f"No server at {SCORE_URL}. Start it with: uvicorn app.main:app")
    except httpx.HTTPStatusError as error:
        sys.exit(f"Benchmark stopped: {error}\n{error.response.text}")

    print(f"{'Total requests':<16}{len(latencies):>8}")
    for decision in DECISIONS:
        print(f"{decision:<16}{decisions[decision]:>8}")
    print(f"{'Mean latency':<16}{np.mean(latencies):>8.2f} ms")
    print(f"{'p50 latency':<16}{np.percentile(latencies, 50):>8.2f} ms")
    print(f"{'p95 latency':<16}{np.percentile(latencies, 95):>8.2f} ms")


if __name__ == "__main__":
    main()
