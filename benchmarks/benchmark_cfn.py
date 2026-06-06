#!/usr/bin/env python3
"""Synthetic benchmark for the CFN reference implementation."""
from pathlib import Path
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cfn import CFN


def run(items=2500, queries=250):
    cfn = CFN()
    t0 = time.perf_counter()
    for i in range(items):
        cfn.train_text(f"Concept{i} is Type{i % 25}. Concept{i} causes Effect{i % 9}. Type{i % 25} has Property{i % 13}.")
    train_seconds = time.perf_counter() - t0
    t1 = time.perf_counter()
    for i in range(queries):
        cfn.reason(f"What is Concept{i % items}?", cycles=2)
    query_seconds = time.perf_counter() - t1
    return {
        "items": items,
        "queries": queries,
        "concepts": cfn.inspect()["concepts"],
        "relationships": cfn.inspect()["relationships"],
        "train_seconds": round(train_seconds, 4),
        "query_seconds": round(query_seconds, 4),
        "queries_per_second": round(queries / max(query_seconds, 1e-9), 2),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
