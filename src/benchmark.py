from __future__ import annotations

import math
import random
import statistics
import time
from dataclasses import dataclass
from typing import Iterable, List

from hull_kv import HullKVCache, LinearKVCache, lookup_values


@dataclass
class TimingStats:
    n: int
    mean: float
    std: float
    p50: float
    p95: float
    ci95_low: float
    ci95_high: float


def _percentile(sorted_values: List[float], p: float) -> float:
    if not sorted_values:
        raise ValueError("empty values")
    rank = max(0, min(len(sorted_values) - 1, math.ceil(p * len(sorted_values)) - 1))
    return sorted_values[rank]


def summarize(values: Iterable[float]) -> TimingStats:
    arr = list(values)
    if not arr:
        raise ValueError("empty values")

    arr_sorted = sorted(arr)
    n = len(arr)
    mean = statistics.mean(arr)
    std = statistics.pstdev(arr)

    if n > 1:
        sem = std / math.sqrt(n)
        margin = 1.96 * sem
    else:
        margin = 0.0

    return TimingStats(
        n=n,
        mean=mean,
        std=std,
        p50=_percentile(arr_sorted, 0.50),
        p95=_percentile(arr_sorted, 0.95),
        ci95_low=mean - margin,
        ci95_high=mean + margin,
    )


def benchmark_trial(n_keys: int, n_queries: int, seed: int) -> dict:
    rng = random.Random(seed)
    values = [rng.randint(0, 255) for _ in range(n_keys)]
    queries = [rng.randint(0, n_keys - 1) for _ in range(n_queries)]

    t0 = time.perf_counter()
    out_lin = lookup_values(LinearKVCache(), values, queries)
    t1 = time.perf_counter()

    t2 = time.perf_counter()
    out_hull = lookup_values(HullKVCache(), values, queries)
    t3 = time.perf_counter()

    if out_lin != out_hull:
        raise AssertionError("Lookup mismatch")

    linear_s = t1 - t0
    hull_s = t3 - t2
    return {
        "linear_s": linear_s,
        "hull_s": hull_s,
        "speedup": linear_s / hull_s,
    }


def run_benchmark_suite(scales: List[int], trials: int = 5, query_ratio: float = 1.0, base_seed: int = 7) -> List[dict]:
    results: List[dict] = []
    for n_keys in scales:
        n_queries = max(1, int(n_keys * query_ratio))
        linear_times: List[float] = []
        hull_times: List[float] = []
        speedups: List[float] = []

        for t in range(trials):
            out = benchmark_trial(n_keys=n_keys, n_queries=n_queries, seed=base_seed + t)
            linear_times.append(out["linear_s"])
            hull_times.append(out["hull_s"])
            speedups.append(out["speedup"])

        results.append(
            {
                "n_keys": n_keys,
                "n_queries": n_queries,
                "trials": trials,
                "linear": summarize(linear_times),
                "hull": summarize(hull_times),
                "speedup": summarize(speedups),
            }
        )

    return results
