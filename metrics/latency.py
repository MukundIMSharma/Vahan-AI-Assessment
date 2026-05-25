"""Latency measurement utilities."""
import time
import statistics
from typing import List, Optional
from dataclasses import dataclass


@dataclass
class LatencyStats:
    model_name: str
    n_samples: int
    mean_ms: float
    median_ms: float
    p90_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float
    stddev_ms: float


def summarize_latencies(model_name: str, latency_list: List[Optional[float]]) -> LatencyStats:
    vals = [v for v in latency_list if v is not None]
    if not vals:
        return LatencyStats(model_name, 0, 0, 0, 0, 0, 0, 0, 0)
    vals_sorted = sorted(vals)
    n = len(vals_sorted)
    return LatencyStats(
        model_name=model_name,
        n_samples=n,
        mean_ms=round(statistics.mean(vals_sorted), 1),
        median_ms=round(statistics.median(vals_sorted), 1),
        p90_ms=round(vals_sorted[int(0.90 * n)], 1),
        p95_ms=round(vals_sorted[min(int(0.95 * n), n - 1)], 1),
        min_ms=round(vals_sorted[0], 1),
        max_ms=round(vals_sorted[-1], 1),
        stddev_ms=round(statistics.stdev(vals_sorted) if n > 1 else 0.0, 1),
    )
