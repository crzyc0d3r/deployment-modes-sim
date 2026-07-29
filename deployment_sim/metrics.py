"""Turn raw strategy results into comparable numbers."""

from dataclasses import dataclass

from .strategies import StrategyResult


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    xs = sorted(values)
    k = (len(xs) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    frac = k - lo
    return xs[lo] * (1 - frac) + xs[hi] * frac


@dataclass(frozen=True)
class Summary:
    name: str
    served: int
    coverage_pct: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    cold_starts: int
    evictions: int
    cost_usd: float
    cost_per_1k: float
    gpu_count: int
    util_pct: float


def summarize(res: StrategyResult, window_s: float) -> Summary:
    lats = [s.latency_s * 1000.0 for s in res.served]
    total = len(res.served) + len(res.unserved)
    util = (
        100.0 * res.busy_gpu_s / (res.gpu_count * window_s)
        if res.gpu_count > 0
        else float("nan")
    )
    return Summary(
        name=res.name,
        served=len(res.served),
        coverage_pct=100.0 * len(res.served) / total if total else 0.0,
        p50_ms=percentile(lats, 50),
        p95_ms=percentile(lats, 95),
        p99_ms=percentile(lats, 99),
        cold_starts=res.cold_starts,
        evictions=res.evictions,
        cost_usd=res.cost_usd,
        cost_per_1k=1000.0 * res.cost_usd / len(res.served) if res.served else 0.0,
        gpu_count=res.gpu_count,
        util_pct=util,
    )
