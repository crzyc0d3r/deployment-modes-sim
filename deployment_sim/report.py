"""Plain-text comparison report."""

from .metrics import Summary


def _fmt(x: float, nd: int = 1) -> str:
    if x != x:  # NaN
        return "-"
    return f"{x:,.{nd}f}"


def render(summaries: list[Summary], window_s: float, n_requests: int) -> str:
    header = (
        f"{'strategy':<28} {'served':>7} {'cov%':>6} {'p50ms':>8} {'p95ms':>9} "
        f"{'p99ms':>9} {'cold':>5} {'evict':>6} {'cost$':>8} {'$/1k':>7} {'gpus':>5} {'util%':>6}"
    )
    lines = [
        f"window: {window_s / 3600.0:.1f} h | requests: {n_requests:,}",
        "",
        header,
        "-" * len(header),
    ]
    for s in summaries:
        lines.append(
            f"{s.name:<28} {s.served:>7,} {_fmt(s.coverage_pct):>6} {_fmt(s.p50_ms):>8} "
            f"{_fmt(s.p95_ms):>9} {_fmt(s.p99_ms):>9} {s.cold_starts:>5} {s.evictions:>6} "
            f"{_fmt(s.cost_usd, 2):>8} {_fmt(s.cost_per_1k, 2):>7} {s.gpu_count:>5} {_fmt(s.util_pct):>6}"
        )
    return "\n".join(lines)


INSIGHTS = """
Reading the results:
- scale-to-zero is the cheapest cloud option, but every quiet gap longer than
  the idle timeout turns the next request into a multi-second (up to 90 s)
  cold start -- visible in the p99 column. A reranker in the middle of a
  search pipeline cannot spend that long waking up.
- keep-warm deletes the cold starts and multiplies the bill: you are paying
  the premium serverless rate for idle GPUs between bursts.
- onprem-dedicated has clean latency, but four small models occupy four
  cards; utilization shows how much of that flat rate is spent on idle
  silicon.
- onprem-shared-lru serves the same traffic from one card by loading models
  on demand and evicting the least recently used one under VRAM pressure.
  The occasional reload (cold column) is the price of fitting 26 GB of
  models into a 20 GB budget.
- edge-on-device is free and fast for the narrow tasks that survive
  quantization, but coverage stops well short of the full pipeline.
"""
