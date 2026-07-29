"""Deterministic bursty workload generator.

Produces a time-ordered list of (timestamp, model_name) requests over a
simulation window. Traffic is Poisson per model at a baseline rate, with
burst windows during which every rate is multiplied. Quiet gaps between
bursts are what make scale-to-zero serverless interesting (idle timeouts
expire, the next request pays the cold start).
"""

import random
from dataclasses import dataclass

from .models import CATALOG


@dataclass(frozen=True)
class Request:
    t: float  # seconds from window start
    model: str


@dataclass(frozen=True)
class WorkloadConfig:
    window_s: float = 7200.0          # 2-hour window
    burst_every_s: float = 1800.0     # a burst starts every 30 min
    burst_len_s: float = 300.0        # bursts last 5 min
    burst_multiplier: float = 5.0     # rates x5 during a burst
    quiet_multiplier: float = 0.05    # sparse background traffic otherwise
    seed: int = 7


def _rate_at(cfg: WorkloadConfig, t: float, base_rps: float) -> float:
    phase = t % cfg.burst_every_s
    mult = cfg.burst_multiplier if phase < cfg.burst_len_s else cfg.quiet_multiplier
    return base_rps * mult


def generate(cfg: WorkloadConfig | None = None) -> list[Request]:
    cfg = cfg or WorkloadConfig()
    rng = random.Random(cfg.seed)
    requests: list[Request] = []
    for spec in CATALOG.values():
        base_rps = spec.base_rpm / 60.0
        t = 0.0
        # thinning: draw at the max possible rate, accept with prob rate(t)/max
        max_rate = base_rps * cfg.burst_multiplier
        while True:
            t += rng.expovariate(max_rate)
            if t >= cfg.window_s:
                break
            if rng.random() < _rate_at(cfg, t, base_rps) / max_rate:
                requests.append(Request(t, spec.name))
    requests.sort(key=lambda r: r.t)
    return requests
