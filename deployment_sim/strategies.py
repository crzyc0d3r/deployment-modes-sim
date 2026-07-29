"""Deployment strategies.

Each strategy answers the same question — where does the model run? — and each
one costs something different:

- ServerlessScaleToZero: provider spins a container up per request burst and
  shuts it down after an idle timeout. You pay only for warm seconds, but the
  weights leave memory with the container, so the next request after a quiet
  gap pays the full weight-pull (cold start).
- ServerlessKeepWarm: same billing model, but one instance per model is pinned
  warm for the whole window. No cold starts — and you are back to paying for
  idle GPUs at the premium serverless rate.
- OnPremDedicated: you rent the GPUs yourself, one card per model, engines
  running 24/7. No cold starts, flat hourly rate, but four small models end up
  on four separate cards because each serving engine assumes it owns the GPU
  (vLLM pre-allocates ~90% of VRAM at startup; TEI takes one model per
  process).
- OnPremSharedLRU: one card, one server that holds all the models, loads a
  model the first time a request needs it, and drops the least recently used
  one when memory runs short. This is the multi-model serving pattern of
  projects like the Superlinked Inference Engine.
- EdgeOnDevice: a quantized build runs on the user's own NPU/CPU. Zero
  network hop, zero marginal cost, works offline — but only the models small
  enough to shrink are eligible, so it covers one narrow task rather than the
  full pipeline.

Simplification (documented in the README): requests for the same model are
served serially per instance; different models never contend for compute, only
for VRAM residency. Cold starts and evictions are where the interesting
behavior lives, and those are modeled exactly.
"""

from dataclasses import dataclass, field

from .models import CATALOG, ModelSpec
from .workload import Request

# --- pricing / environment constants -------------------------------------
SERVERLESS_RATE_PER_GPU_HR = 4.50   # premium managed rate, billed per warm second
ONPREM_RATE_PER_GPU_HR = 2.50       # rented card, billed for the whole window
NETWORK_LATENCY_S = 0.060           # cloud round trip added to every served request
SERVERLESS_IDLE_TIMEOUT_S = 120.0   # container survives 2 min past last response
EDGE_SLOWDOWN = 3.0                 # NPU/CPU quantized build vs datacenter GPU


@dataclass
class Served:
    request: Request
    latency_s: float
    cold_start: bool = False


@dataclass
class StrategyResult:
    name: str
    served: list[Served] = field(default_factory=list)
    unserved: list[Request] = field(default_factory=list)
    cold_starts: int = 0
    model_loads: int = 0
    evictions: int = 0
    cost_usd: float = 0.0
    gpu_count: int = 0
    busy_gpu_s: float = 0.0

    def record(self, req: Request, latency_s: float, cold: bool = False) -> None:
        self.served.append(Served(req, latency_s, cold))
        if cold:
            self.cold_starts += 1


class _PerModelInstance:
    """Serial single-model instance with an optional idle timeout."""

    def __init__(self, spec: ModelSpec, idle_timeout_s: float):
        self.spec = spec
        self.idle_timeout = idle_timeout_s
        self.warm_until: float | None = None  # None = off
        self.busy_until = 0.0
        self.on_at: float | None = None
        self.billed_s = 0.0
        self.busy_s = 0.0

    def handle(self, t: float) -> tuple[float, bool]:
        """Serve a request arriving at t; return (finish_time, cold_start)."""
        cold = False
        if self.warm_until is None or t > self.warm_until:
            if self.on_at is not None and self.warm_until is not None:
                self.billed_s += self.warm_until - self.on_at
            self.on_at = t
            cold = True
            start = t + self.spec.load_s
        else:
            start = max(t, self.busy_until)
        finish = start + self.spec.service_s
        self.busy_s += self.spec.service_s
        self.busy_until = finish
        self.warm_until = finish + self.idle_timeout
        return finish, cold

    def close(self) -> None:
        if self.on_at is not None and self.warm_until is not None:
            self.billed_s += self.warm_until - self.on_at
            self.on_at = None


def serverless(requests: list[Request], window_s: float, keep_warm: bool) -> StrategyResult:
    name = "serverless-keep-warm" if keep_warm else "serverless-scale-to-zero"
    res = StrategyResult(name=name, gpu_count=0)
    instances = {n: _PerModelInstance(s, SERVERLESS_IDLE_TIMEOUT_S) for n, s in CATALOG.items()}
    if keep_warm:
        for inst in instances.values():  # pre-warmed before the window opens
            inst.warm_until = float("inf")
            inst.on_at = 0.0
    for req in requests:
        inst = instances[req.model]
        finish, cold = inst.handle(req.t)
        if keep_warm:
            inst.warm_until = float("inf")
            cold = False
        res.record(req, finish - req.t + NETWORK_LATENCY_S, cold)
    for inst in instances.values():
        if keep_warm:
            inst.billed_s = window_s
        else:
            inst.close()
        res.cost_usd += inst.billed_s * SERVERLESS_RATE_PER_GPU_HR / 3600.0
        res.busy_gpu_s += inst.busy_s
    res.model_loads = res.cold_starts
    return res


def onprem_dedicated(requests: list[Request], window_s: float) -> StrategyResult:
    """One always-on GPU per model. Weights loaded before the window opens."""
    res = StrategyResult(name="onprem-dedicated", gpu_count=len(CATALOG))
    busy_until = {n: 0.0 for n in CATALOG}
    for req in requests:
        spec = CATALOG[req.model]
        start = max(req.t, busy_until[req.model])
        finish = start + spec.service_s
        busy_until[req.model] = finish
        res.busy_gpu_s += spec.service_s
        res.record(req, finish - req.t + NETWORK_LATENCY_S)
    res.cost_usd = res.gpu_count * window_s * ONPREM_RATE_PER_GPU_HR / 3600.0
    return res


def onprem_shared_lru(
    requests: list[Request], window_s: float, vram_budget_gb: float = 20.0
) -> StrategyResult:
    """One GPU, one server holding every model it can, LRU eviction under pressure."""
    res = StrategyResult(name=f"onprem-shared-lru ({vram_budget_gb:.0f} GB)", gpu_count=1)
    loaded: dict[str, float] = {}  # model -> last_used timestamp
    busy_until = {n: 0.0 for n in CATALOG}
    for req in requests:
        spec = CATALOG[req.model]
        cold = False
        if req.model not in loaded:
            # evict least recently used until the new model fits
            while sum(CATALOG[m].vram_gb for m in loaded) + spec.vram_gb > vram_budget_gb:
                lru = min(loaded, key=loaded.get)
                del loaded[lru]
                res.evictions += 1
            res.model_loads += 1
            cold = True
            # a resident server reloads weights from local disk (seconds),
            # not through a cold container pulling them over the network
            start = req.t + spec.local_load_s
        else:
            start = max(req.t, busy_until[req.model])
        loaded[req.model] = req.t
        finish = start + spec.service_s
        busy_until[req.model] = finish
        res.busy_gpu_s += spec.service_s
        res.record(req, finish - req.t + NETWORK_LATENCY_S, cold)
    res.cost_usd = window_s * ONPREM_RATE_PER_GPU_HR / 3600.0
    return res


def edge_on_device(requests: list[Request], window_s: float) -> StrategyResult:
    """Quantized models on the user's device. Narrow coverage, zero marginal cost."""
    res = StrategyResult(name="edge-on-device", gpu_count=0)
    for req in requests:
        spec = CATALOG[req.model]
        if not spec.edge_ok:
            res.unserved.append(req)
            continue
        res.record(req, spec.service_s * EDGE_SLOWDOWN)  # no network, no queue
    return res


def run_all(requests: list[Request], window_s: float) -> list[StrategyResult]:
    return [
        serverless(requests, window_s, keep_warm=False),
        serverless(requests, window_s, keep_warm=True),
        onprem_dedicated(requests, window_s),
        onprem_shared_lru(requests, window_s),
        edge_on_device(requests, window_s),
    ]
