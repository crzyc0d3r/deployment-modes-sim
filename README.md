# deployment-modes-sim

A deterministic simulator that runs one multi-model workload through five
deployment strategies — serverless (scale-to-zero and keep-warm), on-prem
(dedicated GPUs and a shared multi-model server), and edge — and compares
what each one actually costs you: latency, cold starts, money, and coverage.

## Why

Serverless, on-prem, and edge are three different answers to the same
question — *where does the model run?* — and each one charges a different
currency:

- **Serverless** only turns a machine on when a request arrives. You pay
  nothing while idle, but the weights leave memory with the container, so the
  next request after a quiet gap pulls gigabytes back before it can answer —
  up to ~90 s for even a small generator. A reranker in the middle of a
  search pipeline cannot spend that long waking up, so teams pin instances
  warm… and are back to paying for idle GPUs at premium rates.
- **On-prem** keeps the engine running inside your own network: no cold
  starts, flat hourly rate. The catch is serving-engine behavior: typical
  engines assume they own the card (vLLM pre-allocates ~90% of VRAM at
  startup; HuggingFace TEI takes one `model-id` per process), so four small
  models end up renting four GPUs to run what one could hold. Whether on-prem
  is cheap or just differently expensive is decided by the serving engine,
  not the card.
- **A shared multi-model server** — the pattern behind the
  [Superlinked Inference Engine](https://github.com/superlinked/sie) — holds
  all the models behind one process, loads each on first use, and evicts the
  least recently used one when VRAM runs short. One card, occasional reload
  latency, full pipeline coverage.
- **Edge** runs a quantized build on the user's own NPU/CPU: zero network
  hop, zero marginal cost, works offline — but only for the narrow tasks
  that survive shrinking.

This simulator makes those tradeoffs measurable instead of rhetorical: same
request stream, five strategies, one comparison table.

## Code map

| File | Responsibility |
|---|---|
| `deployment_sim/models.py` | Model catalog: VRAM footprint, weight-load time (the cold start), per-request service time, edge eligibility, baseline traffic rate |
| `deployment_sim/workload.py` | Deterministic bursty workload: per-model Poisson arrivals with burst windows and sparse quiet gaps (the gaps are what make scale-to-zero interesting) |
| `deployment_sim/strategies.py` | The five strategies. Serverless instances track warm windows and billed seconds; the shared server tracks a VRAM budget with LRU eviction; edge filters by eligibility |
| `deployment_sim/metrics.py` | Latency percentiles, coverage, cost per 1k requests, GPU utilization |
| `deployment_sim/report.py` | Formatted comparison table plus a plain-English reading of the numbers |
| `run_sim.py` | CLI entry point: generate workload → run all strategies → print report |
| `tests/test_sim.py` | Sanity checks: dedicated never cold-starts, scale-to-zero is cheaper than keep-warm but pays for it in tail latency, LRU respects the VRAM budget and evicts under pressure, edge coverage is partial and free |

How the pieces fit: `workload` produces one time-ordered request stream;
every strategy in `strategies` consumes the *same* stream and returns a
`StrategyResult`; `metrics` reduces each result to a `Summary`; `report`
renders them side by side.

```mermaid
flowchart LR
    W[workload.py<br/>bursty request stream] --> S1[serverless<br/>scale-to-zero]
    W --> S2[serverless<br/>keep-warm]
    W --> S3[onprem<br/>dedicated GPUs]
    W --> S4[onprem shared<br/>LRU server]
    W --> S5[edge<br/>on-device]
    S1 & S2 & S3 & S4 & S5 --> M[metrics.py<br/>percentiles, cost, coverage]
    M --> R[report.py<br/>comparison table]
    subgraph shared server internals
        S4 --> L{model loaded?}
        L -- no --> E[evict LRU until it fits<br/>then pay load_s]
        L -- yes --> Q[serve from residency]
    end
```

## Run it

```bash
python run_sim.py                       # 2-hour window, 20 GB shared budget
python run_sim.py --window-hours 6      # longer window
python run_sim.py --vram-budget 26      # budget big enough: evictions vanish
python -m pytest tests/ -q              # or: python -m unittest discover tests
```

No dependencies beyond the Python 3.10+ standard library.

## Modeling notes (kept honest)

- Requests for the same model are served serially per instance; distinct
  models contend for VRAM residency, not for compute. Cold starts, warm
  windows, billing intervals, and LRU eviction are modeled exactly; intra-GPU
  compute contention is not.
- Serverless cold starts pay `load_s` (container spin-up + pulling weights
  over the network, up to 90 s); the shared resident server pays only
  `local_load_s` (reloading from local NVMe, single-digit seconds) when a
  previously evicted model is requested again. That asymmetry is why an
  eviction is an inconvenience while a serverless cold start is an outage.
- Prices ($4.50/GPU-h serverless, $2.50/GPU-h on-prem), the 120 s idle
  timeout, and the 60 ms network hop are constants in `strategies.py` — edit
  them to match your provider.
- The default catalog (2 + 4 + 6 + 14 = 26 GB of models vs a 20 GB shared
  budget) is chosen so eviction pressure actually occurs.

## References

- [Superlinked Inference Engine (SIE)](https://github.com/superlinked/sie) — open-source multi-model server with on-demand loading and LRU eviction
- [vLLM](https://github.com/vllm-project/vllm) and [HuggingFace TEI](https://github.com/huggingface/text-embeddings-inference) — the single-model serving engines whose GPU-ownership assumptions motivate the shared-server pattern
