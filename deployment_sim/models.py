"""Model catalog.

A small-model stack for a search/extraction pipeline: an embedder, a reranker,
an extractor, and a small generator. Each entry records what deployment
actually cares about:

- vram_gb:       resident footprint once loaded
- load_s:        serverless cold start: container spin-up plus pulling the
                 weights over the network (up to ~90 s for the largest model
                 here)
- local_load_s:  what a resident multi-model server pays to (re)load the same
                 weights from local NVMe into VRAM after an eviction --
                 seconds, not tens of seconds
- service_s:     per-request compute time once the model is resident
- edge_ok:       whether a quantized build of the model is small enough to
                 run on a user device NPU/CPU (edge serves one narrow task,
                 not a full pipeline)
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    vram_gb: float
    load_s: float
    local_load_s: float
    service_s: float
    edge_ok: bool
    # relative request rate (requests/minute at baseline traffic)
    base_rpm: float


CATALOG: dict[str, ModelSpec] = {
    m.name: m
    for m in [
        ModelSpec("embedder", vram_gb=2.0, load_s=8.0, local_load_s=1.0,
                  service_s=0.012, edge_ok=True, base_rpm=90.0),
        ModelSpec("reranker", vram_gb=4.0, load_s=15.0, local_load_s=2.0,
                  service_s=0.045, edge_ok=True, base_rpm=60.0),
        ModelSpec("extractor", vram_gb=6.0, load_s=25.0, local_load_s=3.0,
                  service_s=0.080, edge_ok=False, base_rpm=8.0),
        ModelSpec("generator", vram_gb=14.0, load_s=90.0, local_load_s=7.0,
                  service_s=0.900, edge_ok=False, base_rpm=12.0),
    ]
}

TOTAL_VRAM_GB = sum(m.vram_gb for m in CATALOG.values())
