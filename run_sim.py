#!/usr/bin/env python3
"""Run the deployment comparison end to end.

Usage:
    python run_sim.py [--window-hours H] [--vram-budget GB] [--seed N]
"""

import argparse

from deployment_sim import metrics, report, strategies, workload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--window-hours", type=float, default=2.0)
    ap.add_argument("--vram-budget", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    cfg = workload.WorkloadConfig(window_s=args.window_hours * 3600.0, seed=args.seed)
    requests = workload.generate(cfg)

    results = [
        strategies.serverless(requests, cfg.window_s, keep_warm=False),
        strategies.serverless(requests, cfg.window_s, keep_warm=True),
        strategies.onprem_dedicated(requests, cfg.window_s),
        strategies.onprem_shared_lru(requests, cfg.window_s, args.vram_budget),
        strategies.edge_on_device(requests, cfg.window_s),
    ]
    summaries = [metrics.summarize(r, cfg.window_s) for r in results]
    print(report.render(summaries, cfg.window_s, len(requests)))
    print(report.INSIGHTS)


if __name__ == "__main__":
    main()
