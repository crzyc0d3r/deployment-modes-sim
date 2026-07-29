"""Sanity tests for the deployment simulator."""

import unittest

from deployment_sim import metrics, strategies, workload
from deployment_sim.models import CATALOG


class TestSim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = workload.WorkloadConfig(seed=7)
        cls.requests = workload.generate(cls.cfg)
        cls.window = cls.cfg.window_s

    def test_workload_covers_all_models(self):
        seen = {r.model for r in self.requests}
        self.assertEqual(seen, set(CATALOG))
        self.assertGreater(len(self.requests), 500)

    def test_dedicated_has_no_cold_starts(self):
        res = strategies.onprem_dedicated(self.requests, self.window)
        self.assertEqual(res.cold_starts, 0)
        self.assertEqual(len(res.served), len(self.requests))

    def test_scale_to_zero_pays_cold_starts_but_less_money(self):
        s0 = strategies.serverless(self.requests, self.window, keep_warm=False)
        warm = strategies.serverless(self.requests, self.window, keep_warm=True)
        self.assertGreater(s0.cold_starts, 0)
        self.assertEqual(warm.cold_starts, 0)
        self.assertLess(s0.cost_usd, warm.cost_usd)
        # cold starts show up in the tail: worst case includes a full weight pull
        p99_s0 = metrics.summarize(s0, self.window).p99_ms
        p99_warm = metrics.summarize(warm, self.window).p99_ms
        self.assertGreaterEqual(p99_s0, p99_warm)
        max_s0 = max(s.latency_s for s in s0.served)
        max_warm = max(s.latency_s for s in warm.served)
        self.assertGreater(max_s0, max_warm)
        self.assertGreater(max_s0, 25.0)  # at least one real weight pull in the tail

    def test_shared_lru_evicts_under_pressure_and_respects_budget(self):
        budget = 20.0
        res = strategies.onprem_shared_lru(self.requests, self.window, budget)
        self.assertGreater(res.evictions, 0)
        self.assertGreater(res.model_loads, len(CATALOG))  # reloads happened
        self.assertEqual(res.gpu_count, 1)
        # generous budget -> exactly one load per model, no evictions
        roomy = strategies.onprem_shared_lru(self.requests, self.window, 100.0)
        self.assertEqual(roomy.evictions, 0)
        self.assertEqual(roomy.model_loads, len(CATALOG))

    def test_shared_lru_is_cheaper_than_dedicated(self):
        shared = strategies.onprem_shared_lru(self.requests, self.window)
        dedicated = strategies.onprem_dedicated(self.requests, self.window)
        self.assertLess(shared.cost_usd, dedicated.cost_usd)

    def test_edge_partial_coverage_and_free(self):
        res = strategies.edge_on_device(self.requests, self.window)
        self.assertGreater(len(res.unserved), 0)
        self.assertGreater(len(res.served), 0)
        self.assertEqual(res.cost_usd, 0.0)
        served_models = {s.request.model for s in res.served}
        self.assertTrue(all(CATALOG[m].edge_ok for m in served_models))

    def test_percentiles_ordered(self):
        res = strategies.serverless(self.requests, self.window, keep_warm=False)
        s = metrics.summarize(res, self.window)
        self.assertLessEqual(s.p50_ms, s.p95_ms)
        self.assertLessEqual(s.p95_ms, s.p99_ms)


if __name__ == "__main__":
    unittest.main()
