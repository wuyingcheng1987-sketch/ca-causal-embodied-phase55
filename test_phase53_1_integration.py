"""Integration & regression test suite for Phase 53.1 baseline on untouched dkb_sdk v41.0.0."""

import random
import unittest

import dkb_sdk
from dkb_sdk import (
    build_multistep_shared_tool_env_v39,
    StrictBlackBoxEnvProxyV40,
    EquivalenceStoreV41,
    UnifiedCausalTransferAgentV41,
    learn_param_laws_blackbox_v41,
    build_binary_relation_env_v41,
    run_math_benchmarks_v41,
    run_p0_v41_safety_checks,
)


class TestPhase53_1IntegrationAndRegression(unittest.TestCase):
    def test_01_v41_version_and_deterministic_4obj_regression(self) -> None:
        self.assertEqual(dkb_sdk.__version__, "41.0.0")
        tr_px = StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39("tr2_p52", 1, random.Random(5200), False, False, False))
        laws, _ = learn_param_laws_blackbox_v41(tr_px, "L41")
        st_c, st_a = EquivalenceStoreV41(), EquivalenceStoreV41()
        for lw in laws:
            st_c.param_laws[lw.law_id] = lw

        a4, c4 = 0, 0
        for i in range(60):
            px_a = StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39(f"4_objects_{i}", 3, random.Random(71000 + i), True, True, True))
            px_c = StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39(f"4_objects_{i}", 3, random.Random(71000 + i), True, True, True))
            a4 += UnifiedCausalTransferAgentV41(st_a, seed=52 + i, use_hist_classes=False).solve_task_v41(px_a, max_steps_per_stage=120)["total_interactions"]
            c4 += UnifiedCausalTransferAgentV41(st_c, seed=52 + i, use_hist_classes=True).solve_task_v41(px_c, max_steps_per_stage=120)["total_interactions"]
        self.assertEqual(a4, 1533)
        self.assertEqual(c4, 1084)

    def test_02_v41_deterministic_binary_relation_regression(self) -> None:
        br_tr = StrictBlackBoxEnvProxyV40(build_binary_relation_env_v41("br_tr", 1, random.Random(5201), rename=False))
        br_laws, _ = learn_param_laws_blackbox_v41(br_tr, "BR41")
        st_br, st_a = EquivalenceStoreV41(), EquivalenceStoreV41()
        for lw in br_laws:
            st_br.param_laws[lw.law_id] = lw
        ba, bc = 0, 0
        for i in range(40):
            px_a = StrictBlackBoxEnvProxyV40(build_binary_relation_env_v41(f"br8_{i}", 7, random.Random(81000 + i), rename=True))
            px_c = StrictBlackBoxEnvProxyV40(build_binary_relation_env_v41(f"br8_{i}", 7, random.Random(81000 + i), rename=True))
            ba += UnifiedCausalTransferAgentV41(st_a, seed=52 + i, use_hist_classes=False).solve_task_v41(px_a, max_steps_per_stage=160)["total_interactions"]
            bc += UnifiedCausalTransferAgentV41(st_br, seed=52 + i, use_hist_classes=True).solve_task_v41(px_c, max_steps_per_stage=160)["total_interactions"]
        self.assertEqual(ba, 758)
        self.assertEqual(bc, 659)

    def test_03_v41_math_revocation_and_shared_env_concurrency_regression(self) -> None:
        m = run_math_benchmarks_v41(seed=53101)
        self.assertTrue(m["p0_section19_v41_all_unified_revocation_passed"])
        self.assertEqual(m["random_100_rules_errors"], 0)
        s = run_p0_v41_safety_checks()
        self.assertTrue(s["all_passed"])
        self.assertTrue(s["section22_shared_env_multi_executor_exact_one"])


if __name__ == "__main__":
    unittest.main()
