"""Integration tests for Phase 55.2 (Rev 2) `CausalDepGraphV53` & `DepGraphAwareCausalAgentV53`."""

import hashlib
import json
import pathlib
import random
import unittest

from dkb_sdk import (
    build_multistep_shared_tool_env_v39,
    StrictBlackBoxEnvProxyV40,
    EquivalenceStoreV41,
    UnifiedCausalTransferAgentV41,
    learn_param_laws_blackbox_v41,
)
from dkb_sdk.causal_dep_graph_v53 import CausalDepGraphV53, DepGraphAwareCausalAgentV53


class TestPhase53_2DepGraphIntegration(unittest.TestCase):
    def test_01_continuous_12_perturbations_with_cycles_spurious_edges_lifo_rollbacks_and_revalidation(self) -> None:
        g = CausalDepGraphV53()
        g.register_law("L_a", ["p0"], [], ["p1"], ["p0"], env_constraints=["c_a"])
        g.register_law("L_b", ["p1"], [], ["p2"], ["p1"], env_constraints=["c_b"])
        g.register_law("L_c", ["p2"], [], ["p1"], ["p2"], env_constraints=["c_c"])
        g.register_law("L_safe_iso", ["q0"], [], ["q1"], ["q0"], env_constraints=["c_q"])
        g.add_dependency_edge("L_a", "L_safe_iso", verified=False)

        g.register_action_binding("act_a", "L_a", {"?v0": "x1"})
        g.register_action_binding("act_b", "L_b", {"?v0": "x1"})
        g.register_action_binding("act_iso", "L_safe_iso", {"?v0": "y9"})
        g.register_failure_cache("act_iso", "sq0")

        for step in range(12):
            if step % 3 == 0:
                tx = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c_a", reason=f"pert_{step}")
                self.assertEqual(g.laws["L_safe_iso"].status, "VERIFIED")
                self.assertIn("act_iso", g.action_bindings)
                self.assertIn("act_iso", g.failure_cache)
                self.assertGreaterEqual(len(tx.impact.spurious_edges_blocked), 1)
                if step % 6 == 0:
                    self.assertTrue(g.rollback_repair(tx.tx_id))
                    self.assertEqual(g.laws["L_a"].status, "VERIFIED")
                else:
                    g.revalidate_law("L_a", passed=True, evidence=f"reval_{step}")
                    g.revalidate_law("L_b", passed=True, evidence=f"reval_{step}")
                    g.revalidate_law("L_c", passed=True, evidence=f"reval_{step}")
                    g.register_action_binding("act_a", "L_a", {"?v0": "x1"})
                    g.register_action_binding("act_b", "L_b", {"?v0": "x1"})
            elif step % 3 == 1:
                g.apply_minimal_repair("ACTION_SLOT_SWAP", "act_b", reason=f"swap_{step}")
                self.assertEqual(g.laws["L_b"].status, "VERIFIED")
                self.assertIn("act_iso", g.action_bindings)
                g.register_action_binding("act_b", "L_b", {"?v0": "x1"})
            else:
                g.apply_minimal_repair("OBJECT_DRIFT", "x1", reason=f"obj_{step}")
                self.assertIn("act_iso", g.action_bindings)
                g.register_action_binding("act_a", "L_a", {"?v0": "x1"})
                g.register_action_binding("act_b", "L_b", {"?v0": "x1"})

        self.assertEqual(g.laws["L_safe_iso"].status, "VERIFIED")
        self.assertIn("act_iso", g.action_bindings)
        self.assertIn("act_iso", g.failure_cache)

    def test_02_head_to_head_40group_dynamic_with_graph_agent_consistency_and_post_eviction_count(self) -> None:
        tr_px = StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39("tr_532", 1, random.Random(5200), False, False, False))
        laws, _ = learn_param_laws_blackbox_v41(tr_px, "L41")
        st_c = EquivalenceStoreV41()
        for lw in laws:
            st_c.param_laws[lw.law_id] = lw

        v41_tot, v53_tot = 0, 0
        v41_sol, v53_sol = 0, 0
        fail_cache_after_evict = 0
        consistency_checks = 0
        repairs_total = 0
        for g in range(40):
            for mode in ("v41", "v53"):
                raw = build_multistep_shared_tool_env_v39(f"cmp40_{mode}_{g}", 7, random.Random(85000 + g), True, True, True)
                px = StrictBlackBoxEnvProxyV40(raw)
                rng_sw = random.Random(95000 + g)
                done_s = set()

                def _hook(_e, si: int) -> None:
                    if si in (10, 24, 38) and si not in done_s:
                        done_s.add(si)
                        a0, a1 = rng_sw.sample(list(raw.action_space), 2)
                        raw._operators[a0], raw._operators[a1] = raw._operators[a1], raw._operators[a0]

                if mode == "v41":
                    ag = UnifiedCausalTransferAgentV41(st_c, seed=52 + g, use_hist_classes=True, repair_mode="local")
                    r = ag.solve_task_v41(px, max_steps_per_stage=180, shift_hook=_hook)
                    v41_tot += r["total_interactions"]
                    v41_sol += int(r["solved"])
                else:
                    ag53 = DepGraphAwareCausalAgentV53(st_c, seed=52 + g, use_hist_classes=True)
                    r = ag53.solve_task_v53_depgraph(px, max_steps_per_stage=180, shift_hook=_hook)
                    v53_tot += r["total_interactions"]
                    v53_sol += int(r["solved"])
                    fail_cache_after_evict += ag53.stats["unaffected_fail_cache_preserved_after_eviction"]
                    consistency_checks += ag53.stats["graph_agent_consistency_checks_passed"]
                    repairs_total += ag53.stats["depgraph_repairs"]

        self.assertEqual(v41_sol, 40)
        self.assertEqual(v53_sol, 40)
        self.assertEqual(consistency_checks, repairs_total, "Graph-agent consistency MUST pass on EVERY repair!")
        self.assertGreater(fail_cache_after_evict, 0)
        self.assertLessEqual(v53_tot, v41_tot)

    def test_03_all_122_original_v41_files_remain_byte_identical(self) -> None:
        root = pathlib.Path(__file__).resolve().parent
        m41 = json.loads((root / "MANIFEST_SHA256_V41.json").read_text(encoding="utf-8"))
        self.assertEqual(len(m41["files"]), 122)
        for rel, meta in m41["files"].items():
            p = root / rel
            self.assertTrue(p.exists(), f"Missing v41 file: {rel}")
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), meta["sha256"], f"Modified v41 file: {rel}")


if __name__ == "__main__":
    unittest.main()
