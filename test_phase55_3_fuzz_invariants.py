"""Phase 55.3 Invariant Fuzz Suite — 2,000 deterministic random sequences (50,000 operations) on CausalDepGraphV53.

Verifies 4 safety invariants across every single operation:
  1. Monotonic law versions (never decrease).
  2. Terminal REVOKED state can ONLY be exited via evidenced `register_law` (transitioning to NEEDS_REVALIDATION).
  3. Any rejected `rollback_repair` leaves graph state (`laws`, `action_bindings`, `failure_cache`, `_active_tx_stack`) 100% unchanged.
  4. No restored binding in `action_bindings` after a successful `rollback_repair` ever points to a missing or REVOKED law (Counterexample G).
"""

import copy
import random
import unittest

from dkb_sdk.causal_dep_graph_v53 import CausalDepGraphV53


class TestPhase55_3DepGraphFuzzInvariants(unittest.TestCase):
    def test_01_2000_sequences_50000_ops_zero_invariant_violations(self) -> None:
        rng = random.Random(55301)
        law_ids = ["L0", "L1", "L2", "L3"]
        action_ids = ["a0", "a1", "a2", "a3"]
        constraints = ["c0", "c1"]

        total_ops = 0
        for _seq in range(2000):
            g = CausalDepGraphV53()
            for i, lid in enumerate(law_ids):
                g.register_law(lid, [f"p{i}"], [], [f"p{i+1}"], [f"p{i}"], env_constraints=[constraints[i % 2]])
            prev_versions = {lid: g.laws[lid].version for lid in law_ids}
            prev_statuses = {lid: g.laws[lid].status for lid in law_ids}

            for _step in range(25):
                total_ops += 1
                op = rng.choice(["repair_env", "repair_swap", "revalidate", "reregister", "rollback", "finalize", "bind", "fail"])

                if op == "repair_env":
                    g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", rng.choice(constraints), reason="fuzz")
                elif op == "repair_swap":
                    g.apply_minimal_repair("ACTION_SLOT_SWAP", rng.choice(action_ids), reason="fuzz_swap")
                elif op == "revalidate":
                    lid = rng.choice(law_ids)
                    passed = rng.choice([True, False])
                    try:
                        g.revalidate_law(lid, passed=passed, evidence="fuzz_ev")
                    except PermissionError:
                        self.assertEqual(g.laws[lid].status, "REVOKED")
                elif op == "reregister":
                    lid = rng.choice(law_ids)
                    ev = "fuzz_rereg_ev" if rng.random() < 0.7 else ""
                    try:
                        g.register_law(lid, ["p_new"], [], ["q_new"], ["p_new"], env_constraints=[rng.choice(constraints)], re_register_evidence=ev)
                    except ValueError:
                        self.assertEqual(g.laws[lid].status, "REVOKED")
                elif op == "bind":
                    aid = rng.choice(action_ids)
                    lid = rng.choice(law_ids)
                    if g.laws[lid].status != "REVOKED":
                        g.register_action_binding(aid, lid, {"?o": f"obj_{aid}"})
                elif op == "fail":
                    g.register_failure_cache(rng.choice(action_ids), f"s{rng.randint(0, 3)}")
                elif op == "finalize":
                    if g._active_tx_stack:
                        tx_id = g._active_tx_stack[-1]
                        self.assertTrue(g.finalize_tx(tx_id, reason="fuzz_finalize"))
                elif op == "rollback":
                    if g._active_tx_stack:
                        tx_id = rng.choice(list(g.tx_history.keys()))
                        snap_laws = {k: (v.status, v.version, v.pre_preds) for k, v in g.laws.items()}
                        snap_binds = {k: (v.law_id, dict(v.var_binding)) for k, v in g.action_bindings.items()}
                        snap_fail = {k: set(v) for k, v in g.failure_cache.items()}
                        snap_stack = list(g._active_tx_stack)
                        try:
                            ok = g.rollback_repair(tx_id)
                            if ok:
                                # Invariant 4: No binding points to REVOKED/missing law after successful rollback!
                                for aid, ab in g.action_bindings.items():
                                    self.assertIn(ab.law_id, g.laws)
                                    self.assertNotEqual(g.laws[ab.law_id].status, "REVOKED")
                        except ValueError:
                            # Invariant 3: Rejected rollback leaves entire graph state 100% unchanged!
                            cur_laws = {k: (v.status, v.version, v.pre_preds) for k, v in g.laws.items()}
                            cur_binds = {k: (v.law_id, dict(v.var_binding)) for k, v in g.action_bindings.items()}
                            cur_fail = {k: set(v) for k, v in g.failure_cache.items()}
                            self.assertEqual(cur_laws, snap_laws)
                            self.assertEqual(cur_binds, snap_binds)
                            self.assertEqual(cur_fail, snap_fail)
                            self.assertEqual(g._active_tx_stack, snap_stack)

                # Check Invariants 1 & 2 after EVERY step
                for lid in law_ids:
                    cur = g.laws[lid]
                    self.assertGreaterEqual(cur.version, prev_versions[lid], f"Version regressed for {lid}")
                    if prev_statuses[lid] == "REVOKED" and cur.status != "REVOKED":
                        self.assertEqual(cur.status, "NEEDS_REVALIDATION", f"REVOKED exited to {cur.status} instead of NEEDS_REVALIDATION")
                        self.assertEqual(op, "reregister")
                    prev_versions[lid] = cur.version
                    prev_statuses[lid] = cur.status

        self.assertEqual(total_ops, 50000)


if __name__ == "__main__":
    unittest.main()
