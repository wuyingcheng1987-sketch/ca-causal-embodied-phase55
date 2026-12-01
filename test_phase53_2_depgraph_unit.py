"""Unit tests for Phase 55.2 (Rev 4) `CausalDepGraphV53` — includes regression tests for ALL Claude Counterexamples 3–6 and A–F."""

import unittest

from dkb_sdk.causal_dep_graph_v53 import CausalDepGraphV53


class TestPhase53_2DepGraphUnit(unittest.TestCase):
    def test_01_shared_partial_preconditions_and_disjoint_preservation(self) -> None:
        g = CausalDepGraphV53()
        g.register_law("L_unlock", ["locked"], [], ["ready"], ["locked"], env_constraints=["tool_power"])
        g.register_law("L_prep", ["ready", "raw"], ["locked"], ["prepped"], ["raw"], env_constraints=["friction"])
        g.register_law("L_finish", ["ready", "prepped"], ["locked"], ["done"], ["prepped"], env_constraints=["align"])
        g.register_law("L_unrelated", ["light_off"], [], ["light_on"], ["light_off"], env_constraints=["switch"])

        g.register_action_binding("act_u", "L_unlock", {"?v0": "tool"})
        g.register_action_binding("act_p", "L_prep", {"?v0": "tool", "?v1": "obj1"})
        g.register_action_binding("act_f", "L_finish", {"?v0": "tool", "?v1": "obj1"})
        g.register_action_binding("act_l", "L_unrelated", {"?v0": "lamp"})
        g.register_failure_cache("act_p", "s0")
        g.register_failure_cache("act_l", "s_lamp")

        tx = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "friction", reason="surface_wet")
        self.assertEqual(tx.impact.direct_laws, ("L_prep",))
        self.assertEqual(tx.impact.downstream_laws, ("L_finish",))
        self.assertEqual(g.laws["L_prep"].status, "INVALIDATED")
        self.assertEqual(g.laws["L_finish"].status, "NEEDS_REVALIDATION")
        self.assertEqual(g.laws["L_unlock"].status, "VERIFIED")
        self.assertEqual(g.laws["L_unrelated"].status, "VERIFIED")
        self.assertIn("act_u", g.action_bindings)
        self.assertIn("act_l", g.action_bindings)
        self.assertIn("act_l", g.failure_cache)
        self.assertNotIn("act_p", g.action_bindings)
        self.assertNotIn("act_p", g.failure_cache)

    def test_02_cyclic_dependencies_and_counterexample4_diamond_dag(self) -> None:
        """True cycle (L_on <-> L_off) -> cycle_detected=True;
        Claude Counterexample 4 (Diamond DAG A->B, A->C, B->D, C->D) -> cycle_detected=False!"""
        g_cyc = CausalDepGraphV53()
        g_cyc.register_law("L_on", ["off"], [], ["on"], ["off"], env_constraints=["relay"])
        g_cyc.register_law("L_off", ["on"], [], ["off"], ["on"], env_constraints=["relay_2"])
        g_cyc.register_law("L_iso", ["dry"], [], ["wet"], ["dry"], env_constraints=["valve"])
        imp_c = g_cyc.identify_affected("ENV_CONSTRAINT_CHANGE", "relay")
        self.assertTrue(imp_c.cycle_detected)
        self.assertEqual(imp_c.unaffected_laws, ("L_iso",))

        # Counterexample 4: Acyclic Diamond DAG
        g_dag = CausalDepGraphV53()
        g_dag.register_law("A", ["p0"], [], ["p_b", "p_c"], ["p0"], env_constraints=["c_a"])
        g_dag.register_law("B", ["p_b"], [], ["p_d1"], ["p_b"])
        g_dag.register_law("C", ["p_c"], [], ["p_d2"], ["p_c"])
        g_dag.register_law("D", ["p_d1", "p_d2"], [], ["p_end"], ["p_d1", "p_d2"])
        imp_d = g_dag.identify_affected("ENV_CONSTRAINT_CHANGE", "c_a")
        self.assertFalse(imp_d.cycle_detected, "Acyclic diamond DAG MUST NOT report cycle_detected=True!")
        self.assertEqual(imp_d.direct_laws, ("A",))
        self.assertEqual(imp_d.downstream_laws, ("B", "C", "D"))

    def test_03_counterexample_spurious_unverified_edge_blocked(self) -> None:
        g = CausalDepGraphV53()
        g.register_law("L_cup", ["cup_raw"], [], ["cup_moved"], ["cup_raw"], env_constraints=["tilt_limit"])
        g.register_law("L_book", ["book_raw"], [], ["book_moved"], ["book_raw"], env_constraints=["clamp_force"])
        g.register_action_binding("act_book", "L_book", {"?v0": "book1"})
        g.add_dependency_edge("L_cup", "L_book", verified=False)

        tx = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "tilt_limit", reason="cup_spilled")
        self.assertEqual(g.laws["L_cup"].status, "INVALIDATED")
        self.assertEqual(g.laws["L_book"].status, "VERIFIED")
        self.assertIn("act_book", g.action_bindings)
        self.assertEqual(len(tx.impact.spurious_edges_blocked), 1)

    def test_04_p0_counterexample3_strict_lifo_rollback_and_counterexample5_state_transitions(self) -> None:
        """Claude P0 Counterexample 3: Non-LIFO rollback MUST raise ValueError (never silently replay tx1)!
        Claude P1 Counterexample 5: REVOKED is terminal & empty evidence MUST raise ValueError!"""
        g = CausalDepGraphV53()
        g.register_law("L1", ["a"], [], ["b"], ["a"], env_constraints=["c1"])
        g.register_law("L2", ["x"], [], ["y"], ["x"], env_constraints=["c2"])

        tx1 = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c1", reason="drift1")
        tx2 = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c2", reason="drift2")

        # Non-LIFO rollback of tx1 while tx2 is active MUST raise ValueError!
        with self.assertRaises(ValueError):
            g.rollback_repair(tx1.tx_id)
        # States remain intact after rejected non-LIFO rollback
        self.assertEqual(g.laws["L1"].status, "INVALIDATED")
        self.assertEqual(g.laws["L2"].status, "INVALIDATED")

        # Strict LIFO rollback: tx2 first, then tx1 -> both cleanly restored!
        self.assertTrue(g.rollback_repair(tx2.tx_id))
        self.assertEqual(g.laws["L2"].status, "VERIFIED")
        self.assertEqual(g.laws["L1"].status, "INVALIDATED")
        self.assertTrue(g.rollback_repair(tx1.tx_id))
        self.assertEqual(g.laws["L1"].status, "VERIFIED")
        self.assertFalse(g.rollback_repair(tx1.tx_id))

        # Counterexample 5: Empty evidence rejected & REVOKED cannot be revived via revalidate_law!
        with self.assertRaises(ValueError):
            g.revalidate_law("L1", passed=True, evidence="   ")
        self.assertEqual(g.revalidate_law("L1", passed=False, evidence="failed_empirical_check"), "REVOKED")
        with self.assertRaises(PermissionError):
            g.revalidate_law("L1", passed=True, evidence="attempted_revival")

    def test_05_counterexample6_duplicate_law_reregister_cleans_stale_indices(self) -> None:
        """Claude P2 Counterexample 6: Re-registering `L1` with new predicates MUST purge old `_pred_to_laws` & `_constraint_to_laws`!"""
        g = CausalDepGraphV53()
        g.register_law("L1", ["old_pred"], [], ["old_eff"], ["old_pred"], env_constraints=["old_c"])
        # Re-register L1 with completely new predicates & constraints
        g.register_law("L1", ["new_pred"], [], ["new_eff"], ["new_pred"], env_constraints=["new_c"])

        imp_old_p = g.identify_affected("PRED_DRIFT", "old_pred")
        imp_old_c = g.identify_affected("ENV_CONSTRAINT_CHANGE", "old_c")
        self.assertEqual(imp_old_p.direct_laws, (), "Stale old_pred index MUST be purged on re-registration!")
        self.assertEqual(imp_old_c.direct_laws, (), "Stale old_c index MUST be purged on re-registration!")

        imp_new_p = g.identify_affected("PRED_DRIFT", "new_pred")
        self.assertEqual(imp_new_p.direct_laws, ("L1",))

    def test_06_object_drift_and_action_slot_swap_precision(self) -> None:
        g = CausalDepGraphV53()
        g.register_law("L_move", ["at_a"], [], ["at_b"], ["at_a"])
        g.register_action_binding("act_obj1", "L_move", {"?v0": "obj1"})
        g.register_action_binding("act_obj2", "L_move", {"?v0": "obj2"})
        g.register_failure_cache("act_obj1", "s1")
        g.register_failure_cache("act_obj2", "s2")

        tx_o = g.apply_minimal_repair("OBJECT_DRIFT", "obj1")
        self.assertEqual(tx_o.impact.affected_actions, ("act_obj1",))
        self.assertEqual(g.laws["L_move"].status, "VERIFIED")
        self.assertIn("act_obj2", g.action_bindings)
        self.assertIn("act_obj2", g.failure_cache)



    def test_07_p0_counterexampleA_rollback_preserves_post_repair_writes(self) -> None:
        """Claude Rev 2 P0 Counterexample A: Executing tx -> registering new L3, a7, a9 -> rolling back tx
        MUST restore tx's undone nodes while preserving 100% of post-repair writes (L3, a7, a9)!"""
        g = CausalDepGraphV53()
        g.register_law("L1", ["a"], [], ["b"], ["a"], env_constraints=["c1"])
        g.register_action_binding("act1", "L1", {"?v0": "o1"})
        g.register_failure_cache("act1", "s0")

        tx = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c1", reason="drift1")
        # Post-repair writes that did NOT belong to tx:
        g.register_law("L3", ["p3"], [], ["q3"], ["p3"], env_constraints=["c3"])
        g.register_action_binding("a7", "L3", {"?v0": "o7"})
        g.register_failure_cache("a9", "s9")

        self.assertTrue(g.rollback_repair(tx.tx_id))
        # tx's undone state restored:
        self.assertEqual(g.laws["L1"].status, "VERIFIED")
        self.assertIn("act1", g.action_bindings)
        self.assertIn("act1", g.failure_cache)
        # Post-repair writes MUST survive 100% intact!
        self.assertIn("L3", g.laws)
        self.assertEqual(g.laws["L3"].status, "VERIFIED")
        self.assertIn("a7", g.action_bindings)
        self.assertIn("a9", g.failure_cache)

    def test_08_p2_counterexampleB_reregister_revoked_requires_evidence_and_audit(self) -> None:
        """Claude Rev 2 P2 Counterexample B: Re-registering a REVOKED law requires non-empty evidence,
        forces status=NEEDS_REVALIDATION (NOT VERIFIED), and writes RE_REGISTER_REVOKED_LAW to audit_log!"""
        g = CausalDepGraphV53()
        g.register_law("L1", ["a"], [], ["b"], ["a"])
        self.assertEqual(g.revalidate_law("L1", passed=False, evidence="empirical_fail"), "REVOKED")

        with self.assertRaises(ValueError):
            g.register_law("L1", ["a"], [], ["b"], ["a"])  # empty evidence rejected!

        node = g.register_law("L1", ["a"], [], ["b"], ["a"], re_register_evidence="new_env_proof_v2")
        self.assertEqual(node.status, "NEEDS_REVALIDATION")
        self.assertTrue(any(e.get("event") == "RE_REGISTER_REVOKED_LAW" and e.get("law_id") == "L1" for e in g.audit_log))

    def test_09_p1_counterexampleC_1500_law_chain_no_recursion_error(self) -> None:
        """Claude Rev 2 P1 Counterexample C: 1,500-law chain sharing a constraint MUST NOT raise RecursionError!"""
        g = CausalDepGraphV53()
        for i in range(1500):
            g.register_law(f"LC_{i}", [f"p_{i}"], [], [f"p_{i+1}"], [f"p_{i}"], env_constraints=["shared"])
        imp = g.identify_affected("ENV_CONSTRAINT_CHANGE", "shared")
        self.assertEqual(len(imp.direct_laws), 1500)
        self.assertFalse(imp.cycle_detected)

    def test_10_p2_counterexampleD_consistency_check_enforced_under_python_dash_O(self) -> None:
        """Claude Rev 2 P2 Counterexample D: Graph-agent divergence MUST raise RuntimeError even under `python3 -O`!"""
        import pathlib, subprocess, sys
        root = str(pathlib.Path(__file__).resolve().parent)
        probe = (
            "import random\n"
            "from dkb_sdk import build_multistep_shared_tool_env_v39, StrictBlackBoxEnvProxyV40, EquivalenceStoreV41, learn_param_laws_blackbox_v41\n"
            "from dkb_sdk.causal_dep_graph_v53 import DepGraphAwareCausalAgentV53\n"
            "tr = StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39('trO', 1, random.Random(5200), False, False, False))\n"
            "laws, _ = learn_param_laws_blackbox_v41(tr, 'L41')\n"
            "st = EquivalenceStoreV41()\n"
            "for lw in laws: st.param_laws[lw.law_id] = lw\n"
            "ag = DepGraphAwareCausalAgentV53(st, seed=52)\n"
            "ag.dep_graph.register_action_binding('injected_ghost_bound', laws[0].law_id, {'?v0': 'ghost'})\n"
            "raw = build_multistep_shared_tool_env_v39('teO', 7, random.Random(85000), True, True, True)\n"
            "px = StrictBlackBoxEnvProxyV40(raw)\n"
            "done = set(); rng = random.Random(95000)\n"
            "def hk(_e, si):\n"
            "    if si in (10, 24, 38) and si not in done:\n"
            "        done.add(si); a0, a1 = rng.sample(list(raw.action_space), 2)\n"
            "        raw._operators[a0], raw._operators[a1] = raw._operators[a1], raw._operators[a0]\n"
            "ag.solve_task_v53_depgraph(px, max_steps_per_stage=180, shift_hook=hk)\n"
        )
        res = subprocess.run([sys.executable, "-O", "-c", probe], cwd=root, capture_output=True, text=True)
        self.assertNotEqual(res.returncode, 0, "Consistency check MUST fail under python3 -O when graph diverges!")
        self.assertIn("GRAPH_AGENT_BINDING_DIVERGENCE", res.stderr)


    def test_11_p0_counterexampleE_rollback_cannot_bypass_revoked_terminal_state(self) -> None:
        """Claude Rev 3 P0 Counterexample E: Repair invalidates L -> revalidate_law(L, False) marks L REVOKED ->
        rollback_repair MUST raise ValueError (atomically rejected), keeping L REVOKED with monotonic version!"""
        g = CausalDepGraphV53()
        g.register_law("L", ["a"], [], ["b"], ["a"], env_constraints=["c1"])
        self.assertEqual((g.laws["L"].status, g.laws["L"].version), ("VERIFIED", 1))

        tx = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c1", reason="drift")
        self.assertEqual((g.laws["L"].status, g.laws["L"].version), ("INVALIDATED", 2))

        self.assertEqual(g.revalidate_law("L", passed=False, evidence="empirical_fail"), "REVOKED")
        self.assertEqual((g.laws["L"].status, g.laws["L"].version), ("REVOKED", 3))

        with self.assertRaises(ValueError) as ctx:
            g.rollback_repair(tx.tx_id)
        self.assertIn("ROLLBACK_CONFLICT_LAW_MODIFIED", str(ctx.exception))
        # Terminal REVOKED state and version MUST remain completely intact!
        self.assertEqual((g.laws["L"].status, g.laws["L"].version), ("REVOKED", 3))
        self.assertFalse(tx.rolled_back)
        self.assertTrue(any(e.get("event") == "ROLLBACK_REJECTED_CONFLICT" and e.get("tx_id") == tx.tx_id for e in g.audit_log))
        # REVOKED terminal constraint still enforced on revalidate_law:
        with self.assertRaises(PermissionError):
            g.revalidate_law("L", passed=True, evidence="attempted_revival")

    def test_12_p0_counterexampleF_rollback_rejects_reregistered_law_atomically(self) -> None:
        """Claude Rev 3 P0 Counterexample F: Repair invalidates M1 & M2 -> M2 re-registered with new preconditions
        as NEEDS_REVALIDATION -> rollback_repair MUST atomically reject (leaving BOTH M1 and M2 untouched)!"""
        g = CausalDepGraphV53()
        g.register_law("M1", ["p1"], [], ["q1"], ["p1"], env_constraints=["c_shared"])
        g.register_law("M2", ["p2"], [], ["q2"], ["p2"], env_constraints=["c_shared"])
        g.register_action_binding("act_m1", "M1", {"?v0": "o1"})

        tx = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c_shared", reason="drift")
        self.assertEqual((g.laws["M1"].status, g.laws["M1"].version), ("INVALIDATED", 2))
        self.assertEqual((g.laws["M2"].status, g.laws["M2"].version), ("INVALIDATED", 2))

        g.register_law("M2", ["p2_new"], [], ["q2"], ["p2_new"], env_constraints=["c_shared"], status="NEEDS_REVALIDATION")
        self.assertEqual((g.laws["M2"].status, g.laws["M2"].version), ("NEEDS_REVALIDATION", 3))

        with self.assertRaises(ValueError):
            g.rollback_repair(tx.tx_id)
        # Atomic reject: M2 keeps new preconditions, NEEDS_REVALIDATION, v3; M1 stays INVALIDATED v2; act_m1 not restored!
        self.assertEqual((g.laws["M2"].status, g.laws["M2"].version), ("NEEDS_REVALIDATION", 3))
        self.assertEqual(g.laws["M2"].pre_preds, frozenset(["p2_new"]))
        self.assertEqual((g.laws["M1"].status, g.laws["M1"].version), ("INVALIDATED", 2))
        self.assertNotIn("act_m1", g.action_bindings)
        self.assertFalse(tx.rolled_back)

    def test_13_monotonic_versions_nested_lifo_and_revoked_immunity_on_repair(self) -> None:
        """Verify: (1) law versions strictly increase on rollback (never regress);
        (2) nested LIFO transactions touching the same law roll back cleanly in LIFO order;
        (3) a REVOKED law hit by apply_minimal_repair remains REVOKED (never downgraded)."""
        g = CausalDepGraphV53()
        g.register_law("L1", ["a"], [], ["b"], ["a"], env_constraints=["c1", "c2"])
        g.register_law("L_rev", ["r"], [], ["s"], ["r"], env_constraints=["c1"])
        self.assertEqual(g.revalidate_law("L_rev", passed=False, evidence="permanently_false"), "REVOKED")
        rev_ver_before = g.laws["L_rev"].version

        tx1 = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c1", reason="d1")
        self.assertEqual((g.laws["L1"].status, g.laws["L1"].version), ("INVALIDATED", 2))
        # REVOKED law MUST remain REVOKED and untouched by repair:
        self.assertEqual((g.laws["L_rev"].status, g.laws["L_rev"].version), ("REVOKED", rev_ver_before))

        tx2 = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c2", reason="d2")
        self.assertEqual((g.laws["L1"].status, g.laws["L1"].version), ("INVALIDATED", 3))

        # Roll back tx2 then tx1 in strict LIFO order -> versions strictly monotonic (3 -> 4 -> 5)!
        self.assertTrue(g.rollback_repair(tx2.tx_id))
        self.assertEqual((g.laws["L1"].status, g.laws["L1"].version), ("INVALIDATED", 4))
        self.assertTrue(g.rollback_repair(tx1.tx_id))
        self.assertEqual((g.laws["L1"].status, g.laws["L1"].version), ("VERIFIED", 5))
        self.assertEqual(g.laws["L_rev"].status, "REVOKED")

    def test_14_p1_counterexampleG_rollback_rejects_binding_to_revoked_law(self) -> None:
        """Claude Rev 4 P1 Counterexample G: L bound to a1 -> ACTION_SLOT_SWAP removes a1 ->
        L marked REVOKED -> rollback_repair MUST atomically reject (a1 MUST NOT rebind to REVOKED law L)!"""
        g = CausalDepGraphV53()
        g.register_law("L", ["a"], [], ["b"], ["a"], env_constraints=["c1"])
        g.register_action_binding("a1", "L", {"?v0": "o1"})

        tx = g.apply_minimal_repair("ACTION_SLOT_SWAP", "a1", reason="swap_a1")
        self.assertNotIn("a1", g.action_bindings)
        self.assertEqual(g.revalidate_law("L", passed=False, evidence="empirical_fail"), "REVOKED")

        with self.assertRaises(ValueError) as ctx:
            g.rollback_repair(tx.tx_id)
        self.assertIn("BINDING_TARGET_LAW_REVOKED_OR_MISSING", str(ctx.exception))
        self.assertNotIn("a1", g.action_bindings)
        self.assertEqual(g.laws["L"].status, "REVOKED")
        self.assertFalse(tx.rolled_back)
        self.assertTrue(any(e.get("event") == "ROLLBACK_REJECTED_CONFLICT" and e.get("tx_id") == tx.tx_id for e in g.audit_log))

    def test_15_p2_observationH_finalize_tx_unblocks_lifo_stack(self) -> None:
        """Claude Rev 4 P2 Observation H: tx1, tx2 -> L2 revalidated -> rollback(tx2) conflicts ->
        finalize_tx(tx2, reason) cleanly pops tx2 with audit log, unblocking rollback(tx1)!"""
        g = CausalDepGraphV53()
        g.register_law("L1", ["a"], [], ["b"], ["a"], env_constraints=["c1"])
        g.register_law("L2", ["x"], [], ["y"], ["x"], env_constraints=["c2"])

        tx1 = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c1", reason="d1")
        tx2 = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c2", reason="d2")
        self.assertEqual(g.revalidate_law("L2", passed=True, evidence="confirmed_ok"), "VERIFIED")

        # tx2 rollback fails due to conflict; tx1 rollback blocked by LIFO
        with self.assertRaises(ValueError):
            g.rollback_repair(tx2.tx_id)
        with self.assertRaises(ValueError):
            g.rollback_repair(tx1.tx_id)

        # Empty reason rejected; non-LIFO finalize rejected
        with self.assertRaises(ValueError):
            g.finalize_tx(tx2.tx_id, reason="   ")
        with self.assertRaises(ValueError):
            g.finalize_tx(tx1.tx_id, reason="out_of_order")

        # Finalize top-of-stack tx2 -> unblocks tx1!
        self.assertTrue(g.finalize_tx(tx2.tx_id, reason="superseded_by_revalidation"))
        self.assertTrue(tx2.finalized)
        with self.assertRaises(ValueError) as ctx_fin:
            g.rollback_repair(tx2.tx_id)  # finalized tx MUST explicitly raise ValueError!
        self.assertIn("CANNOT_ROLLBACK_FINALIZED_TX", str(ctx_fin.exception))
        self.assertFalse(g.finalize_tx(tx2.tx_id, reason="duplicate_finalize"))
        self.assertTrue(any(e.get("event") == "FINALIZE_TX" and e.get("tx_id") == tx2.tx_id for e in g.audit_log))

        # Now tx1 cleanly rolls back!
        self.assertTrue(g.rollback_repair(tx1.tx_id))
        self.assertEqual(g.laws["L1"].status, "VERIFIED")

if __name__ == "__main__":
    unittest.main()
