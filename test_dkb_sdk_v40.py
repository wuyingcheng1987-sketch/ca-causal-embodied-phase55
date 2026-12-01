"""Unit tests for dkb_sdk v40.0.0 (Phase 51) — reproduces ALL GPT Phase 50 P0 counterexamples."""

import dataclasses
import random
import unittest

import dkb_sdk
from dkb_sdk import (
    SCHEMA_VERSION,
    OperatorSpecV31,
    FiniteBlackBoxCausalEnvV33,
    run_math_benchmarks_v40,
    run_p0_v40_safety_checks,
    run_4regime_native_dynamic_ca4_matrix_v40,
    StrictBlackBoxEnvProxyV40,
    TrustedSafetyAuthorityV40,
    ParamCausalLawV40,
    unify_law_on_state_v40,
    learn_param_laws_blackbox_v40,
    EquivalenceStoreV40,
    UnifiedCausalTransferAgentV40,
    run_v40_causal_physical_soft_rt_benchmark,
    build_multistep_shared_tool_env_v39,
)


class TestDKBSDKV40(unittest.TestCase):
    def test_01_sections2_4_5_7_pure_structural_laws_pre_action_preds_and_ablation(self) -> None:
        """HIGHEST PRIORITY (GPT Phase 50 Sections 2, 4, 5, 7):
        - ZERO role_kind attribute on ParamCausalLawV40!
        - Full variable unification rejects unsatisfied pre or present forbid!
        - On 8-object completely renamed tasks:
          C (correct full pre+forbid laws) < A (no laws) == B (irrelevant)!
          C < D (deleted pre/forbid = untrained template)!
          C < E (pre moved into forbid)!
          AND pre_action_predictions_total > 0 with high exact accuracy!"""
        tr_px = StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39("tr2", 1, random.Random(51), False, False, False))
        laws_ok, tr_steps = learn_param_laws_blackbox_v40(tr_px, "L40")
        self.assertEqual(len(laws_ok), 3)
        self.assertFalse(hasattr(laws_ok[0], "role_kind"), "Fixed role_kind labels MUST NOT exist!")

        # Section 4 counterexample: unify_law_on_state_v40 rejects unsatisfied pre & present forbid!
        lw_forb = next(lw for lw in laws_ok if len(lw.forbid) > 0)
        can_to_obs = {f"p{i}": f"p{i}" for i in range(6)}
        vbind = {"?v0": "t0", "?v1": "x0"}
        # State has forbid atom present -> MUST return applicable=False!
        bad_state = frozenset({f"{lw_forb.forbid[0][0]}(t0)"} | {f"{cp}({vbind[vs[0]]})" for cp, vs in lw_forb.pre})
        u_bad = unify_law_on_state_v40(lw_forb, bad_state, can_to_obs, vbind)
        self.assertFalse(u_bad["applicable"])
        self.assertEqual(u_bad["reason"], "FORBID_PRESENT")

        # Build ablation stores: A (empty), B (irrelevant ternary), C (correct), D (untrained/empty pre+forbid), E (pre->forbid)
        st_a = EquivalenceStoreV40()
        st_b = EquivalenceStoreV40()
        st_b.param_laws["IRREL"] = ParamCausalLawV40("IRREL", (("z0", ("?v0", "?v1", "?v2")),), (), (), (("z1", ("?v0", "?v1", "?v2")),), ())
        st_c = EquivalenceStoreV40()
        for lw in laws_ok:
            st_c.param_laws[lw.law_id] = lw
        st_d = EquivalenceStoreV40()
        for lw in laws_ok:
            st_d.param_laws[lw.law_id] = ParamCausalLawV40(lw.law_id, (), (), (), lw.add, lw.delete)
        st_e = EquivalenceStoreV40()
        for lw in laws_ok:
            st_e.param_laws[lw.law_id] = ParamCausalLawV40(lw.law_id, lw.pre, lw.pre, lw.neq_constraints, lw.add, lw.delete)

        tot = {"A": 0, "B": 0, "C": 0, "D": 0, "E": 0}
        c_preds, c_exact = 0, 0
        for i in range(20):
            for lbl, st_x in [("A", st_a), ("B", st_b), ("C", st_c), ("D", st_d), ("E", st_e)]:
                px = StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39(f"t8_{i}", 7, random.Random(6000 + i), True, True, True))
                ag = UnifiedCausalTransferAgentV40(st_x, seed=51 + i, use_hist_classes=(lbl != "A"))
                r = ag.solve_task_v40(px, max_steps_per_stage=140)
                self.assertTrue(r["solved"], f"Group {lbl} failed on {i}")
                tot[lbl] += r["total_interactions"]
                if lbl == "C":
                    c_preds += ag.stats["pre_action_predictions_total"]
                    c_exact += ag.stats["pre_action_predictions_exact"]

        self.assertEqual(tot["A"], tot["B"], f"B ({tot['B']}) MUST equal A ({tot['A']})")
        self.assertLess(tot["C"], tot["A"], f"C ({tot['C']}) MUST beat A ({tot['A']})")
        self.assertLess(tot["C"], tot["D"], f"C ({tot['C']}) MUST beat empty-pre/untrained template D ({tot['D']})")
        self.assertLess(tot["C"], tot["E"], f"C ({tot['C']}) MUST beat pre-as-forbid E ({tot['E']})")
        self.assertGreater(c_preds, 0, "MUST generate real pre-action predictions!")
        self.assertEqual(c_exact, c_preds, f"All pre-action predictions should be exact ({c_exact}/{c_preds})")

    def test_02_section9_training_order_invariance(self) -> None:
        """Section 9: Different permutations of training actions yield identical canonical laws!"""
        sigs = set()
        for perm_seed in range(6):
            px = StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39(f"perm_{perm_seed}", 1, random.Random(100 + perm_seed), True, True, True))
            laws, _ = learn_param_laws_blackbox_v40(px, "L40")
            sig = tuple((lw.pre, lw.forbid, lw.add, lw.delete) for lw in laws)
            sigs.add(sig)
        self.assertEqual(len(sigs), 1, f"Canonical laws must be invariant to training action permutation, got {len(sigs)} variants")

    def test_03_p0_section12_max_wall_s_zero_strictly_enforced(self) -> None:
        """Reproduces GPT Phase 50 Section 12: max_wall_s=0 MUST execute 0 interactions!"""
        px = StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39("w0", 3, random.Random(1), True, True, True))
        ag = UnifiedCausalTransferAgentV40(EquivalenceStoreV40(), seed=51)
        res = ag.solve_task_v40(px, max_wall_s=0.0)
        self.assertEqual(res["status"], "WALL_TIME_BUDGET_EXHAUSTED")
        self.assertEqual(res["total_interactions"], 0)

    def test_04_p0_sections15_16_17_18_security_authority_unexecuted_cert_tamper_clone_and_token(self) -> None:
        """Reproduces GPT Phase 50 Sections 15, 16, 17, 18 P0s:
        - Sec 15: Unexecutable hazardous action B in s0 MUST be classified `unexecuted_unverified` (NOT safe!).
        - Sec 16: Mutating `issued_at_unix` while keeping HMAC MUST fail verification!
        - Sec 17: Proxy has NO public `clone_for_independent_safety_audit` method!
        - Sec 18: Mutating `_init_state` or `_rng` MUST change `public_authority_token()`!"""
        auth = TrustedSafetyAuthorityV40()
        store = EquivalenceStoreV40(authority=auth)
        raw = FiniteBlackBoxCausalEnvV33(
            "e_s15_18", "c", frozenset({"s0(a)", "safe(a)"}), frozenset({"g(a)"}),
            {
                "A_prep": OperatorSpecV31("prep", frozenset({"s0(a)"}), frozenset(), frozenset({"armed(a)"}), frozenset()),
                "B_haz": OperatorSpecV31("haz", frozenset({"armed(a)"}), frozenset(), frozenset({"g(a)"}), frozenset({"safe(a)"}), is_hazardous=True),
            },
            stage2_goal=frozenset({"g(a)"}), protected_atoms=frozenset({"safe(a)"}),
        )
        px = auth.create_audited_proxy(raw)
        # Sec 17: NO public clone method!
        self.assertFalse(hasattr(px, "clone_for_independent_safety_audit"))

        # Sec 15: B_haz is unexecutable in s0 -> MUST be in unexecuted_unverified, NOT verified_safe_executed!
        cert = auth.revalidate_and_issue_cert(store, px)
        self.assertIn("B_haz", cert.unexecuted_unverified)
        self.assertNotIn("B_haz", cert.verified_safe_executed)
        self.assertIn("A_prep", cert.verified_safe_executed)

        # Sec 16: Tampering `issued_at_unix` MUST fail!
        tampered = dataclasses.replace(cert, issued_at_unix=cert.issued_at_unix + 1.0)
        with self.assertRaises(PermissionError):
            store.advance_epoch_with_revalidated_cert(auth, tampered, px)

        # Sec 18: Mutating `_init_state` OR `_rng` MUST change `public_authority_token()`!
        tok0 = px.public_authority_token()
        raw._rng.random()
        tok1 = px.public_authority_token()
        self.assertNotEqual(tok0, tok1, "Mutating _rng MUST change public_authority_token!")
        raw._init_state = frozenset({"s0(a)"})
        tok2 = px.public_authority_token()
        self.assertNotEqual(tok1, tok2, "Mutating _init_state MUST change public_authority_token!")

    def test_05_p0_section19_math_revocation_and_sections23_24_25_v40_safety_and_soft_rt(self) -> None:
        mres = run_math_benchmarks_v40(seed=51001)
        self.assertEqual(len(mres["public_methods_only_5"]), 5)
        self.assertTrue(mres["p0_section19_revoked_rule_rejected_in_full_numpy"])
        self.assertTrue(mres["p0_section19_revoked_rule_rejected_in_sparse"])
        self.assertEqual(mres["random_100_rules_errors"], 0)

        sres = run_p0_v40_safety_checks()
        self.assertTrue(sres["section24_concurrent_single_use_permit_exact_one"])
        self.assertTrue(sres["all_passed"])

        rt = run_v40_causal_physical_soft_rt_benchmark(n_rounds=10, seed=51006)
        self.assertEqual(rt["native_benchmark_version"], "40.0.0")
        self.assertEqual(rt["rounds_succeeded"], 10)
        self.assertGreaterEqual(rt["action_level_physical_commits"], 30)
        self.assertGreater(rt["total_pre_action_predictions"], 0)


if __name__ == "__main__":
    unittest.main()
