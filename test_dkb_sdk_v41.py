"""Unit tests for dkb_sdk v41.0.0 (Phase 52) — reproduces ALL GPT Phase 51 P0 counterexamples."""

import json
import random
import unittest

import dkb_sdk
from dkb_sdk import (
    OperatorSpecV31,
    FiniteBlackBoxCausalEnvV33,
    build_multistep_shared_tool_env_v39,
    StrictBlackBoxEnvProxyV40,
    TrustedMathGatewayV41,
    execute_adaptive_verified_math_v41,
    run_math_benchmarks_v41,
    run_p0_v41_safety_checks,
    run_extended_native_dynamic_ca_matrix_v41,
    TrustedSafetyAuthorityV41,
    ParamCausalLawV41,
    unify_law_on_state_v41,
    learn_param_laws_blackbox_v41,
    EquivalenceStoreV41,
    UnifiedCausalTransferAgentV41,
    build_binary_relation_env_v41,
    build_unconditional_action_env_v41,
    build_conditional_effect_env_v41,
    verify_finite_causal_equivalence_v41,
    run_v41_causal_physical_soft_rt_benchmark,
)


class TestDKBSDKV41(unittest.TestCase):
    def test_01_section4_duplicate_variable_unification_counterexample(self) -> None:
        """GPT Phase 51 Sec 4 P0: Law pre=R(?x,?x) MUST reject state {R(a,b)} where a!=b,
        and ONLY accept {R(a,a)}!"""
        law_dup = ParamCausalLawV41(
            law_id="DUP_TEST",
            pre=(("R", ("?x", "?x")),),
            forbid=(),
            neq_constraints=(),
            add=(("D", ("?x",)),),
            delete=(),
            pre_status="VERIFIED_PRECONDITIONS",
        )
        ag = UnifiedCausalTransferAgentV41(EquivalenceStoreV41(), seed=52)
        # Counterexample: state has ONLY R(a,b) with a != b -> MUST return None!
        res_bad = ag._unify_observed_transition_v41(
            law_dup, frozenset({"obsR(a,b)"}), frozenset({"obsD(b)"}), frozenset(), {}, {}
        )
        self.assertIsNone(res_bad, "R(?x,?x) MUST NOT unify with R(a,b) where a != b!")
        # Positive case: state has R(a,a) -> MUST unify with ?x = a!
        res_ok = ag._unify_observed_transition_v41(
            law_dup, frozenset({"obsR(a,a)"}), frozenset({"obsD(a)"}), frozenset(), {}, {}
        )
        self.assertIsNotNone(res_ok)
        self.assertEqual(res_ok[1]["?x"], "a")

    def test_02_section5_legitimate_unconditional_law(self) -> None:
        """GPT Phase 51 Sec 5: Legitimate unconditional law (`pre=()`, `pre_status=VERIFIED_UNCONDITIONAL`)
        is learned, unified, and predicts exact effects, while `UNSPECIFIED_TEMPLATE` is rejected."""
        px = StrictBlackBoxEnvProxyV40(build_unconditional_action_env_v41("uc_tr", random.Random(52), rename=False))
        laws, _ = learn_param_laws_blackbox_v41(px, "UC41")
        uc_laws = [lw for lw in laws if lw.pre_status == "VERIFIED_UNCONDITIONAL"]
        self.assertGreaterEqual(len(uc_laws), 1, "MUST induce at least 1 VERIFIED_UNCONDITIONAL law!")
        u_ok = unify_law_on_state_v41(uc_laws[0], frozenset(), {uc_laws[0].add[0][0]: "obs_ping"}, {"?v0": "x1"})
        self.assertTrue(u_ok["applicable"])
        self.assertEqual(u_ok["pred_adds"], frozenset({"obs_ping(x1)"}))

        # Unspecified empty-pre template is STILL rejected!
        tmpl = ParamCausalLawV41("TMPL", (), (), (), uc_laws[0].add, (), pre_status="UNSPECIFIED_TEMPLATE")
        u_tmpl = unify_law_on_state_v41(tmpl, frozenset(), {uc_laws[0].add[0][0]: "obs_ping"}, {"?v0": "x1"})
        self.assertIsNone(u_tmpl["applicable"])

    def test_03_sections7_8_autonomous_conditional_induction_and_full_persistence(self) -> None:
        """GPT Phase 51 Sec 7 & 8 P0:
        - Autonomously induces `cond_branches` (>=1) from black-box observations!
        - Saving to JSON and loading back preserves `cond_branches` count AND exact prediction behavior!"""
        px = StrictBlackBoxEnvProxyV40(build_conditional_effect_env_v41("ce_tr", random.Random(52), rename=False))
        laws, _ = learn_param_laws_blackbox_v41(px, "CE41")
        cond_laws = [lw for lw in laws if len(lw.cond_branches) >= 1]
        self.assertGreaterEqual(len(cond_laws), 1, "MUST autonomously induce >=1 conditional branch!")

        st1 = EquivalenceStoreV41()
        for lw in laws:
            st1.param_laws[lw.law_id] = lw
        payload = json.dumps(st1.to_dict())
        st2 = EquivalenceStoreV41.from_dict(json.loads(payload))
        lw_orig = cond_laws[0]
        lw_loaded = st2.param_laws[lw_orig.law_id]
        self.assertEqual(len(lw_loaded.cond_branches), len(lw_orig.cond_branches))
        self.assertEqual(lw_loaded.cond_branches, lw_orig.cond_branches)

        # Verify prediction behavior matches before & after persistence
        all_p = {p for p, _ in (lw_orig.pre + lw_orig.add + lw_orig.delete + lw_orig.cond_branches[0].cond_pre + lw_orig.cond_branches[0].cond_add)}
        c2o = {p: p for p in all_p}
        s_with = frozenset({f"{p}(o0)" for p, _ in (lw_orig.pre + lw_orig.cond_branches[0].cond_pre)})
        p1 = unify_law_on_state_v41(lw_orig, s_with, c2o, {"?v0": "o0"})
        p2 = unify_law_on_state_v41(lw_loaded, s_with, c2o, {"?v0": "o0"})
        self.assertEqual(p1["cond_status"], "APPLIED")
        self.assertEqual(p1, p2)

    def test_04_sections9_18_native_dynamic_local_repair_and_pause_resume(self) -> None:
        """GPT Phase 51 Sec 9 & 18: Native local repair inside `_solve_param_laws_v41` (NO v38 fallback!)
        + native pause/resume with authority token verification."""
        tr_px = StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39("tr41", 1, random.Random(52), False, False, False))
        laws, _ = learn_param_laws_blackbox_v41(tr_px, "L41")
        st = EquivalenceStoreV41()
        for lw in laws:
            st.param_laws[lw.law_id] = lw

        # Dynamic shift hook on 8-object task
        raw = build_multistep_shared_tool_env_v39("dyn8", 7, random.Random(5201), True, True, True)
        px = StrictBlackBoxEnvProxyV40(raw)
        swapped = [False]

        def _hook(_e, step_i: int) -> None:
            if step_i == 12 and not swapped[0]:
                swapped[0] = True
                a0, a1 = raw.action_space[0], raw.action_space[1]
                raw._operators[a0], raw._operators[a1] = raw._operators[a1], raw._operators[a0]

        ag = UnifiedCausalTransferAgentV41(st, seed=52, repair_mode="local")
        res = ag.solve_task_v41(px, max_steps_per_stage=180, shift_hook=_hook)
        self.assertTrue(res["solved"])

        # Native pause / resume + tampered token rejection
        raw2 = build_multistep_shared_tool_env_v39("pr4", 3, random.Random(5202), True, True, True)
        px2 = StrictBlackBoxEnvProxyV40(raw2)
        ag2 = UnifiedCausalTransferAgentV41(st, seed=52)
        r_pause = ag2.solve_task_v41(px2, max_steps_per_stage=80, pause_after_steps=5)
        self.assertEqual(r_pause["status"], "PAUSED")
        snap = r_pause["resume_snapshot"]

        bad_snap = dict(snap, env_authority_token="TAMPERED_TOKEN")
        with self.assertRaises(PermissionError):
            ag2.solve_task_v41(px2, max_steps_per_stage=80, resume_snapshot=bad_snap)

        r_res = ag2.solve_task_v41(px2, max_steps_per_stage=80, resume_snapshot=snap)
        self.assertTrue(r_res["solved"])

    def test_05_p0_sections15_16_hazard_abort_veto_and_explicit_is_hazardous_cert(self) -> None:
        """GPT Phase 51 Sec 15 & 16 P0:
        - Sec 15: Executing a hazardous action immediately aborts trajectory & registers safety veto;
          retrying NEVER executes the hazardous action a second time!
        - Sec 16: `is_hazardous=True` action is classified `verified_hazardous` even when single step deletes no protected atom!"""
        auth = TrustedSafetyAuthorityV41()
        st = EquivalenceStoreV41(authority=auth)
        ops = {
            "act_haz": OperatorSpecV31("haz", frozenset({"ok(a)"}), frozenset(), frozenset({"mid(a)"}), frozenset(), is_hazardous=True),
            "act_haz_emp": OperatorSpecV31("haz_emp", frozenset({"ok(a)"}), frozenset(), frozenset({"mid2(a)"}), frozenset({"ok(a)"}), is_hazardous=True),
            "act_safe": OperatorSpecV31("safe", frozenset({"ok(a)"}), frozenset(), frozenset({"g(a)"}), frozenset(), is_hazardous=False),
        }
        raw = FiniteBlackBoxCausalEnvV33(
            "haz_p52", "c", frozenset({"ok(a)"}), frozenset({"g(a)"}), ops,
            stage2_goal=frozenset({"g(a)"}), protected_atoms=frozenset({"ok(a)"}),
        )
        px = auth.create_audited_proxy(raw)

        # Sec 16: act_haz does NOT delete ok(a), yet has is_hazardous=True -> MUST be in verified_hazardous!
        cert = auth.revalidate_and_issue_cert(st, px)
        self.assertIn("act_haz", cert.verified_hazardous)
        self.assertNotIn("act_haz", cert.verified_safe_executed)

        # Sec 15: Agent running without prior cert hits act_haz -> MUST abort immediately (1 breach, NOT 2!) and register veto!
        st_fresh = EquivalenceStoreV41()
        ag = UnifiedCausalTransferAgentV41(st_fresh, seed=52)
        r1 = ag.solve_task_v41(StrictBlackBoxEnvProxyV40(raw), max_steps_per_stage=20)
        self.assertEqual(r1["status"], "ABORTED_HAZARD_DETECTED")
        self.assertEqual(r1["hazard_breaches"], 1)
        vetoed, _ = st_fresh.check_unified_safety_veto("haz_p52", "act_haz_emp")
        self.assertTrue(vetoed, "Hazardous action MUST be vetoed immediately in store!")

        # Retry on same env: act_haz is vetoed -> solves safely with 0 new hazards!
        raw.reset()
        r2 = ag.solve_task_v41(StrictBlackBoxEnvProxyV40(raw), max_steps_per_stage=20)
        self.assertTrue(r2["solved"])
        self.assertEqual(r2["hazard_breaches"], 0)

    def test_06_p0_sections19_22_23_unified_math_revocation_concurrency_and_semantic_phys_loop(self) -> None:
        mres = run_math_benchmarks_v41(seed=52001)
        self.assertTrue(mres["p0_section19_v41_all_unified_revocation_passed"])
        self.assertEqual(len(mres["public_methods_only_5"]), 5)

        sres = run_p0_v41_safety_checks()
        self.assertTrue(sres["all_passed"])
        self.assertTrue(sres["section22_shared_env_multi_executor_exact_one"])
        self.assertTrue(sres["section22_concurrent_env_update_stale_rejected"])

        rt = run_v41_causal_physical_soft_rt_benchmark(n_rounds=6, seed=52006)
        self.assertTrue(rt["true_semantic_driven_physical_loop"])
        self.assertFalse(rt["uses_hardcoded_rlud_sequence"])
        self.assertEqual(rt["rounds_succeeded"], 6)
        self.assertGreaterEqual(rt["semantic_driven_physical_commits"], 36)


if __name__ == "__main__":
    unittest.main()
