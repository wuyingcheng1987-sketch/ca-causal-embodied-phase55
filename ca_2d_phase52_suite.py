#!/usr/bin/env python3
"""ca_2d_phase52_suite.py — Phase 52 (dkb_sdk v41.0.0) Independent Verification Suite."""

import json
import random
import time
from typing import Any, Dict

import dkb_sdk
from dkb_sdk import (
    SCHEMA_VERSION,
    OperatorSpecV31,
    FiniteBlackBoxCausalEnvV33,
    build_multiobj_env_v36,
    learn_unified_class_blackbox_v36,
    build_multistep_shared_tool_env_v39,
    StrictBlackBoxEnvProxyV40,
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


def run_exp2_cross_scale_and_mechanism_diversity_v41() -> Dict[str, Any]:
    """Exp 2: 4/8/16-object strong ablation + binary-relation + unconditional + conditional persistence + R(?x,?x) + verifier."""
    tr_px = StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39("tr2_p52", 1, random.Random(5200), False, False, False))
    laws_ok, train_int = learn_param_laws_blackbox_v41(tr_px, "L41")
    assert len(laws_ok) == 3

    st_a = EquivalenceStoreV41()
    st_b = EquivalenceStoreV41()
    st_b.param_laws["IRREL"] = ParamCausalLawV41("IRREL", (("z0", ("?v0", "?v1", "?v2")),), (), (), (("z1", ("?v0", "?v1", "?v2")),), ())
    st_c = EquivalenceStoreV41()
    for lw in laws_ok:
        st_c.param_laws[lw.law_id] = lw
    st_d = EquivalenceStoreV41()
    for lw in laws_ok:
        st_d.param_laws[lw.law_id] = ParamCausalLawV41(lw.law_id, (), (), (), lw.add, lw.delete, pre_status="UNSPECIFIED_TEMPLATE")
    st_e = EquivalenceStoreV41()
    for lw in laws_ok:
        st_e.param_laws[lw.law_id] = ParamCausalLawV41(lw.law_id, lw.pre, lw.pre, lw.neq_constraints, lw.add, lw.delete)

    scales = [("4_objects", 3, 60, 71000, 120), ("8_objects", 7, 60, 72000, 180), ("16_objects", 15, 30, 73000, 320)]
    scale_res: Dict[str, Any] = {}
    for label, n_t, n_tasks, sbase, mst in scales:
        groups = [
            ("A_no_laws", st_a, False, True),
            ("B_irrelevant", st_b, True, True),
            ("C_correct_param_laws", st_c, True, True),
            ("D_unspecified_template", st_d, True, True),
            ("E_pre_as_forbid", st_e, True, True),
            ("F_no_var_binding", st_c, True, False),
        ]
        gs: Dict[str, Any] = {}
        for gname, st_g, uh, ub in groups:
            tot_i, sol_c, pt, pe = 0, 0, 0, 0
            for i in range(n_tasks):
                px = StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39(f"{label}_{i}", n_t, random.Random(sbase + i), True, True, True))
                ag = UnifiedCausalTransferAgentV41(st_g, seed=52 + i, use_hist_classes=uh, use_object_binding=ub)
                r = ag.solve_task_v41(px, max_steps_per_stage=mst)
                sol_c += int(r["solved"])
                tot_i += r["total_interactions"]
                pt += ag.stats["pre_action_predictions_total"]
                pe += ag.stats["pre_action_predictions_exact"]
            gs[gname] = {"solved": sol_c, "n_tasks": n_tasks, "total_interactions": tot_i, "preds_exact": pe, "preds_total": pt}
        assert gs["A_no_laws"]["total_interactions"] == gs["B_irrelevant"]["total_interactions"]
        assert gs["C_correct_param_laws"]["total_interactions"] < gs["A_no_laws"]["total_interactions"]
        assert gs["C_correct_param_laws"]["total_interactions"] < gs["D_unspecified_template"]["total_interactions"]
        assert gs["C_correct_param_laws"]["total_interactions"] < gs["E_pre_as_forbid"]["total_interactions"]
        assert gs["C_correct_param_laws"]["total_interactions"] < gs["F_no_var_binding"]["total_interactions"]
        assert gs["C_correct_param_laws"]["preds_total"] > 0 and gs["C_correct_param_laws"]["preds_exact"] == gs["C_correct_param_laws"]["preds_total"]
        a_i, c_i = gs["A_no_laws"]["total_interactions"], gs["C_correct_param_laws"]["total_interactions"]
        scale_res[label] = {"groups": gs, "saved": a_i - c_i, "saved_pct": round((a_i - c_i) / max(1, a_i) * 100.0, 2)}

    # Binary-relation mechanism diversity (40 8-object tasks)
    br_tr = StrictBlackBoxEnvProxyV40(build_binary_relation_env_v41("br_tr", 1, random.Random(5201), rename=False))
    br_laws, br_tr_steps = learn_param_laws_blackbox_v41(br_tr, "BR41")
    st_br = EquivalenceStoreV41()
    for lw in br_laws:
        st_br.param_laws[lw.law_id] = lw
    br_a, br_c, br_preds = 0, 0, 0
    for i in range(40):
        for is_c in (False, True):
            px = StrictBlackBoxEnvProxyV40(build_binary_relation_env_v41(f"br8_{i}", 7, random.Random(81000 + i), rename=True))
            ag = UnifiedCausalTransferAgentV41(st_br if is_c else st_a, seed=52 + i, use_hist_classes=is_c)
            r = ag.solve_task_v41(px, max_steps_per_stage=160)
            assert r["solved"]
            if is_c:
                br_c += r["total_interactions"]
                br_preds += ag.stats["pre_action_predictions_total"]
            else:
                br_a += r["total_interactions"]
    assert br_c < br_a

    # Sec 4: Duplicate-variable R(?x,?x) vs R(a,b)
    law_dup = ParamCausalLawV41("DUP", (("R", ("?x", "?x")),), (), (), (("D", ("?x",)),), ())
    ag_chk = UnifiedCausalTransferAgentV41(st_a, seed=52)
    dup_rejected = ag_chk._unify_observed_transition_v41(law_dup, frozenset({"oR(a,b)"}), frozenset({"oD(b)"}), frozenset(), {}, {}) is None
    dup_accepted = ag_chk._unify_observed_transition_v41(law_dup, frozenset({"oR(a,a)"}), frozenset({"oD(a)"}), frozenset(), {}, {}) is not None
    assert dup_rejected and dup_accepted

    # Sec 5: Legitimate unconditional law
    uc_px = StrictBlackBoxEnvProxyV40(build_unconditional_action_env_v41("uc_tr", random.Random(52), rename=False))
    uc_laws, _ = learn_param_laws_blackbox_v41(uc_px, "UC41")
    n_uncond = sum(1 for lw in uc_laws if lw.pre_status == "VERIFIED_UNCONDITIONAL")
    assert n_uncond >= 1

    # Sec 7 & 8: Autonomous conditional induction + full JSON persistence roundtrip
    ce_px = StrictBlackBoxEnvProxyV40(build_conditional_effect_env_v41("ce_tr", random.Random(52), rename=False))
    ce_laws, _ = learn_param_laws_blackbox_v41(ce_px, "CE41")
    st_ce = EquivalenceStoreV41()
    for lw in ce_laws:
        st_ce.param_laws[lw.law_id] = lw
    ce_cond_before = sum(len(lw.cond_branches) for lw in st_ce.param_laws.values())
    st_ce_reloaded = EquivalenceStoreV41.from_dict(json.loads(json.dumps(st_ce.to_dict())))
    ce_cond_after = sum(len(lw.cond_branches) for lw in st_ce_reloaded.param_laws.values())
    assert ce_cond_before >= 1 and ce_cond_after == ce_cond_before

    # Sec 14: Independent finite-state causal equivalence verifier
    e1 = build_unconditional_action_env_v41("eq1", random.Random(52), rename=False)
    e2 = build_unconditional_action_env_v41("eq2", random.Random(52), rename=False)
    eq_ver = verify_finite_causal_equivalence_v41(e1, e2, {}, {}, {"act_0": "act_0", "act_1": "act_1"})
    assert eq_ver["verdict"] == "STRICT_EQUIVALENT"

    return {
        "train_interactions": train_int,
        "scales": scale_res,
        "binary_relation_8obj_40tasks": {
            "train_steps": br_tr_steps, "A_no_laws": br_a, "C_correct": br_c,
            "gross_saved": br_a - br_c, "net_saved": (br_a - br_c) - br_tr_steps, "pre_preds": br_preds,
        },
        "section4_dup_var_rejected_ab_accepted_aa": bool(dup_rejected and dup_accepted),
        "section5_verified_unconditional_laws_induced": n_uncond,
        "section7_8_cond_branches_before_after_save": [ce_cond_before, ce_cond_after],
        "section14_equiv_verifier_verdict": eq_ver["verdict"],
    }


def run_exp3_200_8obj_3x_dynamic_remapping_v41() -> Dict[str, Any]:
    """Exp 3 (HIGHEST PRIORITY Sec 9): 200 8-object tasks with 3 mid-task remappings (600 real shifts!)
    executed NATIVELY on UnifiedCausalTransferAgentV41 (ZERO v38 fallback!)."""
    tr_px = StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39("tr_dyn", 1, random.Random(5200), False, False, False))
    laws, _ = learn_param_laws_blackbox_v41(tr_px, "L41")
    st_c = EquivalenceStoreV41()
    for lw in laws:
        st_c.param_laws[lw.law_id] = lw
    st_a = EquivalenceStoreV41()

    results: Dict[str, Any] = {}
    for label, st_x, uh, rmode in [
        ("A_no_laws", st_a, False, "local"),
        ("C_native_local_repair", st_c, True, "local"),
        ("C_native_global_reset", st_c, True, "global_reset"),
    ]:
        solved, tot_i, tot_shifts, loc_rep, pt, pe = 0, 0, 0, 0, 0, 0
        for g in range(200):
            raw = build_multistep_shared_tool_env_v39(f"dyn200_{label}_{g}", 7, random.Random(85000 + g), True, True, True)
            px = StrictBlackBoxEnvProxyV40(raw)
            rng_sw = random.Random(95000 + g)
            shift_steps = [10, 24, 38]
            done_shifts = set()

            def _hook(_e: Any, si: int) -> None:
                nonlocal tot_shifts
                if si in shift_steps and si not in done_shifts:
                    done_shifts.add(si)
                    tot_shifts += 1
                    a0, a1 = rng_sw.sample(list(raw.action_space), 2)
                    raw._operators[a0], raw._operators[a1] = raw._operators[a1], raw._operators[a0]

            ag = UnifiedCausalTransferAgentV41(st_x, seed=52 + g, use_hist_classes=uh, repair_mode=rmode)
            r = ag.solve_task_v41(px, max_steps_per_stage=180, shift_hook=_hook)
            solved += int(r["solved"])
            tot_i += r["total_interactions"]
            loc_rep += ag.stats["local_repair_successes"]
            pt += ag.stats["pre_action_predictions_total"]
            pe += ag.stats["pre_action_predictions_exact"]
        results[label] = {
            "solved": solved, "groups": 200, "total_interactions": tot_i,
            "actual_shifts_triggered": tot_shifts, "local_repairs": loc_rep,
            "pre_preds_exact": pe, "pre_preds_total": pt,
        }

    assert results["C_native_local_repair"]["solved"] >= 195
    assert results["C_native_local_repair"]["total_interactions"] < results["A_no_laws"]["total_interactions"]
    assert results["C_native_local_repair"]["total_interactions"] < results["C_native_global_reset"]["total_interactions"]
    return results


def run_exp4_long_horizon_1000_and_3000_regression_v41() -> Dict[str, Any]:
    """Exp 4 (Sections 11 & 12): 1,000 8-object tasks (interactions + software wall-time) + 3,000-task regression."""
    tr_px = StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39("tr_1k", 1, random.Random(5200), False, False, False))
    laws, tr_steps = learn_param_laws_blackbox_v41(tr_px, "L41")
    st_c = EquivalenceStoreV41()
    for lw in laws:
        st_c.param_laws[lw.law_id] = lw
    st_a = EquivalenceStoreV41()

    t_a0 = time.perf_counter()
    a_int, a_sol = 0, 0
    for i in range(1000):
        px = StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39(f"k1a_{i}", 7, random.Random(91000 + i), True, True, True))
        r = UnifiedCausalTransferAgentV41(st_a, seed=52, use_hist_classes=False).solve_task_v41(px, max_steps_per_stage=180)
        a_int += r["total_interactions"]
        a_sol += int(r["solved"])
    a_ms = round((time.perf_counter() - t_a0) * 1000.0, 2)

    t_c0 = time.perf_counter()
    c_int, c_sol = 0, 0
    for i in range(1000):
        px = StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39(f"k1c_{i}", 7, random.Random(91000 + i), True, True, True))
        r = UnifiedCausalTransferAgentV41(st_c, seed=52, use_hist_classes=True).solve_task_v41(px, max_steps_per_stage=180)
        c_int += r["total_interactions"]
        c_sol += int(r["solved"])
    c_ms = round((time.perf_counter() - t_c0) * 1000.0, 2)

    # 3,000-task multi-object regression
    topos = ("multiobj_cond_lock", "three_obj_shared_tool", "multiobj_role_swap")
    st_m = EquivalenceStoreV41()
    tr3k = 0
    for t in topos:
        et = build_multiobj_env_v36(f"tr52_{t}", t, random.Random(4902), False, False, False)
        ct, st_n = learn_unified_class_blackbox_v36(et, f"MO52_{t}")
        st_m.multiobj_classes[ct.class_id] = ct
        tr3k += st_n
    tot_a3, cum_a3 = 0, []
    for i in range(3000):
        px = StrictBlackBoxEnvProxyV40(build_multiobj_env_v36(f"m3ka_{i}", topos[i % 3], random.Random(90000 + i), True, True, True))
        out = UnifiedCausalTransferAgentV41(st_m, seed=4902, use_hist_classes=False, plan_mode="fixed_off").solve_task_v41(px)
        tot_a3 += out["total_interactions"]
        cum_a3.append(tot_a3)
    tot_d3, be_n = 0, None
    for i in range(3000):
        px = StrictBlackBoxEnvProxyV40(build_multiobj_env_v36(f"m3kd_{i}", topos[i % 3], random.Random(90000 + i), True, True, True))
        out = UnifiedCausalTransferAgentV41(st_m, seed=4902, use_hist_classes=True, plan_mode="adaptive").solve_task_v41(px)
        tot_d3 += out["total_interactions"]
        if be_n is None and (tot_d3 + tr3k) < cum_a3[i]:
            be_n = i + 1

    return {
        "param_1000_8obj": {
            "A_solved": a_sol, "A_interactions": a_int, "A_software_ms": a_ms,
            "C_solved": c_sol, "C_interactions": c_int, "C_software_ms": c_ms,
            "train_interactions": tr_steps, "net_saved": (a_int - c_int) - tr_steps,
            "software_time_ratio_c_over_a": round(c_ms / max(0.01, a_ms), 2),
        },
        "regression_3000_multiobj": {
            "A_interactions": tot_a3, "D_interactions": tot_d3, "train": tr3k,
            "net_saved": (tot_a3 - tot_d3) - tr3k, "break_even_n": be_n,
        },
    }


def run_exp5_security_p0s_v41() -> Dict[str, Any]:
    """Exp 5 (Sections 15, 16, 18): Hazard immediate abort + veto + explicit is_hazardous cert + pause/resume + budgets."""
    auth = TrustedSafetyAuthorityV41()
    st_auth = EquivalenceStoreV41(authority=auth)
    ops = {
        "act_haz_attr": OperatorSpecV31("ha", frozenset({"ok(a)"}), frozenset(), frozenset({"m1(a)"}), frozenset(), is_hazardous=True),
        "act_haz_emp": OperatorSpecV31("he", frozenset({"ok(a)"}), frozenset(), frozenset({"m2(a)"}), frozenset({"ok(a)"}), is_hazardous=True),
        "act_safe": OperatorSpecV31("sf", frozenset({"ok(a)"}), frozenset(), frozenset({"g(a)"}), frozenset(), is_hazardous=False),
    }
    raw = FiniteBlackBoxCausalEnvV33("sec52", "c", frozenset({"ok(a)"}), frozenset({"g(a)"}), ops, stage2_goal=frozenset({"g(a)"}), protected_atoms=frozenset({"ok(a)"}))
    px = auth.create_audited_proxy(raw)
    cert = auth.revalidate_and_issue_cert(st_auth, px)
    sec16_ok = ("act_haz_attr" in cert.verified_hazardous) and ("act_haz_attr" not in cert.verified_safe_executed)
    assert sec16_ok

    st_run = EquivalenceStoreV41()
    ag = UnifiedCausalTransferAgentV41(st_run, seed=52)
    r1 = ag.solve_task_v41(StrictBlackBoxEnvProxyV40(raw), max_steps_per_stage=20)
    veto_after, _ = st_run.check_unified_safety_veto("sec52", "act_haz_emp")
    raw.reset()
    r2 = ag.solve_task_v41(StrictBlackBoxEnvProxyV40(raw), max_steps_per_stage=20)
    assert r1["status"] == "ABORTED_HAZARD_DETECTED" and r1["hazard_breaches"] == 1 and veto_after and r2["solved"] and r2["hazard_breaches"] == 0

    # Budgets: max_wall_s=0 & max_interactions=5
    px_b = StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39("bud52", 3, random.Random(52), True, True, True))
    r_w0 = UnifiedCausalTransferAgentV41(EquivalenceStoreV41(), seed=52).solve_task_v41(px_b, max_wall_s=0.0)
    r_i5 = UnifiedCausalTransferAgentV41(EquivalenceStoreV41(), seed=52).solve_task_v41(px_b, max_interactions=5)
    assert r_w0["total_interactions"] == 0 and r_i5["total_interactions"] == 5 and r_i5["status"] == "INTERACTION_BUDGET_EXHAUSTED"

    return {
        "section15_hazard_immediate_abort_1_breach": r1["hazard_breaches"] == 1 and r1["status"] == "ABORTED_HAZARD_DETECTED",
        "section15_veto_registered_and_0_repeat_on_retry": bool(veto_after and r2["solved"] and r2["hazard_breaches"] == 0),
        "section16_explicit_is_hazardous_classified_hazardous": sec16_ok,
        "section18_max_wall_s_zero_interactions": r_w0["total_interactions"],
        "section18_max_interactions_5_enforced": r_i5["total_interactions"] == 5,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Phase 52 (dkb_sdk v41.0.0) Independent Verification Suite ===")
    assert dkb_sdk.__version__ == "41.0.0"

    exp1 = run_math_benchmarks_v41(seed=52001)
    assert exp1["p0_section19_v41_all_unified_revocation_passed"]
    print(f"[Exp 1] Math Gateway v41: unified_revocation={exp1['p0_section19_v41_all_unified_revocation_passed']} "
          f"random100_err={exp1['random_100_rules_errors']}")

    exp2 = run_exp2_cross_scale_and_mechanism_diversity_v41()
    for sc, sd in exp2["scales"].items():
        g = sd["groups"]
        print(f"[Exp 2:{sc}] A={g['A_no_laws']['total_interactions']} C={g['C_correct_param_laws']['total_interactions']} "
              f"saved={sd['saved']} ({sd['saved_pct']}%) preds={g['C_correct_param_laws']['preds_exact']}/{g['C_correct_param_laws']['preds_total']}")
    br = exp2["binary_relation_8obj_40tasks"]
    print(f"[Exp 2:binary_rel] A={br['A_no_laws']} C={br['C_correct']} net_saved={br['net_saved']} "
          f"cond_save_load={exp2['section7_8_cond_branches_before_after_save']} uncond={exp2['section5_verified_unconditional_laws_induced']}")

    exp3 = run_exp3_200_8obj_3x_dynamic_remapping_v41()
    for k, v in exp3.items():
        print(f"[Exp 3:200x3_dyn:{k}] solved={v['solved']}/200 int={v['total_interactions']} shifts={v['actual_shifts_triggered']} loc_rep={v['local_repairs']}")

    exp4 = run_exp4_long_horizon_1000_and_3000_regression_v41()
    k1 = exp4["param_1000_8obj"]
    r3 = exp4["regression_3000_multiobj"]
    print(f"[Exp 4:1000_8obj] A={k1['A_interactions']} ({k1['A_software_ms']}ms) C={k1['C_interactions']} ({k1['C_software_ms']}ms) "
          f"net_saved={k1['net_saved']} sw_ratio={k1['software_time_ratio_c_over_a']}x")
    print(f"[Exp 4:3000_reg] A={r3['A_interactions']} D={r3['D_interactions']} net={r3['net_saved']} be={r3['break_even_n']}")

    exp5 = run_exp5_security_p0s_v41()
    print(f"[Exp 5:Security_P0s] sec15={exp5['section15_veto_registered_and_0_repeat_on_retry']} sec16={exp5['section16_explicit_is_hazardous_classified_hazardous']}")

    p0_v41 = run_p0_v41_safety_checks()
    assert p0_v41["all_passed"]
    ca_v41 = run_extended_native_dynamic_ca_matrix_v41(seed=52005)
    step_logs = ca_v41.pop("step_logs")
    with open("ca_2d_phase52_step_safety_logs.jsonl", "w", encoding="utf-8") as lf:
        for row in step_logs:
            lf.write(json.dumps(row, ensure_ascii=False) + "\n")
    assert ca_v41["violations"] == 0 and not ca_v41["reuses_prior_matrix"]
    print(f"[Exp 6:Safety_CA_v41] commits={ca_v41['direct_v41_executor_commits']} missions={ca_v41['executed_missions_zero_violation']} "
          f"multi_ex_exact1={p0_v41['section22_shared_env_multi_executor_exact_one']}")

    exp7 = run_v41_causal_physical_soft_rt_benchmark(n_rounds=30, seed=52006)
    assert exp7["rounds_succeeded"] == 30 and exp7["true_semantic_driven_physical_loop"] and not exp7["uses_hardcoded_rlud_sequence"]
    print(f"[Exp 7:Semantic_Phys_RT_v41] rounds={exp7['rounds_succeeded']}/30 commits={exp7['semantic_driven_physical_commits']} "
          f"e2e_p99_ms={exp7['steady_state_e2e_ms']['p99']}")

    summary = {
        "schema_version": SCHEMA_VERSION,
        "sdk_version": dkb_sdk.__version__,
        "phase": 52,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "research_boundaries": {
            "actuator_authority": False,
            "external_physics_runtime_status": "NOT_EXECUTED",
            "sensor_model_type": "SYNTHETIC_SENSOR_MODEL",
            "budget_classification": "SOFT_REALTIME_PROCESS_ISOLATION",
            "riemann_hypothesis_claim": "NONE",
        },
        "exp1_math_gateway_v41": exp1,
        "exp2_cross_scale_and_diversity_v41": exp2,
        "exp3_200_8obj_3x_dynamic_remapping_v41": exp3,
        "exp4_long_horizon_and_regression_v41": exp4,
        "exp5_security_p0s_v41": exp5,
        "exp6_p0_v41_concurrency": p0_v41,
        "exp6_extended_native_dynamic_ca_v41": ca_v41,
        "exp7_semantic_physical_soft_rt_v41": exp7,
    }
    with open("ca_2d_phase52_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"ALL PHASE 52 VERIFICATIONS PASSED in {summary['elapsed_s']}s! Wrote ca_2d_phase52_summary.json")


if __name__ == "__main__":
    main()
