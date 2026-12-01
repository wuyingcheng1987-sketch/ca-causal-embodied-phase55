"""Phase 55.3 (Rev 2) Gate Runner — Cross-Scene Causal Method Induction + DepGraph P1/P2 Closure & Fuzz Invariants."""

import hashlib
import json
import pathlib
import platform
import sys
import time
import unittest

from dkb_sdk.cross_scene_induction_v55 import run_cross_scene_repair_benchmark_v55, run_negative_control_global_perturbation_v55


def verify_122_v41_files(root: pathlib.Path) -> bool:
    m41 = json.loads((root / "MANIFEST_SHA256_V41.json").read_text(encoding="utf-8"))
    if len(m41["files"]) != 122:
        raise RuntimeError(f"Expected 122 v41 files, found {len(m41['files'])}")
    for rel, meta in m41["files"].items():
        p = root / rel
        if not p.exists():
            raise RuntimeError(f"Missing v41 file: {rel}")
        if hashlib.sha256(p.read_bytes()).hexdigest() != meta["sha256"]:
            raise RuntimeError(f"Modified v41 file: {rel}")
    return True


def main() -> int:
    t0 = time.perf_counter()
    root = pathlib.Path(__file__).resolve().parent
    print("=== Phase 55.3 (Rev 2) Gate Runner (Cross-Scene Induction + DepGraph P1/P2 & Fuzz) ===")

    verify_122_v41_files(root)

    suite_names = [
        "test_phase55_3_cross_scene_unit",
        "test_phase55_3_fuzz_invariants",
        "test_phase53_2_depgraph_unit",
        "test_phase53_2_depgraph_integration",
        "test_phase53_1_baseline_unit",
        "test_phase53_1_integration",
        "test_dkb_sdk_v41",
        "test_dkb_sdk_v40",
    ]
    loader = unittest.TestLoader()
    suite_results = {}
    total_tests = 0
    for name in suite_names:
        s = loader.loadTestsFromName(name)
        res = unittest.TextTestRunner(verbosity=0).run(s)
        suite_results[name] = {
            "tests_run": res.testsRun,
            "failures": len(res.failures),
            "errors": len(res.errors),
            "ok": res.wasSuccessful(),
        }
        total_tests += res.testsRun
        if not res.wasSuccessful():
            print(f"SUITE FAILED: {name}")
            return 1

    bm = run_cross_scene_repair_benchmark_v55()
    nc = run_negative_control_global_perturbation_v55()
    elapsed_s = round(time.perf_counter() - t0, 3)

    report = {
        "phase55_stage": "55.3_rev2",
        "baseline_sdk_version": "v41.0.0",
        "v41_122_original_files_byte_identical": True,
        "overall_stage_55_3_rev2_status": "PASS",
        "claude_rev4_followups_closed": {
            "P1_counterexample_G_revoked_law_binding_rollback": "CLOSED",
            "P2_observation_H_finalize_tx_unblocks_stack": "CLOSED",
            "fuzz_2000_sequences_50000_ops_invariants": "INTEGRATED_IN_GATE",
        },
        "research_boundaries": {
            "actuator_authority": False,
            "external_physics_runtime_status": "NOT_EXECUTED",
            "sensor_model_type": "SYNTHETIC_SENSOR_MODEL",
            "budget_classification": "SOFT_REALTIME_PROCESS_ISOLATION",
            "riemann_hypothesis_claim": "NONE",
        },
        "runtime": {
            "python_version": platform.python_version(),
            "optimize_flag": sys.flags.optimize,
        },
        "elapsed_s": elapsed_s,
        "total_tests_run": total_tests,
        "test_suites": suite_results,
        "cross_scene_repair_benchmark": bm,
        "negative_control_global_perturbation": nc,
    }
    (root / "phase55_3_rev2_gate_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    dep = bm["depgraph_minimal_repair"]
    rst = bm["v41_style_global_reset"]
    print(
        f"[Cross-Scene Benchmark] depgraph_post_pert={dep['post_perturbation_interactions']} "
        f"| global_reset_post_pert={rst['post_perturbation_interactions']} "
        f"| saved={bm['post_perturbation_interactions_saved']} "
        f"| trajectories_differ={bm['trajectories_differ']} "
        f"| unseen_zero_shot_steps={dep['unseen_transfer_interactions']}/3"
    )
    print(f"PHASE 55.3 REV 2 GATE PASSED in {elapsed_s}s! total_tests={total_tests}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
