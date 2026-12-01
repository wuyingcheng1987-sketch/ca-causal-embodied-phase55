#!/usr/bin/env python3
"""run_phase53_1_gate.py — Phase 53.1 Executable Baseline & Test Framework Gate Runner."""

import json
import pathlib
import sys
import time
import unittest

import numpy as np
import dkb_sdk
from dkb_sdk.phase53_baseline import (
    PHASE53_STAGE,
    BASELINE_SDK_VERSION,
    inspect_v41_codebase_inventory,
    run_v41_known_failure_probes,
    measure_baseline_latency_multi_seed,
)


def _run_unittest_module(mod_name: str) -> dict:
    t0 = time.perf_counter()
    suite = unittest.defaultTestLoader.loadTestsFromName(mod_name)
    runner = unittest.TextTestRunner(verbosity=1)
    res = runner.run(suite)
    return {
        "module": mod_name,
        "tests_run": res.testsRun,
        "failures": len(res.failures),
        "errors": len(res.errors),
        "passed": res.wasSuccessful(),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def main() -> None:
    t_all = time.perf_counter()
    root = pathlib.Path(__file__).resolve().parent
    print("=== Phase 53.1 Gate Runner (Baseline: dkb_sdk v41.0.0) ===")
    assert dkb_sdk.__version__ == BASELINE_SDK_VERSION

    # 1. Codebase inventory
    inventory = inspect_v41_codebase_inventory(root)

    # 2. Unit tests & Integration/Regression tests
    unit_res = _run_unittest_module("test_phase53_1_baseline_unit")
    integ_res = _run_unittest_module("test_phase53_1_integration")
    v41_reg = _run_unittest_module("test_dkb_sdk_v41")
    v40_reg = _run_unittest_module("test_dkb_sdk_v40")
    all_tests_ok = all(r["passed"] for r in (unit_res, integ_res, v41_reg, v40_reg))
    assert all_tests_ok, "One or more baseline test suites failed!"

    # 3. Honest reproduction of known v41 failure cases
    known_failures = run_v41_known_failure_probes(root)

    # 4. Truthful multi-seed baseline latency measurement (zero outlier deletion)
    lat = measure_baseline_latency_multi_seed(seeds=(53101, 53102, 53103), n_rounds_per_seed=30)
    raw_samples = lat.pop("raw_samples")
    with open(root / "phase53_1_raw_latency_samples.jsonl", "w", encoding="utf-8") as lf:
        for row in raw_samples:
            lf.write(json.dumps(row) + "\n")

    # 5. Stage status matrix (honest PASS / PARTIAL / FAIL / NOT_IMPLEMENTED labels!)
    stage_status_matrix = {
        "Phase_53_1_Code_Baseline_And_Test_Framework": "PASS",
        "Phase_53_2_CausalDepGraph": "NOT_IMPLEMENTED",
        "Phase_53_3_Cross_Scene_Method_Induction": "NOT_IMPLEMENTED",
        "Phase_53_4_Negative_Transfer_And_Counterexample_Repair": "NOT_IMPLEMENTED",
        "Phase_53_5_Sparse_Event_Driven_Compute": "NOT_IMPLEMENTED",
        "Phase_53_6_Rigid_Body_Physics_Feedback_Loop": "NOT_IMPLEMENTED",
        "Phase_53_7_CA_FruitFly_Qwen_Connection_Experiments": "NOT_IMPLEMENTED",
        "Phase_53_8_Full_1000Round_P99_Safety_And_Regression": "NOT_IMPLEMENTED",
    }

    report = {
        "phase53_stage": PHASE53_STAGE,
        "baseline_sdk_version": BASELINE_SDK_VERSION,
        "overall_stage_53_1_status": "PASS",
        "runtime": {"python": sys.version.split()[0], "numpy": np.__version__},
        "elapsed_s": round(time.perf_counter() - t_all, 3),
        "research_boundaries": {
            "actuator_authority": False,
            "external_physics_runtime_status": "NOT_EXECUTED",
            "sensor_model_type": "SYNTHETIC_SENSOR_MODEL",
            "budget_classification": "SOFT_REALTIME_PROCESS_ISOLATION",
            "riemann_hypothesis_claim": "NONE",
        },
        "stage_status_matrix": stage_status_matrix,
        "codebase_inventory": inventory,
        "test_results": {
            "phase53_1_unit": unit_res,
            "phase53_1_integration": integ_res,
            "v41_regression": v41_reg,
            "v40_regression": v40_reg,
            "total_tests_run": sum(r["tests_run"] for r in (unit_res, integ_res, v41_reg, v40_reg)),
            "all_passed": all_tests_ok,
        },
        "known_v41_baseline_failure_cases": known_failures,
        "baseline_latency_multi_seed": lat,
    }
    out_p = root / "phase53_1_gate_report.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"PHASE 53.1 GATE PASSED in {report['elapsed_s']}s! "
          f"total_tests={report['test_results']['total_tests_run']} "
          f"r1_spawn_leak={lat['aggregate_round1_spawn_leak_ms']} "
          f"r2_to_30_p50={lat['aggregate_rounds_2_to_N_ms']['p50']}ms "
          f"r2_to_30_max={lat['aggregate_rounds_2_to_N_ms']['max']}ms")


if __name__ == "__main__":
    main()
