"""Unit tests for Phase 53.1 baseline module (`dkb_sdk/phase53_baseline.py`)."""

import pathlib
import unittest

from dkb_sdk.phase53_baseline import (
    PHASE53_STAGE,
    BASELINE_SDK_VERSION,
    DeltaEvent,
    CandidateResponse,
    PhysicsFeedbackRecord,
    SafetyVerdict,
    StageGateResult,
    inspect_v41_codebase_inventory,
    run_v41_known_failure_probes,
)


class TestPhase53_1BaselineUnit(unittest.TestCase):
    def test_01_stage_constants_and_contracts(self) -> None:
        self.assertEqual(PHASE53_STAGE, "53.1")
        self.assertEqual(BASELINE_SDK_VERSION, "41.0.0")
        ev = DeltaEvent(1, frozenset({"a(x)"}), frozenset({"b(x)"}), (3, 7), "TEST")
        self.assertEqual(ev.changed_unit_ids, (3, 7))
        cr = CandidateResponse("CA_PLUGIN", (("act_0", 0.9),), frozenset({"g(x)"}), frozenset(), 0.95, 0.12)
        self.assertEqual(cr.plugin_name, "CA_PLUGIN")
        sv = SafetyVerdict(True, "SAFE", "dig123", 1, "perm_1")
        self.assertTrue(sv.allowed)
        sg = StageGateResult("53.1", "PASS", "Baseline established")
        self.assertEqual(sg.status, "PASS")

    def test_02_feedback_source_strict_provenance_validation(self) -> None:
        ok = PhysicsFeedbackRecord(1, "SOFTWARE_DICT_STATE", True, frozenset({"ok(a)"}))
        self.assertEqual(ok.feedback_source, "SOFTWARE_DICT_STATE")
        with self.assertRaises(ValueError):
            PhysicsFeedbackRecord(1, "REAL_HARDWARE_CLAIM", True, frozenset())
        with self.assertRaises(ValueError):
            StageGateResult("53.1", "UNKNOWN_BAD_STATUS", "invalid")

    def test_03_codebase_inventory_honest_classification(self) -> None:
        root = pathlib.Path(__file__).resolve().parent
        inv = inspect_v41_codebase_inventory(root)
        self.assertGreaterEqual(inv["v41_historical_modules_count"], 100)
        self.assertIn("relational_causal_v41.py", inv["core_module_dependencies"])
        self.assertIn("math_gateway_v41.py", inv["core_module_dependencies"])
        self.assertIn("safety_veto_v41.py", inv["core_module_dependencies"])
        # Honestly reflects what is NOT yet implemented in v41
        self.assertEqual(inv["v41_presence_counts"]["drosophila_or_kenyon_files"], 0)
        self.assertEqual(inv["v41_presence_counts"]["qwen_files"], 0)
        self.assertEqual(inv["capability_matrix"]["phase53_2_causal_dep_graph"], "NOT_IMPLEMENTED")
        self.assertEqual(inv["capability_matrix"]["v41_semantic_physical_closed_loop"], "SIMULATED_SOFTWARE_DICT_ONLY")

    def test_04_known_v41_failure_probes_reproduce_honestly(self) -> None:
        root = pathlib.Path(__file__).resolve().parent
        probes = run_v41_known_failure_probes(root)
        by_id = {p["probe_id"]: p for p in probes}
        # All 4 known v41 baseline defects MUST be honestly reproduced on untouched v41 code!
        self.assertTrue(by_id["F1_V41_INVALID_ESCAPES_UNDER_W_ERROR"]["reproduced"])
        self.assertTrue(by_id["F2_V41_HARDCODED_SEMANTIC_LOOP_FLAGS"]["reproduced"])
        self.assertTrue(by_id["F3_V41_LOCAL_REPAIR_GLOBAL_FAILURE_CACHE_WIPE"]["reproduced"])
        self.assertTrue(by_id["F4_V41_SOFTWARE_DICT_STATE_NOT_PHYSICS_ENGINE"]["reproduced"])


if __name__ == "__main__":
    unittest.main()
