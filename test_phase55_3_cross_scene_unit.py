"""Unit & integration tests for Phase 55.3 Cross-Scene Causal Method Induction (Book / Cup / Brick)."""

import hashlib
import json
import pathlib
import unittest

from dkb_sdk.cross_scene_induction_v55 import (
    CrossSceneDepGraphAgentV55,
    CrossSceneObjectEnvV55,
    StrictBlackBoxSceneProxyV55,
    build_canonical_scene_profiles_v55,
    build_unseen_transfer_scenes_v55,
    run_cross_scene_repair_benchmark_v55,
    run_negative_control_global_perturbation_v55,
)


class TestPhase55_3CrossSceneInduction(unittest.TestCase):
    def test_01_blackbox_proxy_hides_rules_and_counts_interactions(self) -> None:
        profiles = build_canonical_scene_profiles_v55()
        env = CrossSceneObjectEnvV55(profiles["cup_scene"])
        px = StrictBlackBoxSceneProxyV55(env)
        self.assertEqual(px.interaction_count, 0)
        res = px.step("flat_push")
        self.assertFalse(res["succeeded"])
        self.assertEqual(res["failure_reason"], "TILT_SPILL")
        self.assertIn("spilled(obj)", res["post"])
        self.assertEqual(px.interaction_count, 1)

    def test_02_common_causal_skeleton_and_scene_specific_constraints_book_cup_brick(self) -> None:
        profiles = build_canonical_scene_profiles_v55()
        proxies = {sid: StrictBlackBoxSceneProxyV55(CrossSceneObjectEnvV55(p)) for sid, p in profiles.items()}
        agent = CrossSceneDepGraphAgentV55()
        methods = agent.explore_and_induce(proxies)

        # Universal method `grip_lift_place` succeeds on ALL 3 scenes (Book, Cup, Brick)
        self.assertIn("method::grip_lift_place", methods)
        m_grip = methods["method::grip_lift_place"]
        self.assertEqual(m_grip.support_scenes, ("book_scene", "brick_scene", "cup_scene"))
        self.assertEqual(m_grip.negative_scenes, ())
        # Common causal skeleton across all 3 scenes:
        self.assertEqual(m_grip.common_pre, frozenset({"at_src(obj)", "gripper_free", "clamp_ready"}))
        self.assertEqual(m_grip.common_add, frozenset({"at_dst(obj)"}))
        self.assertEqual(m_grip.common_del, frozenset({"at_src(obj)"}))
        # Scene-specific precondition deltas cleanly separated:
        self.assertEqual(m_grip.scene_specific_pre["cup_scene"], frozenset({"upright(obj)"}))
        self.assertEqual(m_grip.scene_specific_pre["book_scene"], frozenset({"surface_clear"}))
        self.assertEqual(m_grip.scene_specific_pre["brick_scene"], frozenset({"lever_ready"}))

        # Restricted method `flat_push` succeeds ONLY on book_scene, fails on cup_scene & brick_scene
        m_push = methods["method::flat_push"]
        self.assertEqual(m_push.support_scenes, ("book_scene",))
        self.assertEqual(m_push.negative_scenes, ("brick_scene", "cup_scene"))
        self.assertIn("tilt_sensitive", m_push.inapplicable_attr_triggers)
        self.assertIn("high_friction", m_push.inapplicable_attr_triggers)

    def test_03_applicability_and_inapplicability_on_unseen_transfer_scenes(self) -> None:
        profiles = build_canonical_scene_profiles_v55()
        proxies = {sid: StrictBlackBoxSceneProxyV55(CrossSceneObjectEnvV55(p)) for sid, p in profiles.items()}
        agent = CrossSceneDepGraphAgentV55()
        agent.explore_and_induce(proxies)

        unseen = build_unseen_transfer_scenes_v55()
        prefer = ("method::flat_push", "method::grip_lift_place", "method::lever_slide")

        # 1) heavy_mug (tilt_sensitive + high_friction): MUST reject flat_push & zero-shot transfer grip_lift_place!
        px_mug = StrictBlackBoxSceneProxyV55(CrossSceneObjectEnvV55(unseen["heavy_mug_scene"]))
        r_mug = agent.solve_scene_with_transfer(px_mug, prefer_order=prefer)
        self.assertTrue(r_mug["solved"])
        self.assertTrue(r_mug["zero_shot_transfer"])
        self.assertEqual(r_mug["steps_used"], 1)
        self.assertEqual(r_mug["chosen_method"], "method::grip_lift_place")
        self.assertEqual(r_mug["decisions"][0]["decision"], "REJECTED")

        # 2) tall_glass (tilt_sensitive): MUST reject flat_push & zero-shot transfer grip_lift_place!
        px_glass = StrictBlackBoxSceneProxyV55(CrossSceneObjectEnvV55(unseen["tall_glass_scene"]))
        r_glass = agent.solve_scene_with_transfer(px_glass, prefer_order=prefer)
        self.assertTrue(r_glass["solved"])
        self.assertTrue(r_glass["zero_shot_transfer"])
        self.assertEqual(r_glass["steps_used"], 1)
        self.assertEqual(r_glass["chosen_method"], "method::grip_lift_place")

        # 3) flat_folder (same attributes as book): flat_push transfers zero-shot in 1 step!
        px_folder = StrictBlackBoxSceneProxyV55(CrossSceneObjectEnvV55(unseen["flat_folder_scene"]))
        r_folder = agent.solve_scene_with_transfer(px_folder, prefer_order=prefer)
        self.assertTrue(r_folder["solved"])
        self.assertTrue(r_folder["zero_shot_transfer"])
        self.assertEqual(r_folder["steps_used"], 1)
        self.assertEqual(r_folder["chosen_method"], "method::flat_push")

    def test_04_depgraph_minimal_repair_vs_global_reset_behavioral_difference_and_trajectories(self) -> None:
        bm = run_cross_scene_repair_benchmark_v55()
        dep = bm["depgraph_minimal_repair"]
        rst = bm["v41_style_global_reset"]

        # Both solve all 3 perturbed canonical scenes & all 3 unseen scenes
        for sid in ("book_scene", "cup_scene", "brick_scene"):
            self.assertTrue(dep["post_results"][sid]["solved"])
            self.assertTrue(rst["post_results"][sid]["solved"])
        for sid in ("flat_folder_scene", "heavy_mug_scene", "tall_glass_scene"):
            self.assertTrue(dep["unseen_transfer_results"][sid]["solved"])
            self.assertTrue(rst["unseen_transfer_results"][sid]["solved"])

        # DepGraph minimal repair preserves unaffected methods & saves interactions with genuinely distinct trajectory!
        self.assertEqual(dep["unaffected_laws_preserved"], ["method::grip_lift_place", "method::lever_slide"])
        self.assertEqual(dep["post_perturbation_interactions"], 3)
        self.assertEqual(rst["post_perturbation_interactions"], 12)
        self.assertEqual(bm["post_perturbation_interactions_saved"], 9)
        self.assertTrue(bm["trajectories_differ"])

    def test_05_all_122_original_v41_files_remain_byte_identical(self) -> None:
        root = pathlib.Path(__file__).resolve().parent
        m41 = json.loads((root / "MANIFEST_SHA256_V41.json").read_text(encoding="utf-8"))
        self.assertEqual(len(m41["files"]), 122)
        for rel, meta in m41["files"].items():
            p = root / rel
            self.assertTrue(p.exists(), f"Missing v41 file: {rel}")
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), meta["sha256"], f"Modified v41 file: {rel}")


    def test_06_negative_control_global_perturbation_shows_zero_savings(self) -> None:
        """Claude REPLY.md suggestion: Negative control where all constraints fail -> minimal repair saves 0 interactions."""
        nc = run_negative_control_global_perturbation_v55()
        self.assertEqual(nc["post_perturbation_interactions_saved"], 0)
        self.assertEqual(nc["depgraph_minimal_repair"]["preserved_verified_methods"], [])
        self.assertTrue(nc["depgraph_minimal_repair"]["all_unsolvable_under_total_fault"])
        self.assertTrue(nc["v41_style_global_reset"]["all_unsolvable_under_total_fault"])

if __name__ == "__main__":
    unittest.main()
