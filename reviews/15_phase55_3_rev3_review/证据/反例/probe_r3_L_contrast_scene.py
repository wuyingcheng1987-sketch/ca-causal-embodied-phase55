"""反例 L3：L-1/L-2 的修复依赖新增的训练场景 slide_tray_scene。去掉它，触发属性立即退回旁观属性，L-1/L-2 重新被误拒。
另外 slide_tray_scene 同时带有 contact_small 与 contact_medium（同一物体上互斥的接触面描述）。
用法：python3 probe_r3_L_contrast_scene.py <phase55_3_rev3_sdk 目录的绝对路径>"""
import sys
sys.path.insert(0, sys.argv[1])
import dkb_sdk.cross_scene_induction_v55 as m

P = m.build_canonical_scene_profiles_v55()
U = m.build_unseen_transfer_scenes_v55()
print("slide_tray_scene 属性：", sorted(P["slide_tray_scene"].attributes))
for label, prof in (("含 slide_tray_scene（交付版本）", P), ("去掉 slide_tray_scene", {k: v for k, v in P.items() if k != "slide_tray_scene"})):
    ag = m.CrossSceneDepGraphAgentV55()
    meths = ag.explore_and_induce({sid: m.StrictBlackBoxSceneProxyV55(m.CrossSceneObjectEnvV55(p)) for sid, p in prof.items()})
    l1 = ag.method_memory.evaluate_applicability("method::flat_push", U["medium_box_scene"].attributes, U["medium_box_scene"].initial_atoms)
    l2 = ag.method_memory.evaluate_applicability("method::lever_slide", U["light_block_scene"].attributes, U["light_block_scene"].initial_atoms)
    print(f"== {label}")
    print("   flat_push 触发属性：", sorted(meths["method::flat_push"].inapplicable_attr_triggers))
    print("   lever_slide 触发属性：", sorted(meths["method::lever_slide"].inapplicable_attr_triggers))
    print("   L-1 medium_box/flat_push：", l1, "| L-2 light_block/lever_slide：", l2)

print("== 新旁观属性：训练负例中出现、正例中从未出现的无关属性仍会成为触发属性")
P2 = dict(P)
cup = P["cup_scene"]
P2["cup_scene"] = m.SceneProfileV55(cup.scene_id, cup.object_type, cup.attributes | {"glossy_finish"}, cup.initial_atoms, cup.goal_atoms)
ag = m.CrossSceneDepGraphAgentV55()
meths = ag.explore_and_induce({sid: m.StrictBlackBoxSceneProxyV55(m.CrossSceneObjectEnvV55(p)) for sid, p in P2.items()})
box = m.SceneProfileV55("glossy_box_scene", "glossy_box", frozenset({"contact_medium", "shape_stable", "low_friction", "tilt_safe", "glossy_finish"}),
                        frozenset({"at_src(obj)", "surface_clear"}), frozenset({"at_dst(obj)"}))
env = m.CrossSceneObjectEnvV55(box); truth = env.step("flat_push")["succeeded"]
print("   flat_push 触发属性：", sorted(meths["method::flat_push"].inapplicable_attr_triggers))
print("   glossy_box_scene：环境实际 flat_push 成功 =", truth, "| 方法判定：", ag.method_memory.evaluate_applicability("method::flat_push", box.attributes, box.initial_atoms))
