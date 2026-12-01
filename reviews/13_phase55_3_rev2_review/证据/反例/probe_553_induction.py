"""反例 L / M：不适用条件归纳与“未见场景”。
L：inapplicable_attr_triggers = 负例场景属性并集 − 正例场景属性并集，会把与失败无因果关系的属性（以及由状态前置缺失导致的失败）
   归为“不适用触发属性”，造成合法场景被错误拒绝。
M：三个“未见场景”中，两个与训练场景的属性和初始状态完全相同。
用法：python3 probe_553_induction.py <仓库检出目录的绝对路径>"""
import sys
sys.path.insert(0, sys.argv[1])
import dkb_sdk.cross_scene_induction_v55 as m

P = m.build_canonical_scene_profiles_v55()
px = {sid: m.StrictBlackBoxSceneProxyV55(m.CrossSceneObjectEnvV55(p)) for sid, p in P.items()}
ag = m.CrossSceneDepGraphAgentV55(); meth = ag.explore_and_induce(px)
for mid, mm in sorted(meth.items()):
    print(f"  {mid}: 正例 {mm.support_scenes} 负例 {mm.negative_scenes} 触发属性 {sorted(mm.inapplicable_attr_triggers)}")
fr = {r.scene_id + '/' + r.action_schema: r.failure_reason for r in ag.concrete_memory.skills.values() if not r.succeeded}
print("  失败原因：", fr)

print("== 反例 L-1：中等接触面、低摩擦、可平推的物体，被错误拒绝 flat_push")
prof = m.SceneProfileV55("medium_box_scene", "medium_box", frozenset({"contact_medium", "shape_stable", "low_friction", "tilt_safe"}),
                         frozenset({"at_src(obj)", "gripper_free", "surface_clear"}), frozenset({"at_dst(obj)"}))
env = m.CrossSceneObjectEnvV55(prof); truth = env.step("flat_push")["succeeded"]; env.reset()
print("  环境实际：flat_push 成功 =", truth, "| 方法判定：", ag.method_memory.evaluate_applicability("method::flat_push", prof.attributes, prof.initial_atoms))

print("== 反例 L-2：具备 lever_ready 的低摩擦刚体，被错误拒绝 lever_slide（book 的失败原因是缺少 lever_ready 状态，却被归为属性）")
prof2 = m.SceneProfileV55("light_block_scene", "light_block", frozenset({"contact_large", "shape_stable", "low_friction", "tilt_safe"}),
                          frozenset({"at_src(obj)", "lever_ready"}), frozenset({"at_dst(obj)"}))
env2 = m.CrossSceneObjectEnvV55(prof2); truth2 = env2.step("lever_slide")["succeeded"]
print("  环境实际：lever_slide 成功 =", truth2, "| 方法判定：", ag.method_memory.evaluate_applicability("method::lever_slide", prof2.attributes, prof2.initial_atoms))
r = ag.solve_scene_with_transfer(m.StrictBlackBoxSceneProxyV55(m.CrossSceneObjectEnvV55(prof2)))
print("  求解结果：", {k: r[k] for k in ("solved", "steps_used", "zero_shot_transfer", "chosen_method")})

print("== 反例 M：“未见场景”与训练场景对比")
U = m.build_unseen_transfer_scenes_v55()
for uid, u in sorted(U.items()):
    same = [sid for sid, p in P.items() if p.attributes == u.attributes and p.initial_atoms == u.initial_atoms and p.goal_atoms == u.goal_atoms]
    print(f"  {uid}: 与训练场景完全相同 = {same or '否（新组合）'}")
