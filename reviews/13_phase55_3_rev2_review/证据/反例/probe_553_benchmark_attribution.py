"""反例 J / K：跨场景基准的收益归因。
J：负向对照把“全局重置”基线换成了不重新探索的版本；若沿用正向基准的基线定义（清空后重新探索三个场景），
   在三类约束同时失效时，“最小修复”仍显示节省 9 次交互——说明正向基准的 9 次节省主要来自基线的重新探索开销，而非扰动的局部性。
K：不用依赖图、只按 ACTION_ENV_CONSTRAINT_MAP 字典把对应方法标为不可用的“字典定向失效”智能体，与依赖图得到完全相同的 3 次交互。
用法：python3 probe_553_benchmark_attribution.py <仓库检出目录的绝对路径>"""
import sys
sys.path.insert(0, sys.argv[1])
import dkb_sdk.cross_scene_induction_v55 as m

P = m.build_canonical_scene_profiles_v55()
prefer = ("method::flat_push", "method::grip_lift_place", "method::lever_slide")

def run(faults, mode):
    envs = {sid: m.CrossSceneObjectEnvV55(p) for sid, p in P.items()}
    px = {sid: m.StrictBlackBoxSceneProxyV55(e) for sid, e in envs.items()}
    ag = m.CrossSceneDepGraphAgentV55(); ag.explore_and_induce(px)
    init = sum(p.interaction_count for p in px.values())
    for e in envs.values():
        for f in faults: e.set_env_fault(f, True)
    fault_to_tag = {"surface_sticky": "env_surface_friction", "gripper_fault": "env_gripper_clamp", "lever_jammed": "env_lever_clearance"}
    if mode == "depgraph":
        for f in faults: ag.dep_graph.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", fault_to_tag[f], reason="probe")
    elif mode == "reset_reexplore":            # 正向基准中的基线定义
        ag.concrete_memory.clear_all(); ag.explore_and_induce(px)
    elif mode == "dict_targeted":              # 不用依赖图：按固定字典把受影响动作的方法删掉
        bad = {a for a, tag in m.ACTION_ENV_CONSTRAINT_MAP.items() if tag in {fault_to_tag[f] for f in faults}}
        for a in bad: ag.method_memory.methods.pop(f"method::{a}", None)
    for sid in ("book_scene", "cup_scene", "brick_scene"):
        ag.solve_scene_with_transfer(px[sid], prefer_order=prefer)
    return sum(p.interaction_count for p in px.values()) - init

print("== 反例 J：负向对照沿用正向基准的基线定义（清空后重新探索）")
allf = ["surface_sticky", "gripper_fault", "lever_jammed"]
d, r = run(allf, "depgraph"), run(allf, "reset_reexplore")
print(f"  三类约束全部失效：depgraph = {d}，reset_reexplore = {r}，节省 = {r - d}（gate 报告的负向对照为 0）")
d1, r1 = run(["surface_sticky"], "depgraph"), run(["surface_sticky"], "reset_reexplore")
print(f"  仅 surface_sticky 局部失效：depgraph = {d1}，reset_reexplore = {r1}，节省 = {r1 - d1}")
print("  -> 局部扰动与全局扰动下“节省”相同，节省主要来自基线的 9 次重新探索，而非扰动局部性。")

print("== 反例 K：不使用依赖图的字典定向失效")
print(f"  surface_sticky：depgraph = {run(['surface_sticky'], 'depgraph')}，dict_targeted = {run(['surface_sticky'], 'dict_targeted')}")
print("  -> 在一对一的 ACTION_ENV_CONSTRAINT_MAP 下，依赖图相对一个字典查表没有额外收益；且扰动对应的约束标签由基准直接告知（未经检测）。")
