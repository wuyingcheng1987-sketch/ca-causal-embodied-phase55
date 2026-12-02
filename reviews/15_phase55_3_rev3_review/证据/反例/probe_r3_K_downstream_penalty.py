"""反例 K2：dict_direct_only 相对 depgraph 的“多浪费 1 步”不是环境中的真实交互，而是基准脚本按状态直接加的 1。
用法：python3 probe_r3_K_downstream_penalty.py <phase55_3_rev3_sdk 目录的绝对路径>"""
import sys
sys.path.insert(0, sys.argv[1])
import dkb_sdk.cross_scene_induction_v55 as m

suite = m._evaluate_suite_under_faults(["surface_sticky"])
for pol in ("depgraph_minimal_auto", "dict_direct_only_auto"):
    r = suite[pol]
    real = r["post_perturbation_interactions"] - r["downstream_calibration_wasted_steps"]
    steps = [t for t in r["trajectory"] if t.get("phase") in ("transfer", "fallback_probe")]
    synth = [t for t in r["trajectory"] if t.get("phase") == "downstream_calibration_attempt"]
    print(f"{pol}: 报告交互 = {r['post_perturbation_interactions']}，其中环境真实 step = {real}，"
          f"脚本追加的“下游校准”= {r['downstream_calibration_wasted_steps']}，轨迹中的合成条目 = {len(synth)}")
print("环境可执行动作：", m.CrossSceneObjectEnvV55.ACTIONS, "（不存在校准动作，law::calibrate_slide_track 无对应 step）")
a = m.CrossSceneDepGraphAgentV55()
px = {sid: m.StrictBlackBoxSceneProxyV55(m.CrossSceneObjectEnvV55(p)) for sid, p in m.build_canonical_scene_profiles_v55().items()}
meths = a.explore_and_induce(px)
print("归纳出的方法：", sorted(meths), "| 依赖图中的规律：", sorted(a.dep_graph.laws), "-> law::calibrate_slide_track 不是归纳得到的，而是在 _sync_dep_graph 中写死注册")
