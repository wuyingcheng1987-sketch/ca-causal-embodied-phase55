"""反例 2：“保留的无关失败缓存”在 v53 代码中是在清除之前计数的。本脚本给 v53 打一个只读插桩，
统计每次修复之后 failed_states_by_action 中真正剩下的（且不是 chosen 的）条目数。
用法：python3 probe_preserved_after_evict.py <phase53_2_sdk 目录的绝对路径>"""
import sys, random, inspect, textwrap
sys.path.insert(0, sys.argv[1])
import dkb_sdk.causal_dep_graph_v53 as m
from dkb_sdk.relational_causal_v39 import build_multistep_shared_tool_env_v39
from dkb_sdk.relational_causal_v40 import StrictBlackBoxEnvProxyV40
from dkb_sdk.relational_causal_v41 import EquivalenceStoreV41, learn_param_laws_blackbox_v41

src = textwrap.dedent(inspect.getsource(m.DepGraphAwareCausalAgentV53.solve_task_v53_depgraph))
# 在清除完成（active_plan.clear() 之前）插入真实剩余计数
lines = src.splitlines(keepends=True)
out = []
for ln in lines:
    if ln.strip() == "active_plan.clear()" and "PRED" not in ln:
        ind = ln[:len(ln) - len(ln.lstrip())]
        out.append(f"{ind}self.stats['actual_remaining_after_evict'] = self.stats.get('actual_remaining_after_evict', 0) + sum(1 for a_k in failed_states_by_action if a_k != chosen)\n")
    out.append(ln)
ns = dict(m.__dict__)
exec("".join(out), ns)
m.DepGraphAwareCausalAgentV53.solve_task_v53_depgraph = ns["solve_task_v53_depgraph"]

laws, _ = learn_param_laws_blackbox_v41(StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39("tr_532_200", 1, random.Random(5200), False, False, False)), "L41")
st = EquivalenceStoreV41()
for lw in laws: st.param_laws[lw.law_id] = lw
rep = act = inter = 0
for g in range(200):
    raw = build_multistep_shared_tool_env_v39(f"h2h_C_v53_depgraph_minimal_repair_{g}", 7, random.Random(85000 + g), True, True, True)
    px = StrictBlackBoxEnvProxyV40(raw); rng = random.Random(95000 + g); done = set()
    def hook(_e, si):
        if si in (10, 24, 38) and si not in done:
            done.add(si); a0, a1 = rng.sample(list(raw.action_space), 2)
            raw._operators[a0], raw._operators[a1] = raw._operators[a1], raw._operators[a0]
    ag = m.DepGraphAwareCausalAgentV53(st, seed=52 + g, use_hist_classes=True)
    r = ag.solve_task_v53_depgraph(px, max_steps_per_stage=180, shift_hook=hook)
    rep += ag.stats["unaffected_fail_cache_preserved_total"]; act += ag.stats.get("actual_remaining_after_evict", 0); inter += r["total_interactions"]
print(f"插桩后总交互次数（应与报告 9268 一致）：{inter}")
print(f"报告口径（清除前计数）：{rep}")
print(f"清除后实际剩余（不含 chosen）：{act}")
