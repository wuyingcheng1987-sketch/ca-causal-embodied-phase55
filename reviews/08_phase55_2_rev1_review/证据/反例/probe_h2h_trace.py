"""反例 1：v53 与 v41 在 200 组中的逐步动作序列是否完全相同；以及“保留失败缓存”指标在清除之后实际剩余多少。
用法：python3 probe_h2h_trace.py <phase53_2_sdk 目录的绝对路径>"""
import sys, random
sys.path.insert(0, sys.argv[1])
from dkb_sdk.relational_causal_v39 import build_multistep_shared_tool_env_v39
from dkb_sdk.relational_causal_v40 import StrictBlackBoxEnvProxyV40
from dkb_sdk.relational_causal_v41 import EquivalenceStoreV41, UnifiedCausalTransferAgentV41, learn_param_laws_blackbox_v41
import dkb_sdk.causal_dep_graph_v53 as m

laws, _ = learn_param_laws_blackbox_v41(StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39("tr_532_200", 1, random.Random(5200), False, False, False)), "L41")
st = EquivalenceStoreV41()
for lw in laws: st.param_laws[lw.law_id] = lw

class Rec:
    def __init__(self, px): self.px = px; self.trace = []
    def __getattr__(self, k): return getattr(self.px, k)
    def step(self, a):
        self.trace.append(a); return self.px.step(a)

def run(kind, g):
    raw = build_multistep_shared_tool_env_v39(f"probe_{g}", 7, random.Random(85000 + g), True, True, True)
    px = Rec(StrictBlackBoxEnvProxyV40(raw))
    rng = random.Random(95000 + g); done = set()
    def hook(_e, si):
        if si in (10, 24, 38) and si not in done:
            done.add(si); a0, a1 = rng.sample(list(raw.action_space), 2)
            raw._operators[a0], raw._operators[a1] = raw._operators[a1], raw._operators[a0]
    if kind == "v41":
        r = UnifiedCausalTransferAgentV41(st, seed=52 + g, use_hist_classes=True, repair_mode="local").solve_task_v41(px, max_steps_per_stage=180, shift_hook=hook)
        return r["total_interactions"], px.trace, None, None
    ag = m.DepGraphAwareCausalAgentV53(st, seed=52 + g, use_hist_classes=True)
    r = ag.solve_task_v53_depgraph(px, max_steps_per_stage=180, shift_hook=hook)
    return r["total_interactions"], px.trace, ag.stats["unaffected_fail_cache_preserved_total"], ag.dep_graph

same_trace = 0; reported = 0
for g in range(200):
    i41, t41, _, _ = run("v41", g)
    i53, t53, pres, dg = run("v53", g)
    same_trace += int(t41 == t53); reported += pres
print(f"200 组中，v53 与 v41 逐步动作序列完全相同的组数：{same_trace}/200")
print(f"报告口径的 unaffected_fail_cache_preserved_total 合计：{reported}")
