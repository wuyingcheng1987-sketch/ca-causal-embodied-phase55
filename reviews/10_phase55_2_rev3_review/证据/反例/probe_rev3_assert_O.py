"""新反例 D：图-智能体一致性检查用的是 assert，python -O 下不会执行，但计数器照样累加。
用法：python3 -O probe_assert_O.py <phase55_2_rev3_sdk 目录的绝对路径>"""
import sys, random
sys.path.insert(0, sys.argv[1])
import dkb_sdk.causal_dep_graph_v53 as m
from dkb_sdk.relational_causal_v39 import build_multistep_shared_tool_env_v39
from dkb_sdk.relational_causal_v40 import StrictBlackBoxEnvProxyV40
from dkb_sdk.relational_causal_v41 import EquivalenceStoreV41, learn_param_laws_blackbox_v41
print("assert 是否生效（__debug__）:", __debug__)
laws, _ = learn_param_laws_blackbox_v41(StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39("tr", 1, random.Random(5200), False, False, False)), "L41")
st = EquivalenceStoreV41()
for lw in laws: st.param_laws[lw.law_id] = lw
# 人为制造分歧：让图在每次修复时多记一条失败缓存，智能体并不知道
orig = m.CausalDepGraphV53.apply_minimal_repair
def tampered(self, *a, **k):
    tx = orig(self, *a, **k); self.failure_cache.setdefault("__ghost__", set()).add("s"); return tx
m.CausalDepGraphV53.apply_minimal_repair = tampered
raw = build_multistep_shared_tool_env_v39("g0", 7, random.Random(85000), True, True, True)
px = StrictBlackBoxEnvProxyV40(raw); rng = random.Random(95000); done = set()
def hook(_e, si):
    if si in (10, 24, 38) and si not in done:
        done.add(si); a0, a1 = rng.sample(list(raw.action_space), 2)
        raw._operators[a0], raw._operators[a1] = raw._operators[a1], raw._operators[a0]
ag = m.DepGraphAwareCausalAgentV53(st, seed=52, use_hist_classes=True)
try:
    ag.solve_task_v53_depgraph(px, max_steps_per_stage=180, shift_hook=hook)
    print("图与智能体状态已人为分歧，但运行结束未报错；graph_agent_consistency_checks_passed =", ag.stats["graph_agent_consistency_checks_passed"])
except (AssertionError, RuntimeError) as e:
    print("分歧被拦截：", e)
