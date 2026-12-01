"""Rev 2 新反例。
用法：python3 probe_rev2_new.py <phase55_2_rev2_sdk 目录的绝对路径>"""
import sys
sys.path.insert(0, sys.argv[1])
from dkb_sdk.causal_dep_graph_v53 import CausalDepGraphV53

print("== 新反例 A：修复之后、回滚之前的非事务写入，会被快照回滚静默抹掉")
g = CausalDepGraphV53()
g.register_law("L1", ["p"], [], ["q"], [], env_constraints=["c1"])
tx = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c1").tx_id
g.register_law("L3", ["x"], [], ["y"], [])                 # 修复之后新学到的规律
g.register_action_binding("a7", "L3", {"?v": "o1"})       # 修复之后新建立的动作绑定
g.register_failure_cache("a9", "s42")                      # 修复之后新记录的失败
print("  回滚前：L3 在图中 =", "L3" in g.laws, "| a7 绑定 =", "a7" in g.action_bindings, "| a9 失败缓存 =", "a9" in g.failure_cache)
ok = g.rollback_repair(tx)
print("  回滚 tx 返回", ok, "后：L3 在图中 =", "L3" in g.laws, "| a7 绑定 =", "a7" in g.action_bindings, "| a9 失败缓存 =", "a9" in g.failure_cache, "（无报错、无审计记录）")
print("  audit_log 事件：", [e["event"] for e in g.audit_log])

print("== 新反例 B：重新注册可绕过 REVOKED 终态，且不留审计记录")
g = CausalDepGraphV53()
g.register_law("L", ["p"], [], ["q"], [], env_constraints=["c"])
g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c")
g.revalidate_law("L", False, evidence="复测失败")
n_before = len(g.audit_log)
g.register_law("L", ["p"], [], ["q"], [], env_constraints=["c"])   # 默认 status="VERIFIED"
print("  重新注册后 L =", g.laws["L"].status, "| 新增审计记录条数 =", len(g.audit_log) - n_before)

print("== 新反例 C：三色 DFS 为递归实现，长依赖链会触发 RecursionError")
g = CausalDepGraphV53()
N = 1500
# 批量构造：直接写节点后统一重建，避免 register_law 每次 O(N^2) 重建边
for i in range(N):
    g.register_law(f"K{i}", [f"p{i}"], [], [f"p{i+1}"], [], env_constraints=["shared"]) if i < 3 else None
import dkb_sdk.causal_dep_graph_v53 as m
for i in range(3, N):
    g.laws[f"K{i}"] = m.LawNodeV53(f"K{i}", frozenset([f"p{i}"]), frozenset(), frozenset([f"p{i+1}"]), frozenset(), frozenset(["shared"]))
    g._constraint_to_laws.setdefault("shared", set()).add(f"K{i}")
    g._law_to_actions.setdefault(f"K{i}", set())
g._rebuild_law_to_law_verified_edges()
try:
    imp = g.identify_affected("ENV_CONSTRAINT_CHANGE", "shared")
    print(f"  {N} 条链式规律：正常返回，direct = {len(imp.direct_laws)}")
except RecursionError as e:
    print(f"  {N} 条共享同一约束的链式规律：RecursionError（{e}）")
