"""依赖图回归：此前反例 E/F/G/H/3/A 在 dev/phase55-3 上的状态，以及 finalize_tx 边界。
用法：python3 probe_553_depgraph_regressions.py <仓库检出目录的绝对路径>"""
import sys
sys.path.insert(0, sys.argv[1])
from dkb_sdk.causal_dep_graph_v53 import CausalDepGraphV53
def tryit(label, fn):
    try: print(f"  {label}: 返回 {fn()}")
    except Exception as e: print(f"  {label}: {type(e).__name__}: {str(e)[:90]}")

print("== 反例 G（绑定指向已撤销规律）")
g = CausalDepGraphV53(); g.register_law("L", ["p"], [], ["q"], [], env_constraints=["c"]); g.register_action_binding("a1", "L", {"?x": "o1"})
tx = g.apply_minimal_repair("ACTION_SLOT_SWAP", "a1").tx_id; g.revalidate_law("L", False, evidence="复测失败")
tryit("回滚", lambda: g.rollback_repair(tx)); print("   a1 绑定 =", "a1" in g.action_bindings)
print("== 观察 H（冲突后用 finalize_tx 解除阻塞）")
g = CausalDepGraphV53(); g.register_law("L1", ["p"], [], ["q"], [], env_constraints=["c1"]); g.register_law("L2", ["r"], [], ["s"], [], env_constraints=["c2"])
t1 = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c1").tx_id; t2 = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c2").tx_id
g.revalidate_law("L2", True, evidence="复测通过")
tryit("回滚 t2", lambda: g.rollback_repair(t2)); tryit("finalize t1（非栈顶）", lambda: g.finalize_tx(t1, "x")); tryit("finalize t2 空原因", lambda: g.finalize_tx(t2, " "))
tryit("finalize t2", lambda: g.finalize_tx(t2, "冲突后确认")); tryit("回滚已收尾的 t2", lambda: g.rollback_repair(t2)); tryit("回滚 t1", lambda: g.rollback_repair(t1))
print("   L1 =", g.laws["L1"].status, "栈 =", g._active_tx_stack)
print("== 观察 N：对已收尾或已回滚事务再次 finalize，静默返回 False")
tryit("再次 finalize t2", lambda: g.finalize_tx(t2, "重复")); tryit("finalize 已回滚的 t1", lambda: g.finalize_tx(t1, "重复"))
print("== 反例 E / F / 3 / A")
g = CausalDepGraphV53(); g.register_law("L", ["p"], [], ["q"], [], env_constraints=["c"]); tx = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c").tx_id; g.revalidate_law("L", False, evidence="x")
tryit("E 回滚", lambda: g.rollback_repair(tx)); print("   L =", g.laws["L"].status)
g = CausalDepGraphV53(); g.register_law("M", ["p"], [], ["q"], [], env_constraints=["c"]); tx = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c").tx_id
g.register_law("M", ["p2"], [], ["q"], [], env_constraints=["c"], status="NEEDS_REVALIDATION"); tryit("F 回滚", lambda: g.rollback_repair(tx))
g = CausalDepGraphV53(); g.register_law("L1", ["p"], [], ["q"], [], env_constraints=["c1"]); g.register_law("L2", ["r"], [], ["s"], [], env_constraints=["c2"])
a = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c1").tx_id; g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c2"); tryit("3 非 LIFO", lambda: g.rollback_repair(a))
g = CausalDepGraphV53(); g.register_law("L1", ["p"], [], ["q"], [], env_constraints=["c1"]); tx = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c1").tx_id
g.register_law("L3", ["x"], [], ["y"], []); g.register_action_binding("a7", "L3", {"?v": "o1"}); g.register_failure_cache("a9", "s")
tryit("A 回滚", lambda: g.rollback_repair(tx)); print("   L3/a7/a9 保留 =", "L3" in g.laws, "a7" in g.action_bindings, "a9" in g.failure_cache)
