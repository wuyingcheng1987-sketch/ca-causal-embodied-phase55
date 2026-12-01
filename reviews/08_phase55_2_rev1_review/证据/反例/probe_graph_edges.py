"""反例 3–6：CausalDepGraphV53 的回滚顺序、环检测误报、状态机与重复注册。
用法：python3 probe_graph_edges.py <phase53_2_sdk 目录的绝对路径>"""
import sys
sys.path.insert(0, sys.argv[1])
from dkb_sdk.causal_dep_graph_v53 import CausalDepGraphV53

print("== 反例 3：非 LIFO 回滚会丢失后续事务、并在再次回滚时重放已回滚的修改")
g = CausalDepGraphV53()
g.register_law("L1", ["p"], [], ["q"], [], env_constraints=["c1"])
g.register_law("L2", ["r"], [], ["s"], [], env_constraints=["c2"])
tx1 = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c1").tx_id   # L1 -> INVALIDATED
tx2 = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c2").tx_id   # L2 -> INVALIDATED
g.rollback_repair(tx1)
print("  回滚 tx1 后：L1 =", g.laws["L1"].status, "| L2 =", g.laws["L2"].status, "| tx2.rolled_back =", g.tx_history[tx2].rolled_back)
g.rollback_repair(tx2)
print("  再回滚 tx2 后：L1 =", g.laws["L1"].status, "（tx1 已回滚，却被重新置为 INVALIDATED）| L2 =", g.laws["L2"].status)

print("== 反例 4：菱形无环图被误报为有环")
g = CausalDepGraphV53()
g.register_law("A", ["a"], [], ["b", "c"], [], env_constraints=["cA"])
g.register_law("B", ["b"], [], ["d"], [])
g.register_law("C", ["c"], [], ["d"], [])
g.register_law("D", ["d"], [], ["e"], [])
imp = g.identify_affected("ENV_CONSTRAINT_CHANGE", "cA")
print("  A->B, A->C, B->D, C->D（无环）：cycle_detected =", imp.cycle_detected, "| downstream =", imp.downstream_laws)

print("== 反例 5：状态机没有约束，REVOKED 可直接改回 VERIFIED，且不要求证据")
g = CausalDepGraphV53()
g.register_law("L", ["p"], [], ["q"], [], env_constraints=["c"])
g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c")
print("  修复后：", g.laws["L"].status, "->", g.revalidate_law("L", False), "->", g.revalidate_law("L", True, evidence=""))

print("== 反例 6：同一 law_id 重复注册，旧谓词索引残留，导致无关漂移误伤")
g = CausalDepGraphV53()
g.register_law("L", ["old_pred"], [], ["q"], [])
g.register_law("L", ["new_pred"], [], ["q"], [])
imp = g.identify_affected("PRED_DRIFT", "old_pred")
print("  L 已不再引用 old_pred，但 old_pred 漂移时 direct_laws =", imp.direct_laws)

