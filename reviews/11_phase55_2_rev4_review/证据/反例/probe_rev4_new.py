"""Rev 4 新探查：撤销后的绑定恢复、冲突后栈阻塞、三层嵌套 LIFO。
用法：python3 probe_rev4_new.py <phase55_2_rev4_sdk 目录的绝对路径>"""
import sys
sys.path.insert(0, sys.argv[1])
from dkb_sdk.causal_dep_graph_v53 import CausalDepGraphV53

print("== 新反例 G：ACTION_SLOT_SWAP 事务之后，绑定所指的规律被判 REVOKED；回滚仍把该绑定恢复，指向已撤销规律")
g = CausalDepGraphV53()
g.register_law("L", ["p"], [], ["q"], [], env_constraints=["c"])
g.register_action_binding("a1", "L", {"?x": "o1"})
tx = g.apply_minimal_repair("ACTION_SLOT_SWAP", "a1").tx_id      # 只移除 a1 绑定，不动任何规律
g.revalidate_law("L", False, evidence="复测失败，判定撤销")         # L -> REVOKED
g.rollback_repair(tx)
print("  回滚成功；a1 绑定 =", "a1" in g.action_bindings, "-> law", g.action_bindings.get("a1").law_id if "a1" in g.action_bindings else None,
      "| 该规律状态 =", g.laws["L"].status, "| 审计 restored_bindings =", g.audit_log[-1].get("restored_bindings"))

print("== 观察 H：一次回滚冲突之后，该事务一直留在栈顶，更早的事务再也无法回滚")
g = CausalDepGraphV53()
g.register_law("L1", ["p"], [], ["q"], [], env_constraints=["c1"]); g.register_law("L2", ["r"], [], ["s"], [], env_constraints=["c2"])
t1 = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c1").tx_id
t2 = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c2").tx_id
g.revalidate_law("L2", True, evidence="复测通过")
for t in (t2, t1):
    try: g.rollback_repair(t); print(f"  回滚 {t}：成功")
    except ValueError as e: print(f"  回滚 {t}：{str(e).split(':')[0]}")
print("  当前活跃栈：", g._active_tx_stack, "| 公开接口中是否有放弃/提交事务的方法：",
      [n for n in dir(g) if any(k in n for k in ("commit", "discard", "abandon", "finalize"))])

print("== 核对 I：同一规律上三层嵌套事务，按 LIFO 回滚，状态复原、版本单调")
g = CausalDepGraphV53()
g.register_law("A", ["a"], [], ["b"], [], env_constraints=["cA", "cB"])
g.register_law("B", ["b"], [], ["z"], [], env_constraints=["cC"])
vers = [g.laws["A"].version]
t1 = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "cA").tx_id; vers.append(g.laws["A"].version)
t2 = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "cB").tx_id; vers.append(g.laws["A"].version)
t3 = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "cC").tx_id; vers.append(g.laws["A"].version)
for t in (t3, t2, t1):
    g.rollback_repair(t); vers.append(g.laws["A"].version)
print("  A 版本序列：", vers, "| 单调递增 =", all(b >= a for a, b in zip(vers, vers[1:])), "| 最终 A =", g.laws["A"].status, "B =", g.laws["B"].status)
