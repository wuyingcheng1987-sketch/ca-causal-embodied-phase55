"""Rev 2 复核：上一轮反例 3–6 是否关闭。
用法：python3 probe_rev2_regressions.py <phase55_2_rev2_sdk 目录的绝对路径>"""
import sys
sys.path.insert(0, sys.argv[1])
from dkb_sdk.causal_dep_graph_v53 import CausalDepGraphV53

print("== 反例 3（非 LIFO 回滚）")
g = CausalDepGraphV53()
g.register_law("L1", ["p"], [], ["q"], [], env_constraints=["c1"])
g.register_law("L2", ["r"], [], ["s"], [], env_constraints=["c2"])
tx1 = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c1").tx_id
tx2 = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c2").tx_id
try:
    g.rollback_repair(tx1); print("  未拒绝（未关闭）")
except ValueError as e:
    print("  非栈顶回滚被拒绝：", e)
print("  依次 LIFO 回滚 tx2、tx1：", g.rollback_repair(tx2), g.rollback_repair(tx1), "| L1 =", g.laws["L1"].status, "L2 =", g.laws["L2"].status)

print("== 反例 4（菱形无环图）")
g = CausalDepGraphV53()
g.register_law("A", ["a"], [], ["b", "c"], [], env_constraints=["cA"])
g.register_law("B", ["b"], [], ["d"], []); g.register_law("C", ["c"], [], ["d"], []); g.register_law("D", ["d"], [], ["e"], [])
print("  cycle_detected =", g.identify_affected("ENV_CONSTRAINT_CHANGE", "cA").cycle_detected)

print("== 反例 5（REVOKED 复活 / 空证据）")
g = CausalDepGraphV53()
g.register_law("L", ["p"], [], ["q"], [], env_constraints=["c"])
g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c")
try: g.revalidate_law("L", True, evidence="  "); print("  空证据未拒绝")
except ValueError as e: print("  空证据被拒绝：", e)
g.revalidate_law("L", False, evidence="复测失败")
try: g.revalidate_law("L", True, evidence="x"); print("  REVOKED 被复活（未关闭）")
except PermissionError as e: print("  REVOKED 复活被拒绝：", e)

print("== 反例 6（重复注册残留索引）")
g = CausalDepGraphV53()
g.register_law("L", ["old_pred"], [], ["q"], []); g.register_law("L", ["new_pred"], [], ["q"], [])
print("  old_pred 漂移 direct_laws =", g.identify_affected("PRED_DRIFT", "old_pred").direct_laws)
