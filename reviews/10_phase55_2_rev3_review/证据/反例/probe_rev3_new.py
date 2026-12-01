"""Rev 3 新反例：逆操作回滚会覆盖事务之后对同一条规律的合法状态变更。
用法：python3 probe_rev3_new.py <phase55_2_rev3_sdk 目录的绝对路径>"""
import sys
sys.path.insert(0, sys.argv[1])
from dkb_sdk.causal_dep_graph_v53 import CausalDepGraphV53

print("== 新反例 E：事务之后被判 REVOKED（终态）的规律，回滚后被静默恢复为 VERIFIED")
g = CausalDepGraphV53()
g.register_law("L", ["p"], [], ["q"], [], env_constraints=["c"])
tx = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c").tx_id          # L: VERIFIED v1 -> INVALIDATED v2
g.revalidate_law("L", False, evidence="复测失败，判定撤销")                 # L: REVOKED v3（终态）
print("  回滚前：L =", g.laws["L"].status, "version", g.laws["L"].version)
g.rollback_repair(tx)
print("  回滚后：L =", g.laws["L"].status, "version", g.laws["L"].version, "（终态被绕过，版本号倒退）")
try:
    g.revalidate_law("L", True, evidence="x"); print("  之后 revalidate_law 也不再受 REVOKED 终态约束")
except PermissionError as e:
    print("  ", e)

print("== 新反例 F：事务之后重新注册（内容已更新）的规律，回滚后版本号倒退、状态被改回旧值")
g = CausalDepGraphV53()
g.register_law("M", ["p"], [], ["q"], [], env_constraints=["c"])
tx = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c").tx_id          # M: v1 -> INVALIDATED v2
g.register_law("M", ["p_new"], [], ["q"], [], env_constraints=["c"], status="NEEDS_REVALIDATION")  # M: v3，新内容
print("  回滚前：M =", g.laws["M"].status, "version", g.laws["M"].version, "pre =", sorted(g.laws["M"].pre_preds))
g.rollback_repair(tx)
print("  回滚后：M =", g.laws["M"].status, "version", g.laws["M"].version, "pre =", sorted(g.laws["M"].pre_preds),
      "（新内容被标成未经复验的 VERIFIED，且版本号低于回滚前）")
