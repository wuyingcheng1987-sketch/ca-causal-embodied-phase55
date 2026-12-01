"""Rev 4 复核：Rev 3 反例 E、F 及更早反例是否关闭。
用法：python3 probe_rev4_prior.py <phase55_2_rev4_sdk 目录的绝对路径>"""
import sys
sys.path.insert(0, sys.argv[1])
import dkb_sdk.causal_dep_graph_v53 as m
from dkb_sdk.causal_dep_graph_v53 import CausalDepGraphV53

g = CausalDepGraphV53(); g.register_law("L", ["p"], [], ["q"], [], env_constraints=["c"])
tx = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c").tx_id; g.revalidate_law("L", False, evidence="复测失败")
try: g.rollback_repair(tx); print("反例 E：未拒绝，L =", g.laws["L"].status)
except ValueError as e: print("反例 E：回滚被拒绝；L =", g.laws["L"].status, "version", g.laws["L"].version, "| 审计：", g.audit_log[-1]["event"])

g = CausalDepGraphV53(); g.register_law("M", ["p"], [], ["q"], [], env_constraints=["c"])
tx = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c").tx_id
g.register_law("M", ["p_new"], [], ["q"], [], env_constraints=["c"], status="NEEDS_REVALIDATION")
try: g.rollback_repair(tx); print("反例 F：未拒绝，M =", g.laws["M"].status)
except ValueError: print("反例 F：回滚被拒绝；M =", g.laws["M"].status, "version", g.laws["M"].version)

g = CausalDepGraphV53(); g.register_law("L1", ["p"], [], ["q"], [], env_constraints=["c1"])
tx = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c1").tx_id
g.register_law("L3", ["x"], [], ["y"], []); g.register_action_binding("a7", "L3", {"?v": "o1"}); g.register_failure_cache("a9", "s42")
g.rollback_repair(tx); print("反例 A：L1 =", g.laws["L1"].status, "| L3/a7/a9 保留 =", "L3" in g.laws, "a7" in g.action_bindings, "a9" in g.failure_cache)

g = CausalDepGraphV53(); g.register_law("L1", ["p"], [], ["q"], [], env_constraints=["c1"]); g.register_law("L2", ["r"], [], ["s"], [], env_constraints=["c2"])
t1 = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c1").tx_id; g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c2")
try: g.rollback_repair(t1); print("反例 3：未拒绝")
except ValueError: print("反例 3：非 LIFO 仍被拒绝")
g = CausalDepGraphV53(); N = 1500
for i in range(N):
    g.laws[f"K{i}"] = m.LawNodeV53(f"K{i}", frozenset([f"p{i}"]), frozenset(), frozenset([f"p{i+1}"]), frozenset(), frozenset(["shared"]))
    for p in (f"p{i}", f"p{i+1}"): g._pred_to_laws.setdefault(p, set()).add(f"K{i}")
    g._constraint_to_laws.setdefault("shared", set()).add(f"K{i}"); g._law_to_actions.setdefault(f"K{i}", set())
g._rebuild_law_to_law_verified_edges()
print("反例 C：1500 条链正常返回，cycle_detected =", g.identify_affected("ENV_CONSTRAINT_CHANGE", "shared").cycle_detected)
