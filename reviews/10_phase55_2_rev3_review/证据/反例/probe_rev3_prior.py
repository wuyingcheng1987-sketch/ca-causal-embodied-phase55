"""Rev 3 复核：Rev 2 新反例 A–D 及更早的反例 3–6 是否仍关闭。
用法：python3 probe_rev3_prior.py <phase55_2_rev3_sdk 目录的绝对路径>"""
import sys
sys.path.insert(0, sys.argv[1])
import dkb_sdk.causal_dep_graph_v53 as m
from dkb_sdk.causal_dep_graph_v53 import CausalDepGraphV53

g = CausalDepGraphV53()
g.register_law("L1", ["p"], [], ["q"], [], env_constraints=["c1"])
tx = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c1").tx_id
g.register_law("L3", ["x"], [], ["y"], []); g.register_action_binding("a7", "L3", {"?v": "o1"}); g.register_failure_cache("a9", "s42")
g.rollback_repair(tx)
print("反例 A：回滚后 L1 =", g.laws["L1"].status, "| L3/a7/a9 保留 =", "L3" in g.laws, "a7" in g.action_bindings, "a9" in g.failure_cache)

g = CausalDepGraphV53()
g.register_law("L", ["p"], [], ["q"], [], env_constraints=["c"]); g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c"); g.revalidate_law("L", False, evidence="复测失败")
try: g.register_law("L", ["p"], [], ["q"], [], env_constraints=["c"]); print("反例 B：无证据重新注册未被拒绝")
except ValueError as e: print("反例 B：无证据重新注册被拒绝：", e)
g.register_law("L", ["p"], [], ["q"], [], env_constraints=["c"], re_register_evidence="新数据")
print("        带证据重新注册后 L =", g.laws["L"].status, "| 审计：", g.audit_log[-1]["event"])

g = CausalDepGraphV53(); N = 1500
for i in range(N):
    g.laws[f"K{i}"] = m.LawNodeV53(f"K{i}", frozenset([f"p{i}"]), frozenset(), frozenset([f"p{i+1}"]), frozenset(), frozenset(["shared"]))
    for p in (f"p{i}", f"p{i+1}"): g._pred_to_laws.setdefault(p, set()).add(f"K{i}")
    g._constraint_to_laws.setdefault("shared", set()).add(f"K{i}"); g._law_to_actions.setdefault(f"K{i}", set())
g._rebuild_law_to_law_verified_edges()
imp = g.identify_affected("ENV_CONSTRAINT_CHANGE", "shared")
print(f"反例 C：{N} 条链式规律正常返回，direct = {len(imp.direct_laws)}，cycle_detected = {imp.cycle_detected}")

g = CausalDepGraphV53()
g.register_law("L1", ["p"], [], ["q"], [], env_constraints=["c1"]); g.register_law("L2", ["r"], [], ["s"], [], env_constraints=["c2"])
t1 = g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c1").tx_id; g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", "c2")
try: g.rollback_repair(t1); print("反例 3：非 LIFO 未拒绝")
except ValueError: print("反例 3：非 LIFO 回滚仍被拒绝")
g = CausalDepGraphV53()
g.register_law("A", ["a"], [], ["b", "c"], [], env_constraints=["cA"]); g.register_law("B", ["b"], [], ["d"], []); g.register_law("C", ["c"], [], ["d"], []); g.register_law("D", ["d"], [], ["e"], [])
print("反例 4：菱形 cycle_detected =", g.identify_affected("ENV_CONSTRAINT_CHANGE", "cA").cycle_detected)
g = CausalDepGraphV53(); g.register_law("L", ["old_pred"], [], ["q"], []); g.register_law("L", ["new_pred"], [], ["q"], [])
print("反例 6：old_pred 漂移 direct_laws =", g.identify_affected("PRED_DRIFT", "old_pred").direct_laws)
