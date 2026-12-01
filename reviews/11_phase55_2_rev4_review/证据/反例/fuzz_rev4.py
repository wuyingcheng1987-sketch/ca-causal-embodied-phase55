"""随机操作模糊测试（2,000 条随机序列）：检查三条不变量。
  1. 版本号从不减小；
  2. REVOKED 只能经“带证据的重新注册”离开；
  3. 回滚要么抛出 ValueError（且图状态完全不变），要么成功（且被该事务改动的规律恢复为事务前状态）。
用法：python3 fuzz_rev4.py <phase55_2_rev4_sdk 目录的绝对路径>"""
import sys, random, copy
sys.path.insert(0, sys.argv[1])
from dkb_sdk.causal_dep_graph_v53 import CausalDepGraphV53
def state(g):
    return ({k: (v.status, v.version, v.pre_preds) for k, v in g.laws.items()},
            {k: (v.law_id, tuple(sorted(v.var_binding.items()))) for k, v in g.action_bindings.items()},
            {k: frozenset(v) for k, v in g.failure_cache.items()}, tuple(g._active_tx_stack))
viol = {"version_decrease": 0, "revoked_escape": 0, "rejected_but_changed": 0, "rollback_not_restored": 0, "other_exception": 0}
ops_total = 0
for seed in range(2000):
    rng = random.Random(seed); g = CausalDepGraphV53()
    laws = [f"L{i}" for i in range(5)]; cons = ["c0", "c1", "c2"]; preds = ["p0", "p1", "p2", "p3"]
    for l in laws:
        g.register_law(l, rng.sample(preds, 1), [], rng.sample(preds, 1), [], env_constraints=rng.sample(cons, rng.randint(1, 2)))
    for a in range(4): g.register_action_binding(f"a{a}", rng.choice(laws), {"?x": f"o{a}"})
    for _ in range(25):
        ops_total += 1
        before = {k: (v.status, v.version) for k, v in g.laws.items()}
        op = rng.choice(["repair_env", "repair_swap", "revalidate", "reregister", "rollback", "bind", "fail"])
        legit_revoked_exit = set()
        try:
            if op == "repair_env": g.apply_minimal_repair("ENV_CONSTRAINT_CHANGE", rng.choice(cons))
            elif op == "repair_swap": g.apply_minimal_repair("ACTION_SLOT_SWAP", f"a{rng.randint(0,3)}", evict_unbound_fail_partners=rng.random() < .5)
            elif op == "revalidate":
                l = rng.choice(laws)
                if g.laws[l].status != "REVOKED": g.revalidate_law(l, rng.random() < .5, evidence="e")
            elif op == "reregister":
                l = rng.choice(laws); ev = "证据" if g.laws[l].status == "REVOKED" else ""
                if ev: legit_revoked_exit.add(l)
                g.register_law(l, rng.sample(preds, 1), [], rng.sample(preds, 1), [], env_constraints=rng.sample(cons, 1), re_register_evidence=ev)
            elif op == "bind": g.register_action_binding(f"a{rng.randint(0,3)}", rng.choice(laws), {"?x": "o9"})
            elif op == "fail": g.register_failure_cache(f"a{rng.randint(0,3)}", f"s{rng.randint(0,9)}")
            elif op == "rollback" and g._active_tx_stack:
                tid = g._active_tx_stack[-1]; tx = g.tx_history[tid]; snap = state(g)
                try:
                    g.rollback_repair(tid)
                    for lid, (st, _) in tx.snapshot_before["prev_law_states"].items():
                        if g.laws[lid].status != st: viol["rollback_not_restored"] += 1
                except ValueError:
                    if state(g) != snap: viol["rejected_but_changed"] += 1
        except ValueError:
            pass
        except Exception:
            viol["other_exception"] += 1
        for k, v in g.laws.items():
            if k in before:
                if v.version < before[k][1]: viol["version_decrease"] += 1
                if before[k][0] == "REVOKED" and v.status != "REVOKED" and k not in legit_revoked_exit: viol["revoked_escape"] += 1
print(f"2,000 条随机序列，共 {ops_total} 次操作；不变量违例计数：{viol}")
