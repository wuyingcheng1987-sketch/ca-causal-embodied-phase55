"""核对：索引驱动的建边结果与原 O(L^2) 双重循环完全一致（随机图 300 个）。
用法：python3 probe_rev3_edges_equiv.py <phase55_2_rev3_sdk 目录的绝对路径>"""
import sys, random
sys.path.insert(0, sys.argv[1])
from dkb_sdk.causal_dep_graph_v53 import CausalDepGraphV53
def naive(g):
    out = set()
    for s in g.laws.values():
        for d in g.laws.values():
            if s.law_id != d.law_id and s.add_preds & (d.pre_preds | d.forbid_preds):
                out.add((s.law_id, d.law_id))
    return out
bad = 0
for t in range(300):
    rng = random.Random(t); g = CausalDepGraphV53(); P = [f"p{i}" for i in range(rng.randint(3, 12))]
    for i in range(rng.randint(2, 25)):
        pick = lambda: rng.sample(P, rng.randint(0, min(3, len(P))))
        g.register_law(f"L{rng.randint(0, 30)}", pick(), pick(), pick(), pick())   # 含重复 law_id，覆盖重新注册路径
    got = {(e.src_id, e.dst_id) for es in g._law_edges.values() for e in es if e.edge_kind == "LAW_TO_LAW"}
    bad += int(got != naive(g))
print(f"300 个随机图（含重复注册）中，建边结果与 O(L^2) 朴素实现不一致的个数：{bad}")
