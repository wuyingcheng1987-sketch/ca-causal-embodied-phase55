"""dkb_sdk/math_gateway_v35.py — Phase 46 (v35.0.0) Input-Validation / State-Update / Math-Eval
3-Way Cost Breakdown, Immutable Persistent Merkle Gateway & Single-Contract 5-Method Verification.

Closes GPT Phase 45 Sections 16 & 17 requirements:
1. Section 17 (3-Way Cost Breakdown on Identical True-Flip Streams):
   - Separately reports: `input_validation_ms`, `state_update_ms`, `math_eval_ms`, and `total_ms`
     on strictly distinct 3-flip 30-step streams (`512x512`, 7 rounds) across Full NumPy,
     Trusted Persistent Gateway (`TrustedMathGatewayV35`), and Direct In-Place Taps.
2. Section 16:
   - Preserves `_ImmutableMerkleNodeV32`, 5-method composition contract, 100 random affine rules
     zero-error check, empirical D4 homomorphism (`riemann_hypothesis_claim = 'NONE'`).
"""

from __future__ import annotations

import random
import statistics
import time
from typing import Any, Dict, List

import numpy as np

from dkb_sdk.math_gateway_v31 import make_affine_rule_spec_v31
from dkb_sdk.math_gateway_v32 import (
    PersistentMerkleGridV32,
    TrustedMathGatewayV32,
    evolve_affine_numpy_v32,
    verify_empirical_homomorphism_v32,
)
from dkb_sdk.math_gateway_v34 import _make_true_flip_distinct_stream
from dkb_sdk.multistep_coupled_v15 import make_nonperiodic_wave_spec_v15


class TrustedMathGatewayV35(TrustedMathGatewayV32):
    """Phase 46 (v35.0.0) Single-Contract 5-Method Math Gateway."""
    pass


def run_math_benchmarks_v35(seed: int = 46001) -> Dict[str, Any]:
    gw = TrustedMathGatewayV35(tile_size=16)
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # 1. Immutable Merkle node tamper check
    g32 = np_rng.integers(0, 2, size=(32, 32), dtype=np.uint8)
    pm_imm = PersistentMerkleGridV32(g32, tile_size=16)
    leaf = pm_imm._root
    while leaf.left is not None:
        leaf = leaf.left
    node_mut_blocked = False
    try:
        leaf.tile = b"\x00" * len(leaf.tile)  # type: ignore[misc]
    except AttributeError:
        node_mut_blocked = True

    # 2. Section 17: 3-Way Cost Breakdown on 512x512 3-distinct-flip 30-step stream (7 rounds)
    g512 = np_rng.integers(0, 2, size=(512, 512), dtype=np.uint8)
    spec_bench = make_nonperiodic_wave_spec_v15()
    spec_per = make_affine_rule_spec_v31("BENCH_P35", spec_bench.neighbor_offsets, spec_bench.truth_table[0], "toroidal")
    kern512 = gw.compile_kernel(spec_per, 3, (512, 512))
    targets4 = [(0, 0), (256, 256), (511, 511), (170, 340)]
    stream = _make_true_flip_distinct_stream(g512, 30, 3, seed + 19)

    np_tot, pm_val, pm_upd, pm_eval, pm_tot, tap_tot = [], [], [], [], [], []
    exact_3way = True

    for _ in range(7):
        arr_np = g512.copy()
        t0 = time.perf_counter()
        out_np = []
        for ups in stream:
            for r, c, v in ups:
                arr_np[r, c] = v
            ev = evolve_affine_numpy_v32(arr_np, spec_per, 3)
            out_np.append([int(ev[r, c]) for r, c in targets4])
        np_tot.append((time.perf_counter() - t0) * 1000.0)

        pm_cur = PersistentMerkleGridV32(g512, tile_size=16)
        v_ms, u_ms, e_ms = 0.0, 0.0, 0.0
        out_pm = []
        for ups in stream:
            tv0 = time.perf_counter()
            for r, c, v in ups:
                if type(r) is not int or type(c) is not int or type(v) is not int or v not in (0, 1):
                    raise ValueError("ILLEGAL_UPDATE")
            v_ms += (time.perf_counter() - tv0) * 1000.0

            tu0 = time.perf_counter()
            pm_cur = pm_cur.with_updates(ups)
            u_ms += (time.perf_counter() - tu0) * 1000.0

            te0 = time.perf_counter()
            vals, _ = gw.execute_targets(pm_cur, spec_per, 3, targets4, kernel=kern512)
            e_ms += (time.perf_counter() - te0) * 1000.0
            out_pm.append(vals)
        pm_val.append(v_ms)
        pm_upd.append(u_ms)
        pm_eval.append(e_ms)
        pm_tot.append(v_ms + u_ms + e_ms)

        arr_t = g512.copy()
        t0 = time.perf_counter()
        out_t = []
        for ups in stream:
            for r, c, v in ups:
                arr_t[r, c] = v
            row_v = []
            for r, c in targets4:
                acc = kern512.const_bit
                for dr, dc in kern512.taps:
                    acc ^= int(arr_t[(r + dr) % 512, (c + dc) % 512])
                row_v.append(int(acc & 1))
            out_t.append(row_v)
        tap_tot.append((time.perf_counter() - t0) * 1000.0)

        if not (out_np == out_pm == out_t):
            exact_3way = False

    med_np = statistics.median(np_tot)
    med_pm = statistics.median(pm_tot)
    med_tap = statistics.median(tap_tot)

    # 3. 100 random affine rules zero-error comparison
    cells_checked, errors = 0, 0
    for i in range(100):
        H = rng.choice([12, 16, 20])
        W = rng.choice([12, 16, 20])
        offs = tuple(sorted({(rng.randint(-1, 1), rng.randint(-1, 1)) for _ in range(rng.randint(2, 5))}))
        cbit = rng.randint(0, 1)
        spec = make_affine_rule_spec_v31(f"R35_{i}", offs, cbit, "toroidal")
        t = rng.randint(1, 4)
        arr = np_rng.integers(0, 2, size=(H, W), dtype=np.uint8)
        pg = PersistentMerkleGridV32(arr, tile_size=8)
        fr, fc = rng.randint(0, H - 1), rng.randint(0, W - 1)
        nv = int(arr[fr, fc] ^ 1)
        arr[fr, fc] = nv
        pg2 = pg.with_updates([(fr, fc, nv)])
        truth = evolve_affine_numpy_v32(arr, spec, t)
        all_t = [(r, c) for r in range(H) for c in range(W)]
        preds, _ = gw.execute_targets(pg2, spec, t, all_t)
        for idx, (r, c) in enumerate(all_t):
            cells_checked += 1
            if preds[idx] != int(truth[r, c]):
                errors += 1

    # 4. Empirical D4 homomorphism
    sa = make_affine_rule_spec_v31("D4_A35", ((0, 0), (0, 1), (1, 0)), 1, "toroidal")
    sb = make_affine_rule_spec_v31("D4_B35", ((0, 0), (-1, 0), (0, 1)), 1, "toroidal")
    homo = verify_empirical_homomorphism_v32(sa, sb, lambda a: np.rot90(a, 1), (16, 16), n_samples=24, seed=seed + 7)

    return {
        "merkle_node_mutation_blocked": node_mut_blocked,
        "true_flip_30step_3way_breakdown_512x512": {
            "full_numpy_median_ms": round(med_np, 4),
            "trusted_input_validation_median_ms": round(statistics.median(pm_val), 4),
            "trusted_state_update_median_ms": round(statistics.median(pm_upd), 4),
            "trusted_math_eval_median_ms": round(statistics.median(pm_eval), 4),
            "trusted_total_median_ms": round(med_pm, 4),
            "inplace_direct_taps_median_ms": round(med_tap, 4),
            "trusted_vs_numpy_speedup": round(med_np / max(1e-6, med_pm), 2),
            "exact_3way_match": exact_3way,
        },
        "random_100_rules_cells_checked": cells_checked,
        "random_100_rules_errors": errors,
        "empirical_d4_homomorphism": homo,
        "public_methods_only_5": sorted(m for m in dir(gw) if not m.startswith("_")),
    }
