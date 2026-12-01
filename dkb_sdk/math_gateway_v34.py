"""dkb_sdk/math_gateway_v34.py — Phase 45 (v34.0.0) True-Flip Distinct-Cell Sparse-Stream
Breakdown (Coords Written vs Actual Flips vs Tiles Copied vs State Update vs Target Eval) &
Single-Contract 5-Method Immutable Persistent Merkle Gateway.

Closes GPT Phase 44 Sections 19, 20, 21 requirements:
1. Section 21 (True-Flip Breakdown on Identical 30-Step Streams):
   - Explicitly tracks and separates: `coords_written`, `actual_cells_flipped` (true bit flips
     `grid[r,c] ^ 1`), `tiles_copied`, `state_update_ms`, `target_eval_ms`, and `total_ms`.
   - Compares Full NumPy, Trusted Persistent Gateway (`TrustedMathGatewayV34`), and Direct
     In-Place Taps on the EXACT same true-flip stream & target coordinates across 7 rounds.
2. Sections 19 & 20:
   - Preserves `_ImmutableMerkleNodeV32`, 5-method composition contract, 100 random affine
     rules zero-error check, empirical D4 homomorphism (`riemann_hypothesis_claim = 'NONE'`).
"""

from __future__ import annotations

import random
import statistics
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from dkb_sdk.math_gateway_v31 import make_affine_rule_spec_v31
from dkb_sdk.math_gateway_v32 import (
    PersistentMerkleGridV32,
    TrustedMathGatewayV32,
    evolve_affine_numpy_v32,
    verify_empirical_homomorphism_v32,
)
from dkb_sdk.multistep_coupled_v15 import make_nonperiodic_wave_spec_v15


class TrustedMathGatewayV34(TrustedMathGatewayV32):
    """Phase 45 (v34.0.0) Single-Contract 5-Method Math Gateway."""
    pass


def _make_true_flip_distinct_stream(
    init_grid: np.ndarray,
    n_steps: int,
    k_flips_per_step: int,
    seed: int,
) -> List[List[Tuple[int, int, int]]]:
    """Section 21: Guarantees EVERY step flips `k_flips_per_step` STRICTLY DISTINCT cells
    to the OPPOSITE bit (`cur[r, c] ^ 1`), so `actual_cells_flipped == coords_written == k`!"""
    H, W = int(init_grid.shape[0]), int(init_grid.shape[1])
    cur = init_grid.copy()
    rng = random.Random(seed)
    stream: List[List[Tuple[int, int, int]]] = []
    for _ in range(n_steps):
        coords = set()
        ups: List[Tuple[int, int, int]] = []
        while len(ups) < k_flips_per_step:
            r = rng.randint(0, H - 1)
            c = rng.randint(0, W - 1)
            if (r, c) not in coords:
                coords.add((r, c))
                nv = int(cur[r, c] ^ 1)
                cur[r, c] = nv
                ups.append((r, c, nv))
        assert len({(r, c) for r, c, _ in ups}) == k_flips_per_step
        stream.append(ups)
    return stream


def run_math_benchmarks_v34(seed: int = 45001) -> Dict[str, Any]:
    """Phase 45 Math Verification:
    - True-flip 30-step sparse-change stream (512x512, 3 distinct true flips/step, 4 targets, 7 rounds)
      with separated `state_update_ms` vs `target_eval_ms` vs `total_ms`
    - Immutable Merkle node tamper check & net-zero invariant
    - 100 random affine rules + incremental flip zero-error comparison
    - Empirical D4 homomorphism (`riemann_hypothesis_claim = 'NONE'`)
    """
    gw = TrustedMathGatewayV34(tile_size=16)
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

    # 2. Section 21: True-flip 30-step stream breakdown (512x512, k=3 true flips/step, 4 targets, 7 rounds)
    g512 = np_rng.integers(0, 2, size=(512, 512), dtype=np.uint8)
    spec_bench = make_nonperiodic_wave_spec_v15()
    spec_per = make_affine_rule_spec_v31("BENCH_P34", spec_bench.neighbor_offsets, spec_bench.truth_table[0], "toroidal")
    kern512 = gw.compile_kernel(spec_per, 3, (512, 512))
    targets4 = [(0, 0), (256, 256), (511, 511), (170, 340)]
    stream = _make_true_flip_distinct_stream(g512, 30, 3, seed + 17)

    np_tot, pm_upd, pm_eval, pm_tot, tap_tot = [], [], [], [], []
    tiles_per_step: List[int] = []
    exact_3way = True

    for _ in range(7):
        # Full NumPy
        arr_np = g512.copy()
        t0 = time.perf_counter()
        out_np = []
        for ups in stream:
            for r, c, v in ups:
                arr_np[r, c] = v
            ev = evolve_affine_numpy_v32(arr_np, spec_per, 3)
            out_np.append([int(ev[r, c]) for r, c in targets4])
        np_tot.append((time.perf_counter() - t0) * 1000.0)

        # Trusted Persistent Gateway (separating update vs target eval!)
        pm_cur = PersistentMerkleGridV32(g512, tile_size=16)
        u_ms, e_ms = 0.0, 0.0
        out_pm = []
        for ups in stream:
            tu0 = time.perf_counter()
            pm_cur = pm_cur.with_updates(ups)
            u_ms += (time.perf_counter() - tu0) * 1000.0
            tiles_per_step.append(pm_cur.last_update_stats["tiles_copied"])

            te0 = time.perf_counter()
            vals, _ = gw.execute_targets(pm_cur, spec_per, 3, targets4, kernel=kern512)
            e_ms += (time.perf_counter() - te0) * 1000.0
            out_pm.append(vals)
        pm_upd.append(u_ms)
        pm_eval.append(e_ms)
        pm_tot.append(u_ms + e_ms)

        # Direct In-Place Taps reference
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

    # 3. Net-zero check
    pm0 = PersistentMerkleGridV32(g512, tile_size=16)
    ob = int(g512[5, 7])
    pm_nz = pm0.with_updates([(5, 7, ob ^ 1), (5, 7, ob)])
    net_zero_ok = (pm_nz is pm0) and (pm_nz.state_version == pm0.state_version) and (pm_nz.content_digest == pm0.content_digest)

    # 4. 100 random affine rules zero-error comparison
    cells_checked, errors = 0, 0
    for i in range(100):
        H = rng.choice([12, 16, 20])
        W = rng.choice([12, 16, 20])
        offs = tuple(sorted({(rng.randint(-1, 1), rng.randint(-1, 1)) for _ in range(rng.randint(2, 5))}))
        cbit = rng.randint(0, 1)
        spec = make_affine_rule_spec_v31(f"R34_{i}", offs, cbit, "toroidal")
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

    # 5. Empirical D4 homomorphism
    sa = make_affine_rule_spec_v31("D4_A34", ((0, 0), (0, 1), (1, 0)), 1, "toroidal")
    sb = make_affine_rule_spec_v31("D4_B34", ((0, 0), (-1, 0), (0, 1)), 1, "toroidal")
    homo = verify_empirical_homomorphism_v32(sa, sb, lambda a: np.rot90(a, 1), (16, 16), n_samples=24, seed=seed + 7)

    return {
        "merkle_node_mutation_blocked": node_mut_blocked,
        "net_zero_change_preserved": net_zero_ok,
        "true_flip_30step_stream_512x512_7round": {
            "coords_written_per_step": 3,
            "actual_cells_flipped_per_step": 3,
            "mean_tiles_copied_per_step": round(statistics.mean(tiles_per_step), 2),
            "targets": 4,
            "full_numpy_median_ms": round(med_np, 4),
            "trusted_persistent_state_update_median_ms": round(statistics.median(pm_upd), 4),
            "trusted_persistent_target_eval_median_ms": round(statistics.median(pm_eval), 4),
            "trusted_persistent_total_median_ms": round(med_pm, 4),
            "inplace_direct_taps_median_ms": round(med_tap, 4),
            "trusted_vs_numpy_speedup": round(med_np / max(1e-6, med_pm), 2),
            "exact_3way_match": exact_3way,
        },
        "random_100_rules_cells_checked": cells_checked,
        "random_100_rules_errors": errors,
        "empirical_d4_homomorphism": homo,
        "public_methods_only_5": sorted(m for m in dir(gw) if not m.startswith("_")),
    }
