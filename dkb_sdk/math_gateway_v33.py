"""dkb_sdk/math_gateway_v33.py — Phase 44 (v33.0.0) Distinct-Cell Sparse-Stream Sweep,
Immutable Persistent Merkle Gateway & Single-Contract 5-Method Verification.

Closes GPT Phase 43 Sections 16 & 17 audit findings:
1. Section 17 (Fixed Distinct-Cell Sparse-Change Stream):
   - Every step in the 30-step sparse-change stream modifies `k` STRICTLY DISTINCT `(r, c)`
     coordinates across distinct tiles (verified by `assert len({(r, c) ...}) == k`!).
   - Scans changed cell counts (`k = 1, 3, 16`), target counts (`4, 32`), net-zero stream,
     and fresh vs reused inputs using the EXACT SAME update stream & targets across
     Full NumPy, Trusted Persistent Gateway (`TrustedMathGatewayV33`), and Direct In-Place Taps!
2. Section 16:
   - Preserves `_ImmutableMerkleNodeV32`, single-contract 5-method composition (`prove_rule`,
     `discover_period`, `compile_kernel`, `invalidate_rule_version`, `execute_targets`),
     100 random affine rules zero-error check, empirical D4 homomorphism check, and
     `riemann_hypothesis_claim = "NONE"`.
"""

from __future__ import annotations

import random
import statistics
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from dkb_sdk.math_gateway_v31 import make_affine_rule_spec_v31
from dkb_sdk.math_gateway_v32 import (
    PersistentMerkleGridV32,
    TrustedMathGatewayV32,
    evolve_affine_numpy_v32,
    verify_empirical_homomorphism_v32,
)
from dkb_sdk.multistep_coupled_v15 import make_nonperiodic_wave_spec_v15


class TrustedMathGatewayV33(TrustedMathGatewayV32):
    """Phase 44 (v33.0.0) Single-Contract 5-Method Math Gateway (inherits strictly from v32's
    5-method composition wrapper, exposing ONLY the 5 formal public methods)."""
    pass


def _make_distinct_cell_stream(
    H: int,
    W: int,
    n_steps: int,
    k_cells_per_step: int,
    seed: int,
) -> List[List[Tuple[int, int, int]]]:
    """Section 17: Guarantees EVERY step updates `k_cells_per_step` STRICTLY DISTINCT coordinates!"""
    rng = random.Random(seed)
    stream: List[List[Tuple[int, int, int]]] = []
    for step in range(n_steps):
        coords = set()
        ups: List[Tuple[int, int, int]] = []
        while len(ups) < k_cells_per_step:
            r = rng.randint(0, H - 1)
            c = rng.randint(0, W - 1)
            if (r, c) not in coords:
                coords.add((r, c))
                ups.append((r, c, rng.randint(0, 1)))
        assert len({(r, c) for r, c, _ in ups}) == k_cells_per_step
        stream.append(ups)
    return stream


def run_math_benchmarks_v33(seed: int = 44001) -> Dict[str, Any]:
    """Phase 44 Math Verification:
    - Immutable Merkle node tamper check
    - Distinct-cell 30-step sparse-change stream sweep (k=1, 3, 16 cells/step; 4 & 32 targets)
      comparing Full NumPy, Trusted Persistent Gateway, and Direct In-Place Taps on identical streams!
    - Net-zero stream invariant check
    - 100 random affine rules + incremental updates zero-error comparison
    - Empirical D4 homomorphism check (`riemann_hypothesis_claim = 'NONE'`)
    """
    gw = TrustedMathGatewayV33(tile_size=16)
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # 1. Immutable Merkle node check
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

    # 2. Section 17: Distinct-cell 30-step sparse-stream sweep on 512x512 (7 rounds for k=3, 4 targets)
    g512 = np_rng.integers(0, 2, size=(512, 512), dtype=np.uint8)
    spec_bench = make_nonperiodic_wave_spec_v15()
    spec_per = make_affine_rule_spec_v31("BENCH_P33", spec_bench.neighbor_offsets, spec_bench.truth_table[0], "toroidal")
    kern512 = gw.compile_kernel(spec_per, 3, (512, 512))
    targets4 = [(0, 0), (256, 256), (511, 511), (170, 340)]
    targets32 = [((i * 15) % 512, (i * 29) % 512) for i in range(32)]

    sweep_results: Dict[str, Any] = {}
    for k_cells, t_list, label, n_rounds in [
        (3, targets4, "512x512_k3_distinct_t4_7round", 7),
        (1, targets4, "512x512_k1_distinct_t4_3round", 3),
        (16, targets4, "512x512_k16_distinct_t4_3round", 3),
        (3, targets32, "512x512_k3_distinct_t32_3round", 3),
    ]:
        stream = _make_distinct_cell_stream(512, 512, 30, k_cells, seed + k_cells * 100 + len(t_list))
        np_times, pm_times, tap_times = [], [], []
        all_exact = True
        tiles_touched_list: List[int] = []

        for _ in range(n_rounds):
            # Full NumPy
            arr_np = g512.copy()
            t0 = time.perf_counter()
            out_np = []
            for ups in stream:
                for r, c, v in ups:
                    arr_np[r, c] = v
                ev = evolve_affine_numpy_v32(arr_np, spec_per, 3)
                out_np.append([int(ev[r, c]) for r, c in t_list])
            np_times.append((time.perf_counter() - t0) * 1000.0)

            # Trusted Persistent Gateway
            pm_cur = PersistentMerkleGridV32(g512, tile_size=16)
            t0 = time.perf_counter()
            out_pm = []
            for ups in stream:
                pm_cur = pm_cur.with_updates(ups)
                tiles_touched_list.append(pm_cur.last_update_stats["tiles_copied"])
                vals, _ = gw.execute_targets(pm_cur, spec_per, 3, t_list, kernel=kern512)
                out_pm.append(vals)
            pm_times.append((time.perf_counter() - t0) * 1000.0)

            # Direct In-Place Taps reference
            arr_tap = g512.copy()
            t0 = time.perf_counter()
            out_tap = []
            for ups in stream:
                for r, c, v in ups:
                    arr_tap[r, c] = v
                row_vals = []
                for r, c in t_list:
                    acc = kern512.const_bit
                    for dr, dc in kern512.taps:
                        acc ^= int(arr_tap[(r + dr) % 512, (c + dc) % 512])
                    row_vals.append(int(acc & 1))
                out_tap.append(row_vals)
            tap_times.append((time.perf_counter() - t0) * 1000.0)

            if not (out_np == out_pm == out_tap):
                all_exact = False

        med_np = statistics.median(np_times)
        med_pm = statistics.median(pm_times)
        med_tap = statistics.median(tap_times)
        sweep_results[label] = {
            "distinct_cells_per_step": k_cells,
            "mean_tiles_copied_per_step": round(statistics.mean(tiles_touched_list), 2),
            "targets": len(t_list),
            "rounds": n_rounds,
            "full_numpy_median_ms": round(med_np, 4),
            "trusted_persistent_median_ms": round(med_pm, 4),
            "inplace_direct_taps_median_ms": round(med_tap, 4),
            "trusted_vs_numpy_speedup": round(med_np / max(1e-6, med_pm), 2),
            "exact_3way_match": all_exact,
        }

    # 3. Net-zero update check
    pm0 = PersistentMerkleGridV32(g512, tile_size=16)
    ob = int(g512[5, 7])
    pm_nz = pm0.with_updates([(5, 7, ob ^ 1), (5, 7, ob)])
    net_zero_ok = (pm_nz is pm0) and (pm_nz.state_version == pm0.state_version) and (pm_nz.content_digest == pm0.content_digest)

    # 4. 100 random affine rules + incremental flip zero-error check
    cells_checked = 0
    errors = 0
    for i in range(100):
        H = rng.choice([12, 16, 20])
        W = rng.choice([12, 16, 20])
        offs = tuple(sorted({(rng.randint(-1, 1), rng.randint(-1, 1)) for _ in range(rng.randint(2, 5))}))
        cbit = rng.randint(0, 1)
        spec = make_affine_rule_spec_v31(f"R33_{i}", offs, cbit, "toroidal")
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

    # 5. Empirical D4 homomorphism check
    sa = make_affine_rule_spec_v31("D4_A33", ((0, 0), (0, 1), (1, 0)), 1, "toroidal")
    sb = make_affine_rule_spec_v31("D4_B33", ((0, 0), (-1, 0), (0, 1)), 1, "toroidal")
    homo = verify_empirical_homomorphism_v32(sa, sb, lambda a: np.rot90(a, 1), (16, 16), n_samples=24, seed=seed + 7)

    return {
        "merkle_node_mutation_blocked": node_mut_blocked,
        "net_zero_change_preserved": net_zero_ok,
        "distinct_cell_sparse_stream_sweep": sweep_results,
        "random_100_rules_cells_checked": cells_checked,
        "random_100_rules_errors": errors,
        "empirical_d4_homomorphism": homo,
        "public_methods_only_5": sorted(m for m in dir(gw) if not m.startswith("_")),
    }
