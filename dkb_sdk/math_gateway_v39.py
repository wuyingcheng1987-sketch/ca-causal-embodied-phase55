"""dkb_sdk/math_gateway_v39.py — Phase 50 Non-Homologous Independent Lightcone Math Gateway (v39.0.0).

Closes GPT Phase 49 Section 18:
  - Eliminates homologous self-verification on large grids!
  - `_eval_targets_lightcone_scalar_v39` independently computes the exact causal lightcone around
    each target cell in pure Python for ANY `DeepImmutableRuleSpec`, ANY grid shape (including
    rectangular grids and 512x512!), and BOTH toroidal and fixed-zero boundaries!
  - Preserves strictly 5 public methods on `TrustedMathGatewayV39`, 100 random affine rules
    zero-error, 30-step true-flip 512x512 3-way breakdown, identity/flip rules, and negative-coord rejection.
"""

import time
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np

from .trust_chain_v15 import DeepImmutableRuleSpec
from .multistep_coupled_v15 import make_nonperiodic_wave_spec_v15
from .math_gateway_v36 import select_adaptive_math_mode_v36
from .math_gateway_v38 import (
    TrustedMathGatewayV38,
    _validate_grid_and_targets_v38,
    _evolve_exact_truth_table_numpy_v38,
    make_identity_rule_spec_v38,
    make_flip_rule_spec_v38,
    run_math_benchmarks_v38,
)


class TrustedMathGatewayV39(TrustedMathGatewayV38):
    """Phase 50 trusted 5-method math gateway (strictly 5 public methods)."""
    pass


def _eval_targets_lightcone_scalar_v39(
    grid_np: np.ndarray,
    rule_spec: DeepImmutableRuleSpec,
    targets: Sequence[Tuple[int, int]],
    t_steps: int,
) -> List[int]:
    """Section 18 FIX: Completely independent pure-Python recursive/memoized lightcone evaluator
    for ANY `DeepImmutableRuleSpec`, ANY grid shape (rectangular or 512x512), and BOTH toroidal
    and fixed-zero boundaries! ZERO shared code with NumPy or Merkle kernels!"""
    h, w = int(grid_np.shape[0]), int(grid_np.shape[1])
    tt = rule_spec.truth_table
    offsets = rule_spec.neighbor_offsets
    toroidal = (rule_spec.boundary_condition == "toroidal")
    memo: Dict[Tuple[int, int, int], int] = {}

    def _eval_cell(r: int, c: int, t: int) -> int:
        if t == 0:
            if toroidal:
                return int(grid_np[r % h, c % w])
            if 0 <= r < h and 0 <= c < w:
                return int(grid_np[r, c])
            return 0
        key = (r, c, t)
        val = memo.get(key)
        if val is not None:
            return val
        idx = 0
        for k, (dr, dc) in enumerate(offsets):
            nr, nc = r + dr, c + dc
            if toroidal:
                nr %= h
                nc %= w
                bit = _eval_cell(nr, nc, t - 1)
            else:
                bit = _eval_cell(nr, nc, t - 1) if (0 <= nr < h and 0 <= nc < w) else 0
            idx |= (bit << k)
        out = int(tt[idx])
        memo[key] = out
        return out

    return [_eval_cell(r, c, t_steps) for r, c in targets]


def execute_adaptive_verified_math_v39(
    gw: TrustedMathGatewayV39,
    rule_spec: DeepImmutableRuleSpec,
    grid_np: np.ndarray,
    targets: Sequence[Tuple[int, int]],
    t_steps: int,
    changed_cells_per_step: int,
) -> Dict[str, Any]:
    """Section 18 FIX: Executes the chosen adaptive mode AND independently verifies against
    `_eval_targets_lightcone_scalar_v39` (NEVER homologous self-verification!)."""
    h, w = _validate_grid_and_targets_v38(grid_np, targets, t_steps)
    decision = select_adaptive_math_mode_v36(h, w, len(targets), changed_cells_per_step, t_steps)
    mode = decision["selected_mode"]

    t0 = time.perf_counter()
    if mode == "PERSISTENT_MERKLE_SPARSE_TARGET" and rule_spec.boundary_condition == "toroidal":
        gw.prove_rule(rule_spec)
        kh = gw.compile_kernel(rule_spec, t_steps, (h, w))
        vals_raw, _ = gw.execute_targets(grid_np, rule_spec, t_steps, list(targets), kernel=kh)
        out_vals = [int(x) for x in vals_raw]
    else:
        mode = "VERIFIED_FULL_NUMPY_EVOLVE"
        evolved = _evolve_exact_truth_table_numpy_v38(grid_np, rule_spec, t_steps)
        out_vals = [int(evolved[r, c]) for r, c in targets]
    exec_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    # Non-homologous independent pure-Python lightcone scalar reference!
    # Check ALL targets if <= 64, else verify deterministic 64-target sample
    check_indices = list(range(len(targets))) if len(targets) <= 64 else [int(i * len(targets) / 64) for i in range(64)]
    check_targets = [targets[i] for i in check_indices]
    ref_vals = _eval_targets_lightcone_scalar_v39(grid_np, rule_spec, check_targets, t_steps)
    mismatches = sum(1 for idx, rv in zip(check_indices, ref_vals) if out_vals[idx] != rv)

    return {
        "rule_id": rule_spec.rule_id,
        "boundary_condition": rule_spec.boundary_condition,
        "selected_mode": mode,
        "non_homologous_ref_engine": "INDEPENDENT_LIGHTCONE_SCALAR_V39",
        "grid_shape": [h, w],
        "n_targets": len(targets),
        "n_targets_verified": len(check_targets),
        "t_steps": t_steps,
        "executed_ms": exec_ms,
        "mismatches": mismatches,
        "exact_match": (mismatches == 0),
    }


def run_math_benchmarks_v39(seed: int = 50001) -> Dict[str, Any]:
    """Phase 50 math suite: preserves all v38 checks + adds non-homologous lightcone verification across
    rectangular 12x20 grid, fixed-zero boundary, toroidal 512x512, identity, flip, and wave rules!"""
    base = run_math_benchmarks_v38(seed=seed)
    gw = TrustedMathGatewayV39()
    public_methods = sorted(m for m in dir(gw) if not m.startswith("_") and callable(getattr(gw, m)))
    assert len(public_methods) == 5, f"Expected 5 public methods, got {public_methods}"

    rng = np.random.default_rng(seed)
    g_rect = rng.integers(0, 2, size=(12, 20), dtype=np.uint8)
    rect_targets = [(0, 0), (5, 10), (11, 19), (3, 17), (8, 2)]
    fixed_zero_spec = DeepImmutableRuleSpec(
        rule_id="xor_3tap_fixed_zero_v39",
        arity=3,
        truth_table=(0, 1, 1, 0, 1, 0, 0, 1),
        neighbor_offsets=((0, 0), (-1, 0), (0, -1)),
        boundary_condition="fixed_zero",
        execution_version="39.0.0",
    )
    res_rect_fz = execute_adaptive_verified_math_v39(gw, fixed_zero_spec, g_rect, rect_targets, 3, 240)

    g_512 = rng.integers(0, 2, size=(512, 512), dtype=np.uint8)
    t4 = [(10, 10), (100, 200), (300, 400), (500, 500)]
    res_512_wave = execute_adaptive_verified_math_v39(gw, make_nonperiodic_wave_spec_v15(), g_512, t4, 4, 8)
    res_512_id = execute_adaptive_verified_math_v39(gw, make_identity_rule_spec_v38(), g_512, t4, 4, 8)
    res_512_flip = execute_adaptive_verified_math_v39(gw, make_flip_rule_spec_v38(), g_512, t4, 3, 8)

    base["sdk_version"] = "39.0.0"
    base["public_methods_only_5"] = public_methods
    base["section18_non_homologous_lightcone_checks"] = {
        "rect_12x20_fixed_zero_exact": res_rect_fz["exact_match"],
        "grid_512_wave_exact": res_512_wave["exact_match"],
        "grid_512_identity_exact": res_512_id["exact_match"],
        "grid_512_flip_exact": res_512_flip["exact_match"],
        "all_passed": all([
            res_rect_fz["exact_match"],
            res_512_wave["exact_match"],
            res_512_id["exact_match"],
            res_512_flip["exact_match"],
        ]),
    }
    return base
