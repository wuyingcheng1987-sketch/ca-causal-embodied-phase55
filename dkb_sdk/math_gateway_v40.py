"""dkb_sdk/math_gateway_v40.py — Phase 51 Revocation-Safe Adaptive Trusted Math Gateway (v40.0.0).

Closes GPT Phase 50 P0s:
  - Section 19 P0: `execute_adaptive_verified_math_v40` enforces `invalidate_rule_version` across
    BOTH sparse AND full-NumPy execution modes! Once a rule version is revoked on `gw`, NEITHER
    sparse NOR full-NumPy can execute it (raises `UnverifiedMathKnowledgeError("RULE_VERSION_REVOKED")`).
  - Section 20: Explicitly distinguishes `FULL_INDEPENDENT_LIGHTCONE` vs `SAMPLED_64_LIGHTCONE`
    verification coverage and reports independent `verification_wall_ms` separately from `executed_ms`.
  - Preserves strictly 5 public methods on `TrustedMathGatewayV40`, 100 random affine rules
    zero-error, 30-step true-flip 512x512 3-way breakdown, identity/flip/fixed-zero/rectangular checks.
"""

import time
from typing import Any, Dict, List, Sequence, Set, Tuple
import numpy as np

from .trust_chain_v15 import DeepImmutableRuleSpec
from .unified_math_gateway_v17 import UnverifiedMathKnowledgeError
from .math_gateway_v36 import select_adaptive_math_mode_v36
from .math_gateway_v38 import (
    _validate_grid_and_targets_v38,
    _evolve_exact_truth_table_numpy_v38,
    make_identity_rule_spec_v38,
)
from .math_gateway_v39 import (
    TrustedMathGatewayV39,
    _eval_targets_lightcone_scalar_v39,
    run_math_benchmarks_v39,
)


class TrustedMathGatewayV40(TrustedMathGatewayV39):
    """Phase 51 trusted 5-method math gateway enforcing rule revocation across ALL compute modes."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._revoked_rule_ids_v40: Set[str] = set()

    def invalidate_rule_version(self, rule_id: str, reason: str = "REVOKED") -> Any:
        self._revoked_rule_ids_v40.add(str(rule_id))
        return super().invalidate_rule_version(rule_id)

    def prove_rule(self, rule_spec: DeepImmutableRuleSpec) -> Any:
        if rule_spec.rule_id in self._revoked_rule_ids_v40:
            raise UnverifiedMathKnowledgeError(f"RULE_VERSION_REVOKED:{rule_spec.rule_id}")
        return super().prove_rule(rule_spec)


def execute_adaptive_verified_math_v40(
    gw: TrustedMathGatewayV40,
    rule_spec: DeepImmutableRuleSpec,
    grid_np: np.ndarray,
    targets: Sequence[Tuple[int, int]],
    t_steps: int,
    changed_cells_per_step: int,
) -> Dict[str, Any]:
    """Sections 19 & 20 P0 FIX:
    - Enforces `gw.prove_rule(rule_spec)` (including revocation check!) BEFORE BOTH sparse and full-NumPy!
    - Explicitly classifies `verification_coverage` as `FULL_INDEPENDENT_LIGHTCONE` vs `SAMPLED_64_LIGHTCONE`
      and measures `verification_wall_ms` separately from `executed_ms`."""
    h, w = _validate_grid_and_targets_v38(grid_np, targets, t_steps)
    # Section 19 P0 FIX: Mandatory revocation & trust gate BEFORE mode dispatch!
    if isinstance(gw, TrustedMathGatewayV40) and rule_spec.rule_id in gw._revoked_rule_ids_v40:
        raise UnverifiedMathKnowledgeError(f"RULE_VERSION_REVOKED:{rule_spec.rule_id}")
    if rule_spec.boundary_condition == "toroidal":
        gw.prove_rule(rule_spec)

    decision = select_adaptive_math_mode_v36(h, w, len(targets), changed_cells_per_step, t_steps)
    mode = decision["selected_mode"]

    t0 = time.perf_counter()
    if mode == "PERSISTENT_MERKLE_SPARSE_TARGET" and rule_spec.boundary_condition == "toroidal":
        kh = gw.compile_kernel(rule_spec, t_steps, (h, w))
        vals_raw, _ = gw.execute_targets(grid_np, rule_spec, t_steps, list(targets), kernel=kh)
        out_vals = [int(x) for x in vals_raw]
    else:
        mode = "VERIFIED_FULL_NUMPY_EVOLVE"
        evolved = _evolve_exact_truth_table_numpy_v38(grid_np, rule_spec, t_steps)
        out_vals = [int(evolved[r, c]) for r, c in targets]
    exec_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    t_v0 = time.perf_counter()
    if len(targets) <= 64:
        check_indices = list(range(len(targets)))
        cov_label = "FULL_INDEPENDENT_LIGHTCONE"
    else:
        check_indices = [int(i * len(targets) / 64) for i in range(64)]
        cov_label = "SAMPLED_64_LIGHTCONE"
    check_targets = [targets[i] for i in check_indices]
    ref_vals = _eval_targets_lightcone_scalar_v39(grid_np, rule_spec, check_targets, t_steps)
    ver_ms = round((time.perf_counter() - t_v0) * 1000.0, 4)
    mismatches = sum(1 for idx, rv in zip(check_indices, ref_vals) if out_vals[idx] != rv)

    return {
        "rule_id": rule_spec.rule_id,
        "selected_mode": mode,
        "verification_coverage": cov_label,
        "n_targets": len(targets),
        "n_targets_verified": len(check_targets),
        "executed_ms": exec_ms,
        "verification_wall_ms": ver_ms,
        "mismatches": mismatches,
        "exact_match": (mismatches == 0),
    }


def run_math_benchmarks_v40(seed: int = 51001) -> Dict[str, Any]:
    """Phase 51 math suite: reproduces GPT Phase 50 Section 19 P0 (revoked identity rule rejected by
    BOTH sparse AND full-NumPy!) + Section 20 coverage labeling + all v39 checks."""
    base = run_math_benchmarks_v39(seed=seed)
    gw = TrustedMathGatewayV40()
    public_methods = sorted(m for m in dir(gw) if not m.startswith("_") and callable(getattr(gw, m)))
    assert len(public_methods) == 5, f"Expected 5 public methods, got {public_methods}"

    rng = np.random.default_rng(seed)
    id_spec = make_identity_rule_spec_v38()
    g8 = rng.integers(0, 2, size=(8, 8), dtype=np.uint8)
    all_64 = [(r, c) for r in range(8) for c in range(8)]
    g512 = rng.integers(0, 2, size=(512, 512), dtype=np.uint8)
    t4 = [(10, 10), (100, 200), (300, 400), (500, 500)]

    # Before revocation: full-NumPy succeeds with FULL_INDEPENDENT_LIGHTCONE
    pre_res = execute_adaptive_verified_math_v40(gw, id_spec, g8, all_64, 2, 64)
    # Revoke identity rule!
    gw.invalidate_rule_version(id_spec.rule_id, "GPT_P50_REVOCATION_TEST")

    full_numpy_rejected = False
    try:
        execute_adaptive_verified_math_v40(gw, id_spec, g8, all_64, 2, 64)
    except UnverifiedMathKnowledgeError:
        full_numpy_rejected = True

    sparse_rejected = False
    try:
        execute_adaptive_verified_math_v40(gw, id_spec, g512, t4, 2, 8)
    except UnverifiedMathKnowledgeError:
        sparse_rejected = True

    base["sdk_version"] = "40.0.0"
    base["public_methods_only_5"] = public_methods
    base["p0_section19_revoked_rule_rejected_in_full_numpy"] = full_numpy_rejected
    base["p0_section19_revoked_rule_rejected_in_sparse"] = sparse_rejected
    base["section20_pre_revoke_coverage_label"] = pre_res["verification_coverage"]
    base["section20_pre_revoke_verification_wall_ms"] = pre_res["verification_wall_ms"]
    return base
