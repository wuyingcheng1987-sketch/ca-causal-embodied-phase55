"""Phase 30 (SDK v19.0.0) — Full-Metadata + Live-Content Sealed Math Gateway & Cross-Rule Reuse.

Closes GPT Phase 29 P0 math trust-chain counterexample:
- Modifying outer `handle.grid_shape` from `(8, 8)` to `(9, 9)` to bypass gateway ->
  `UnifiedMathGatewayV19` seals BOTH `handle.grid_shape` AND `handle.kernel.grid_shape`,
  BOTH `handle.original_horizon` AND `handle.effective_horizon` AND `handle.kernel.horizon`,
  plus live `kernel.taps` & `kernel.const_bit`, and strictly enforces
  `(H, W) == handle.grid_shape == handle.kernel.grid_shape` at execution time!
- Also implements verified cross-rule spatial isomorphism reuse (e.g. `C ^ N ^ E` and
  `C ^ S ^ W` share canonical reflection-isomorphic cycle structure `F^16 == F^1` on `15x15`!).
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from dkb_sdk.trust_chain_v15 import DeepImmutableFrobeniusKernel, DeepImmutableProof, DeepImmutableRuleSpec
from dkb_sdk.trust_chain_v18 import CycleKnowledgeV18, EmpiricalVectorizedReportV18, UnifiedMathGatewayV18
from dkb_sdk.unified_math_gateway_v17 import UnverifiedMathKnowledgeError, VerifiedKernelHandle


@dataclass(frozen=True)
class CrossRuleIsomorphismReportV19:
    source_rule_id: str
    target_rule_id: str
    isomorphic: bool
    transform_name: Optional[str]
    reused_cycle_identity: Optional[str]
    verify_cpu_ms: float


class UnifiedMathGatewayV19(UnifiedMathGatewayV18):
    """Hardened v19 gateway closing outer-handle metadata spoofing & adding cross-rule cycle reuse."""

    def _live_content_seal_v19(
        self,
        spec: DeepImmutableRuleSpec,
        handle_grid_shape: Tuple[int, ...],
        orig_h: int,
        eff_h: int,
        kernel: DeepImmutableFrobeniusKernel,
    ) -> str:
        payload = json.dumps(
            {
                "secret": self._secret,
                "spec_vid": spec.version_id,
                "spec_bc": spec.boundary_condition,
                "handle_shape": list(handle_grid_shape),
                "kernel_shape": list(kernel.grid_shape),
                "orig_h": int(orig_h),
                "eff_h": int(eff_h),
                "kernel_h": int(kernel.horizon),
                "kernel_vid": kernel.rule_version_id,
                "kernel_bc": kernel.boundary_condition,
                "kernel_ver": kernel.execution_version,
                "kernel_const": int(kernel.const_bit),
                "kernel_taps": [[list(o), int(w)] for o, w in kernel.taps],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def get_verified_kernel_handle(
        self,
        spec: DeepImmutableRuleSpec,
        grid_shape: Tuple[int, ...],
        horizon: int,
        use_cycle_reduction: bool = True,
    ) -> VerifiedKernelHandle:
        base = super().get_verified_kernel_handle(spec, grid_shape, horizon, use_cycle_reduction=use_cycle_reduction)
        seal = self._live_content_seal_v19(spec, tuple(grid_shape), horizon, base.effective_horizon, base.kernel)
        return VerifiedKernelHandle(
            id(self), spec.version_id, spec.boundary_condition,
            tuple(grid_shape), base.effective_horizon, horizon, base.kernel, seal,
        )

    def execute_handle_targets_2d(
        self,
        grid: List[List[int]],
        spec: DeepImmutableRuleSpec,
        handle: VerifiedKernelHandle,
        expected_horizon: int,
        targets: Sequence[Tuple[int, int]],
    ) -> Dict[Tuple[int, int], int]:
        """Strictly checks actual grid shape == handle.grid_shape == kernel.grid_shape,
        effective_horizon == kernel.horizon, original_horizon == expected_horizon, AND full live seal!"""
        if not isinstance(handle, VerifiedKernelHandle) or handle.gateway_id != id(self):
            raise UnverifiedMathKnowledgeError("UNTRUSTED_HANDLE")
        H, W = len(grid), len(grid[0])
        # P0 FIX: Reject ANY mismatch among actual grid, outer handle, and inner compiled kernel!
        if (H, W) != handle.grid_shape or (H, W) != handle.kernel.grid_shape or handle.grid_shape != handle.kernel.grid_shape:
            raise UnverifiedMathKnowledgeError(
                f"GRID_SHAPE_BINDING_MISMATCH: actual={(H, W)}, handle={handle.grid_shape}, kernel={handle.kernel.grid_shape}"
            )
        if handle.original_horizon != expected_horizon or handle.effective_horizon != handle.kernel.horizon:
            raise UnverifiedMathKnowledgeError("HORIZON_BINDING_MISMATCH")
        if handle.rule_version_id != spec.version_id or handle.kernel.rule_version_id != spec.version_id:
            raise UnverifiedMathKnowledgeError("RULE_VERSION_BINDING_MISMATCH")
        if handle.boundary_condition != spec.boundary_condition or handle.kernel.boundary_condition != spec.boundary_condition:
            raise UnverifiedMathKnowledgeError("BOUNDARY_BINDING_MISMATCH")
        expected_seal = self._live_content_seal_v19(
            spec, handle.grid_shape, expected_horizon, handle.effective_horizon, handle.kernel
        )
        if handle.seal_digest != expected_seal:
            raise UnverifiedMathKnowledgeError("LIVE_CONTENT_AND_METADATA_SEAL_MISMATCH")
        if handle.kernel.compute_hash() != handle.kernel.kernel_hash:
            raise UnverifiedMathKnowledgeError("KERNEL_CONTENT_HASH_MISMATCH")
        for _, w in handle.kernel.taps:
            if w != 1:
                raise UnverifiedMathKnowledgeError("NON_UNIT_TAP_WEIGHT")

        taps = handle.kernel.taps
        cbit = handle.kernel.const_bit
        out: Dict[Tuple[int, int], int] = {}
        for r, c in targets:
            acc = cbit
            for (dr, dc), _ in taps:
                acc ^= grid[(r + dr) % H][(c + dc) % W]
            out[(r, c)] = acc
        return out

    def check_d4_rule_isomorphism_2d(
        self,
        source_spec: DeepImmutableRuleSpec,
        target_spec: DeepImmutableRuleSpec,
        grid_shape: Tuple[int, int],
    ) -> CrossRuleIsomorphismReportV19:
        """Checks if target_spec is an exact D4 spatial isomorphism (rotation/reflection) of source_spec
        on a square toroidal grid — if so, source_spec's proven operator cycle `(mu, lambda)` transfers
        with 100% mathematical exactness without re-searching!"""
        t0 = time.process_time()
        if (
            source_spec.ndim != 2 or target_spec.ndim != 2
            or source_spec.boundary_condition != "toroidal"
            or target_spec.boundary_condition != "toroidal"
            or grid_shape[0] != grid_shape[1]
            or source_spec.neighbor_offsets != target_spec.neighbor_offsets
        ):
            return CrossRuleIsomorphismReportV19(
                source_spec.rule_id, target_spec.rule_id, False, None, None,
                round((time.process_time() - t0) * 1000.0, 4),
            )

        offs = list(source_spec.neighbor_offsets)
        off_idx = {o: i for i, o in enumerate(offs)}
        d4_transforms = {
            "identity": lambda r, c: (r, c),
            "rot90": lambda r, c: (-c, r),
            "rot180": lambda r, c: (-r, -c),
            "rot270": lambda r, c: (c, -r),
            "flip_h": lambda r, c: (r, -c),
            "flip_v": lambda r, c: (-r, c),
        }

        for tname, tfn in d4_transforms.items():
            perm = []
            valid = True
            for r, c in offs:
                trc = tfn(r, c)
                if trc not in off_idx:
                    valid = False
                    break
                perm.append(off_idx[trc])
            if not valid:
                continue
            match = True
            for mask in range(1 << source_spec.arity):
                bits = [(mask >> i) & 1 for i in range(source_spec.arity)]
                tbits = [bits[perm[i]] for i in range(source_spec.arity)]
                if source_spec.evaluate_scalar(bits) != target_spec.evaluate_scalar(tbits):
                    match = False
                    break
            if match:
                # Exact D4 isomorphism proven! Reuse source cycle knowledge directly!
                src_cyc = self.discover_operator_period_v18(source_spec, None, grid_shape)
                reused_cyc = CycleKnowledgeV18(
                    target_spec.version_id, grid_shape, target_spec.boundary_condition,
                    src_cyc.status, src_cyc.cycle_found, src_cyc.preperiod_mu, src_cyc.period_lambda,
                    src_cyc.search_budget_used,
                    f"REUSED_VIA_{tname.upper()}:{src_cyc.identity_statement}",
                    round((time.process_time() - t0) * 1000.0, 4),
                )
                self._cycle_cache[(target_spec.version_id, grid_shape)] = reused_cyc
                return CrossRuleIsomorphismReportV19(
                    source_spec.rule_id, target_spec.rule_id, True, tname,
                    reused_cyc.identity_statement, round((time.process_time() - t0) * 1000.0, 4),
                )

        return CrossRuleIsomorphismReportV19(
            source_spec.rule_id, target_spec.rule_id, False, None, None,
            round((time.process_time() - t0) * 1000.0, 4),
        )
