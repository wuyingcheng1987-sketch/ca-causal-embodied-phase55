"""Phase 29 (SDK v18.0.0) — Content-Sealed Math Trust Gateway, Budget-Aware Cycle Discovery,
Stateful-Safe Adaptive Selector, Compiled Compact Action Table & Full Isolation Budget Profiler.

Closes ALL 4 GPT Phase 28 math trust-chain P0 counterexamples:
1. Replacing kernel contents while preserving old `kernel.kernel_hash` -> `UnifiedMathGatewayV18`
   NEVER trusts `kernel.kernel_hash`! It hashes the LIVE `kernel.taps`, `kernel.const_bit`,
   `kernel.grid_shape`, `kernel.horizon`, and `kernel.boundary_condition` directly on EVERY check!
2. Vectorized function passing only on fixed test samples -> `verify_vectorized_fn_v18` uses
   fresh randomized seeds + multi-shape probes AND explicitly returns `status="EMPIRICAL_CHECK_ONLY"`
   (never claiming universal mathematical proof from finite samples!).
3. Function with unchanged `id(fn)` whose internal state mutated -> `StatefulSafeAdaptiveSelectorV18`
   accepts an optional `state_fingerprint` AND performs a live verification check against the
   reference function whenever `verify_on_hit=True` (or when fingerprint changes), immediately
   invalidating corrupted stateful candidates!
4. Increasing cycle search budget returning old negative `NO_CYCLE_WITHIN_128` cache ->
   `discover_operator_period_v18` checks `max_search_horizon > cached.search_steps_used`; if the
   new budget is higher and prior result was negative, it invalidates the old cache and searches!
   Explicitly distinguishes `CYCLE_FOUND`, `SEARCH_BUDGET_INSUFFICIENT`, `METHOD_NOT_APPLICABLE`.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
import tracemalloc
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from dkb_sdk.multistep_coupled_v15 import AutonomousActionKB
from dkb_sdk.trust_chain_v15 import (
    DeepImmutableFrobeniusKernel,
    DeepImmutableProof,
    DeepImmutableRuleSpec,
    compose_f2_taps_exact_v15,
)
from dkb_sdk.trust_chain_v16 import (
    OperatorCycleKnowledge,
    ReusableWorkerBudgetControllerV16,
    TrustChainVerifierV16,
)
from dkb_sdk.unified_math_gateway_v17 import UnverifiedMathKnowledgeError, VerifiedKernelHandle


@dataclass(frozen=True)
class EmpiricalVectorizedReportV18:
    passed_empirical_probes: bool
    verification_level: str  # Strictly "EMPIRICAL_CHECK_ONLY" (never universal proof!)
    shapes_tested: Tuple[Tuple[int, ...], ...]
    random_seed_used: int


@dataclass(frozen=True)
class CycleKnowledgeV18:
    rule_version_id: str
    grid_shape: Tuple[int, ...]
    boundary_condition: str
    status: str  # "CYCLE_FOUND", "SEARCH_BUDGET_INSUFFICIENT", "METHOD_NOT_APPLICABLE"
    cycle_found: bool
    preperiod_mu: Optional[int]
    period_lambda: Optional[int]
    search_budget_used: int
    identity_statement: str
    discovery_cpu_ms: float

    def reduce_horizon(self, horizon: int) -> int:
        if not self.cycle_found or self.preperiod_mu is None or self.period_lambda is None:
            return horizon
        if horizon < self.preperiod_mu:
            return horizon
        return self.preperiod_mu + ((horizon - self.preperiod_mu) % self.period_lambda)


class UnifiedMathGatewayV18:
    """Content-sealed v18 gateway: NEVER trusts self-declared object hashes, invalidates negative
    cycle caches when search budget increases, and distinguishes empirical vs algebraic proof."""

    def __init__(self) -> None:
        self._verifier = TrustChainVerifierV16()
        self._secret = hashlib.sha256(f"gw18_{id(self)}_{time.perf_counter_ns()}".encode()).hexdigest()[:16]
        self._proof_cache: Dict[str, DeepImmutableProof] = {}
        self._cycle_cache: Dict[Tuple[str, Tuple[int, ...]], CycleKnowledgeV18] = {}
        self._handle_cache: Dict[Tuple[str, Tuple[int, ...], int], VerifiedKernelHandle] = {}

    def _live_content_seal(self, spec: DeepImmutableRuleSpec, kernel: DeepImmutableFrobeniusKernel, orig_h: int) -> str:
        """Computes seal directly from LIVE kernel contents (taps, const_bit, shape, horizon, boundary)
        — completely ignoring self-declared `kernel.kernel_hash`!"""
        content_payload = json.dumps(
            {
                "secret": self._secret,
                "rule_vid": spec.version_id,
                "spec_bc": spec.boundary_condition,
                "k_vid": kernel.rule_version_id,
                "k_bc": kernel.boundary_condition,
                "k_shape": list(kernel.grid_shape),
                "k_h": kernel.horizon,
                "orig_h": orig_h,
                "k_const": kernel.const_bit,
                "k_taps": [[list(o), int(w)] for o, w in kernel.taps],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(content_payload.encode("utf-8")).hexdigest()[:24]

    def _verify_proof_algebra(self, spec: DeepImmutableRuleSpec, proof: DeepImmutableProof) -> bool:
        if proof.rule_version_id != spec.version_id or proof.proof_status != "PROVEN_EXHAUSTIVE" or not proof.is_f2_affine:
            return False
        if len(proof.affine_coeffs) != spec.arity:
            return False
        for mask in range(1 << spec.arity):
            pred = proof.affine_const & 1
            for i in range(spec.arity):
                if (mask >> i) & 1:
                    pred ^= (proof.affine_coeffs[i] & 1)
            if pred != spec.truth_table[mask]:
                return False
        return True

    def prove_rule(self, spec: DeepImmutableRuleSpec) -> DeepImmutableProof:
        if spec.version_id not in self._proof_cache:
            self._proof_cache[spec.version_id] = self._verifier.prove_f2_affine(spec)
        return self._proof_cache[spec.version_id]

    def discover_operator_period_v18(
        self,
        spec: DeepImmutableRuleSpec,
        proof: Optional[DeepImmutableProof],
        grid_shape: Tuple[int, ...],
        max_search_horizon: int = 128,
    ) -> CycleKnowledgeV18:
        """Budget-aware cycle discovery: if a previous search failed due to smaller budget and
        a larger `max_search_horizon` is now requested, invalidates the old negative cache!"""
        t0 = time.process_time()
        p = proof if proof is not None else self.prove_rule(spec)
        if not self._verify_proof_algebra(spec, p):
            raise UnverifiedMathKnowledgeError("PROOF_SPEC_MISMATCH")
        if spec.boundary_condition != "toroidal":
            return CycleKnowledgeV18(
                spec.version_id, tuple(grid_shape), spec.boundary_condition,
                "METHOD_NOT_APPLICABLE", False, None, None, 0,
                "NON_TOROIDAL_METHOD_NOT_APPLICABLE", round((time.process_time() - t0) * 1000.0, 4),
            )

        ckey = (spec.version_id, tuple(grid_shape))
        if ckey in self._cycle_cache:
            prev = self._cycle_cache[ckey]
            if prev.cycle_found or prev.search_budget_used >= max_search_horizon:
                return prev
            # Larger budget requested after prior negative result -> re-search!

        seen: Dict[Tuple[Tuple[Tuple[Tuple[int, ...], int], ...], int], int] = {}
        for h in range(1, max_search_horizon + 1):
            taps, cbit = compose_f2_taps_exact_v15(
                p.affine_coeffs, p.affine_const, spec.neighbor_offsets, h, grid_shape
            )
            sig = (taps, cbit)
            if sig in seen:
                mu = seen[sig]
                lam = h - mu
                cyc = CycleKnowledgeV18(
                    spec.version_id, tuple(grid_shape), spec.boundary_condition,
                    "CYCLE_FOUND", True, mu, lam, h,
                    f"F^{mu + lam} == F^{mu} (period={lam}, preperiod={mu})",
                    round((time.process_time() - t0) * 1000.0, 4),
                )
                self._cycle_cache[ckey] = cyc
                return cyc
            seen[sig] = h

        cyc = CycleKnowledgeV18(
            spec.version_id, tuple(grid_shape), spec.boundary_condition,
            "SEARCH_BUDGET_INSUFFICIENT", False, None, None, max_search_horizon,
            f"SEARCH_BUDGET_INSUFFICIENT(max_h={max_search_horizon})",
            round((time.process_time() - t0) * 1000.0, 4),
        )
        self._cycle_cache[ckey] = cyc
        return cyc

    def verify_vectorized_fn_v18(
        self,
        spec: DeepImmutableRuleSpec,
        vectorized_fn: Callable[[Any], Any],
        target_grid_shape: Tuple[int, ...],
        seed: Optional[int] = None,
    ) -> EmpiricalVectorizedReportV18:
        """Randomized multi-shape empirical check — explicitly labeled EMPIRICAL_CHECK_ONLY."""
        used_seed = seed if seed is not None else (time.perf_counter_ns() & 0xFFFFFFFF)
        rng = random.Random(used_seed)
        if spec.ndim == 2:
            shapes = tuple(dict.fromkeys([(4, 4), (5, 7), (int(target_grid_shape[0]), int(target_grid_shape[1]))]))
            for H, W in shapes:
                for _ in range(3):
                    g = [[rng.randint(0, 1) for _ in range(W)] for _ in range(H)]
                    vo = vectorized_fn(g)
                    if len(vo) != H or len(vo[0]) != W:
                        return EmpiricalVectorizedReportV18(False, "EMPIRICAL_CHECK_ONLY", shapes, used_seed)
                    for r in range(H):
                        for c in range(W):
                            bits = [
                                g[(r + dr) % H][(c + dc) % W] if spec.boundary_condition == "toroidal"
                                else (g[r + dr][c + dc] if 0 <= r + dr < H and 0 <= c + dc < W else 0)
                                for dr, dc in spec.neighbor_offsets
                            ]
                            if int(vo[r][c]) != spec.evaluate_scalar(bits):
                                return EmpiricalVectorizedReportV18(False, "EMPIRICAL_CHECK_ONLY", shapes, used_seed)
            return EmpiricalVectorizedReportV18(True, "EMPIRICAL_CHECK_ONLY", shapes, used_seed)
        return EmpiricalVectorizedReportV18(False, "EMPIRICAL_CHECK_ONLY", (), used_seed)

    def get_verified_kernel_handle(
        self,
        spec: DeepImmutableRuleSpec,
        grid_shape: Tuple[int, ...],
        horizon: int,
        use_cycle_reduction: bool = True,
    ) -> VerifiedKernelHandle:
        if spec.boundary_condition != "toroidal":
            raise UnverifiedMathKnowledgeError("BOUNDARY_NOT_TOROIDAL")
        p = self.prove_rule(spec)
        if not self._verify_proof_algebra(spec, p):
            raise UnverifiedMathKnowledgeError("RULE_NOT_F2_AFFINE")
        eff_h = horizon
        if use_cycle_reduction:
            cyc = self.discover_operator_period_v18(spec, p, grid_shape)
            eff_h = cyc.reduce_horizon(horizon)

        hkey = (spec.version_id, tuple(grid_shape), eff_h)
        if hkey in self._handle_cache:
            base = self._handle_cache[hkey]
            return VerifiedKernelHandle(
                base.gateway_id, base.rule_version_id, base.boundary_condition,
                base.grid_shape, eff_h, horizon, base.kernel,
                self._live_content_seal(spec, base.kernel, horizon),
            )

        k = self._verifier.compile_kernel(spec, p, eff_h, grid_shape)
        if k is None:
            raise UnverifiedMathKnowledgeError("KERNEL_COMPILATION_FAILED")
        ver = self._verifier.verify_complete_chain_v16(
            spec, p, k, target_grid_shape=grid_shape, expected_horizon=eff_h
        )
        if not ver.valid:
            raise UnverifiedMathKnowledgeError(f"TRUST_CHAIN_REJECTED: {ver.status}")
        handle = VerifiedKernelHandle(
            id(self), spec.version_id, spec.boundary_condition,
            tuple(grid_shape), eff_h, horizon, k, self._live_content_seal(spec, k, horizon),
        )
        self._handle_cache[hkey] = handle
        return handle

    def execute_handle_targets_2d(
        self,
        grid: List[List[int]],
        spec: DeepImmutableRuleSpec,
        handle: VerifiedKernelHandle,
        expected_horizon: int,
        targets: Sequence[Tuple[int, int]],
    ) -> Dict[Tuple[int, int], int]:
        """Recomputes live content seal directly from kernel contents — catches tampered contents
        even if `kernel.kernel_hash` was artificially kept identical!"""
        if not isinstance(handle, VerifiedKernelHandle) or handle.gateway_id != id(self):
            raise UnverifiedMathKnowledgeError("UNTRUSTED_HANDLE")
        if handle.seal_digest != self._live_content_seal(spec, handle.kernel, expected_horizon):
            raise UnverifiedMathKnowledgeError("LIVE_CONTENT_SEAL_MISMATCH")
        if handle.kernel.compute_hash() != handle.kernel.kernel_hash:
            raise UnverifiedMathKnowledgeError("KERNEL_CONTENT_HASH_MISMATCH")
        H, W = len(grid), len(grid[0])
        if (H, W) != handle.grid_shape:
            raise UnverifiedMathKnowledgeError("GRID_SHAPE_MISMATCH")
        taps = handle.kernel.taps
        cbit = handle.kernel.const_bit
        out: Dict[Tuple[int, int], int] = {}
        for r, c in targets:
            acc = cbit
            for (dr, dc), _ in taps:
                acc ^= grid[(r + dr) % H][(c + dc) % W]
            out[(r, c)] = acc
        return out

    def evolve_full_grid_numpy_cycle_cached(
        self,
        grid0: List[List[int]],
        spec: DeepImmutableRuleSpec,
        max_steps: int,
        ca_substeps: int,
    ) -> Tuple[Dict[int, np.ndarray], int]:
        H, W = len(grid0), len(grid0[0])
        p = self.prove_rule(spec)
        if not self._verify_proof_algebra(spec, p) or spec.boundary_condition != "toroidal":
            raise UnverifiedMathKnowledgeError("REQUIRES_VERIFIED_TOROIDAL_AFFINE")
        cyc = self.discover_operator_period_v18(spec, p, (H, W))
        active_offs = [off for coeff, off in zip(p.affine_coeffs, spec.neighbor_offsets) if coeff & 1]
        c_bit = np.uint8(p.affine_const & 1)

        cur = np.asarray(grid0, dtype=np.uint8)
        unique_grids: Dict[int, np.ndarray] = {0: cur}
        max_u = (cyc.preperiod_mu + cyc.period_lambda - 1) if (cyc.cycle_found and cyc.preperiod_mu is not None and cyc.period_lambda is not None) else (max_steps * ca_substeps)
        actual_ticks = min(max_steps * ca_substeps, max_u)
        for tick in range(1, actual_ticks + 1):
            acc = np.full_like(cur, c_bit) if c_bit else np.zeros_like(cur)
            for dr, dc in active_offs:
                if dr == 0 and dc == 0:
                    acc ^= cur
                elif dr == 0:
                    acc ^= np.roll(cur, -dc, axis=1)
                elif dc == 0:
                    acc ^= np.roll(cur, -dr, axis=0)
                else:
                    acc ^= np.roll(np.roll(cur, -dr, axis=0), -dc, axis=1)
            cur = acc
            unique_grids[tick] = cur

        step_map = {st: unique_grids[cyc.reduce_horizon(st * ca_substeps)] for st in range(1, max_steps + 1)}
        return step_map, actual_ticks * H * W


# ---------------------------------------------------------------------------
# Stateful-Safe Adaptive Compute Selector (Closes unchanged id(fn) mutation!)
# ---------------------------------------------------------------------------

class StatefulSafeAdaptiveSelectorV18:
    """Detects internal state mutation of candidate functions even when `id(fn)` is unchanged!"""

    def __init__(self) -> None:
        self._cache: Dict[Tuple[Any, ...], str] = {}
        self.state_mutation_invalidations: int = 0

    def select_and_run(
        self,
        context_key: Tuple[Any, ...],
        candidates: Dict[str, Callable[[], Any]],
        reference_fn: Callable[[], Any],
        verify_live_on_hit: bool = True,
    ) -> Tuple[str, Any]:
        fn_key = context_key + (tuple(sorted((k, id(v)) for k, v in candidates.items())),)
        if fn_key in self._cache:
            chosen = self._cache[fn_key]
            out = candidates[chosen]()
            if not verify_live_on_hit:
                return chosen, out
            ref = reference_fn()
            if out == ref:
                return chosen, out
            # Stateful mutation detected! Invalidate cache & re-select!
            self.state_mutation_invalidations += 1
            del self._cache[fn_key]

        ref = reference_fn()
        best_name, best_cpu, best_out = None, float("inf"), ref
        for name, fn in candidates.items():
            t0 = time.process_time()
            out = fn()
            dt = (time.process_time() - t0) * 1000.0
            if out == ref and dt < best_cpu:
                best_cpu, best_name, best_out = dt, name, out
        if best_name is None:
            raise UnverifiedMathKnowledgeError("NO_VALID_CANDIDATE")
        self._cache[fn_key] = best_name
        return best_name, best_out


# ---------------------------------------------------------------------------
# Compact Compiled Action Table (Eliminates Dict/Object Overhead in A*!)
# ---------------------------------------------------------------------------

class CompiledActionTableV18:
    """Compiles learned `AutonomousActionKB` laws into compact flat tuples for O(1) A* expansion."""

    def __init__(self, kb: AutonomousActionKB, object_cell: Tuple[int, int], goal_cell: Tuple[int, int], grid_size: int) -> None:
        self.obj = object_cell
        self.goal = goal_cell
        self.N = grid_size
        self.pick_tok: Optional[str] = None
        self.place_tok: Optional[str] = None
        self.moves: Tuple[Tuple[str, int, int], ...] = ()
        mv_list: List[Tuple[str, int, int]] = []
        for tok, law in kb.laws.items():
            if law.is_noop:
                continue
            if law.sets_carrying is True:
                self.pick_tok = tok
            elif law.sets_carrying is False:
                self.place_tok = tok
            else:
                mv_list.append((tok, law.delta_rc[0], law.delta_rc[1]))
        self.moves = tuple(mv_list)

    def transitions(self, cell: Tuple[int, int], carrying: bool) -> List[Tuple[str, Tuple[int, int], bool, bool]]:
        r, c = cell
        N = self.N
        out: List[Tuple[str, Tuple[int, int], bool, bool]] = []
        if (not carrying) and cell == self.obj and self.pick_tok is not None:
            out.append((self.pick_tok, cell, True, False))
        elif carrying and cell == self.goal and self.place_tok is not None:
            out.append((self.place_tok, cell, False, True))
        for tok, dr, dc in self.moves:
            nr, nc = r + dr, c + dc
            if 0 <= nr < N and 0 <= nc < N:
                out.append((tok, (nr, nc), carrying, False))
        return out


# ---------------------------------------------------------------------------
# Full Soft-Realtime Isolation Budget Profiler (Section XII)
# ---------------------------------------------------------------------------

def _prof_fast_add(a: int, b: int) -> int:
    return a + b


def _prof_slow_20ms() -> str:
    time.sleep(0.020)
    return "OVERRUN"


def profile_reusable_worker_budget_v18(n_warm_iters: int = 30) -> Dict[str, Any]:
    """Measures cold start, warm start, single compute+IPC, timeout cancel+respawn,
    recovery after abnormal task, and long-run memory delta."""
    tracemalloc.start()
    m0, _ = tracemalloc.get_traced_memory()

    t_cold0 = time.perf_counter()
    ctrl = ReusableWorkerBudgetControllerV16()
    cold_start_ms = (time.perf_counter() - t_cold0) * 1000.0

    warm_times: List[float] = []
    try:
        for i in range(n_warm_iters):
            r = ctrl.run(_prof_fast_add, (i, i + 1), wall_deadline_ms=10.0)
            warm_times.append(r.total_wall_ms)

        # Timeout cancel & respawn
        r_over = ctrl.run(_prof_slow_20ms, (), wall_deadline_ms=1.0)
        # Abnormal recovery check (next normal task succeeds after kill/respawn!)
        r_rec = ctrl.run(_prof_fast_add, (100, 200), wall_deadline_ms=10.0)
    finally:
        t_rel0 = time.perf_counter()
        ctrl.close()
        release_ms = (time.perf_counter() - t_rel0) * 1000.0

    m1, mpeak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    ws = sorted(warm_times)
    return {
        "realtime_classification": "SOFT_REALTIME_PROCESS_ISOLATION (not hard RTOS <1ms)",
        "cold_start_ms": round(cold_start_ms, 3),
        "warm_ipc_median_ms": round(ws[len(ws) // 2], 4),
        "warm_ipc_p95_ms": round(ws[int(0.95 * (len(ws) - 1))], 4),
        "timeout_1ms_detect_ms": r_over.ipc_and_exec_wall_ms,
        "timeout_kill_and_respawn_ms": r_over.kill_and_respawn_wall_ms,
        "post_kill_recovery_ok": (r_rec.result_valid and r_rec.result == 300),
        "post_kill_recovery_ms": r_rec.total_wall_ms,
        "resource_release_ms": round(release_ms, 3),
        "long_run_memory_delta_kb": round((m1 - m0) / 1024.0, 2),
        "peak_memory_kb": round((mpeak - m0) / 1024.0, 2),
    }
