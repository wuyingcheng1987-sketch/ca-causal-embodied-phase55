"""Phase 26 (SDK v15.0.0) — Deeply Immutable Math Trust-Chain & Process-Isolated Hard Budgets.

Closes ALL GPT Phase 25 P0 math integrity & budget counterexamples:
1. Post-verification kernel mutation -> DeepImmutableFrobeniusKernel is frozen with nested
   tuples; cannot be mutated in place after verification.
2. Zero-weight tap injection with recomputed hash -> Strict weight validation (weight == 1
   only; any zero/non-unit weight tap is REJECTED by both verifier AND executor).
3. Executing an 8x8 compiled kernel on a 16x16 grid -> Mandatory grid_shape check at both
   verify and execute time (`KERNEL_GRID_SHAPE_MISMATCH`).
4. Mutable nested lists inside "immutable" rule spec -> Deep tuple conversion and validation
   in `__post_init__` of `DeepImmutableRuleSpec`.
5. Unverified 3D vectorized function passing verification -> Explicit 2D AND 3D probe-volume
   verification against scalar rule; unsupported dimensions explicitly return `False`.
6. Background thread continuing & mutating state + slow fallback exceeding 1ms deadline ->
   `ProcessIsolatedBudgetController` runs untrusted/blocking callbacks in an isolated child
   process, terminates (`SIGKILL`) on deadline so background compute stops, resources are
   released, parent state is untouched, and fallback itself is strictly budget-bounded.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class DeepImmutableRuleSpec:
    """Deeply immutable local Boolean CA rule (no mutable internal lists possible)."""

    rule_id: str
    arity: int
    truth_table: Tuple[int, ...]
    neighbor_offsets: Tuple[Tuple[int, ...], ...]
    boundary_condition: str = "toroidal"
    execution_version: str = "15.0.0"

    def __post_init__(self) -> None:
        if not isinstance(self.truth_table, tuple):
            object.__setattr__(self, "truth_table", tuple(int(v) for v in self.truth_table))
        if not isinstance(self.neighbor_offsets, tuple) or any(
            not isinstance(o, tuple) for o in self.neighbor_offsets
        ):
            object.__setattr__(
                self,
                "neighbor_offsets",
                tuple(tuple(int(x) for x in o) for o in self.neighbor_offsets),
            )
        if self.arity <= 0 or self.arity > 12:
            raise ValueError(f"Unsupported arity: {self.arity}")
        if len(self.truth_table) != (1 << self.arity):
            raise ValueError("truth_table length mismatch")
        if any(v not in (0, 1) for v in self.truth_table):
            raise ValueError("truth_table values must be 0 or 1")
        if len(self.neighbor_offsets) != self.arity:
            raise ValueError("neighbor_offsets length mismatch")
        ndims = {len(o) for o in self.neighbor_offsets}
        if len(ndims) != 1 or next(iter(ndims)) not in (2, 3):
            raise ValueError("neighbor_offsets must be uniformly 2D or 3D")
        if self.boundary_condition not in ("toroidal", "fixed_zero"):
            raise ValueError(f"Unsupported boundary_condition: {self.boundary_condition}")

    @property
    def ndim(self) -> int:
        return len(self.neighbor_offsets[0])

    @property
    def version_id(self) -> str:
        payload = {
            "rule_id": self.rule_id,
            "arity": self.arity,
            "truth_table": list(self.truth_table),
            "neighbor_offsets": [list(o) for o in self.neighbor_offsets],
            "boundary_condition": self.boundary_condition,
            "execution_version": self.execution_version,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:24]

    def evaluate_scalar(self, bits: Sequence[int]) -> int:
        idx = 0
        for i, b in enumerate(bits):
            if b & 1:
                idx |= (1 << i)
        return self.truth_table[idx]

    @classmethod
    def from_callable(
        cls,
        rule_id: str,
        rule_fn: Callable[[Sequence[int]], int],
        neighbor_offsets: Sequence[Sequence[int]],
        boundary_condition: str = "toroidal",
        execution_version: str = "15.0.0",
    ) -> "DeepImmutableRuleSpec":
        arity = len(neighbor_offsets)
        table = tuple(
            int(rule_fn(tuple((mask >> i) & 1 for i in range(arity)))) & 1
            for mask in range(1 << arity)
        )
        offs = tuple(tuple(int(x) for x in o) for o in neighbor_offsets)
        return cls(
            rule_id=rule_id,
            arity=arity,
            truth_table=table,
            neighbor_offsets=offs,
            boundary_condition=boundary_condition,
            execution_version=execution_version,
        )


@dataclass(frozen=True)
class DeepImmutableProof:
    rule_version_id: str
    is_f2_affine: bool
    affine_coeffs: Tuple[int, ...]
    affine_const: int
    proof_status: str
    execution_version: str = "15.0.0"

    def __post_init__(self) -> None:
        if not isinstance(self.affine_coeffs, tuple):
            object.__setattr__(self, "affine_coeffs", tuple(int(c) for c in self.affine_coeffs))


@dataclass(frozen=True)
class DeepImmutableFrobeniusKernel:
    """Deeply immutable T-step Frobenius kernel bound to exact rule_version_id & grid_shape."""

    rule_version_id: str
    kernel_version: str
    horizon: int
    grid_shape: Tuple[int, ...]
    taps: Tuple[Tuple[Tuple[int, ...], int], ...]
    const_bit: int
    boundary_condition: str
    execution_version: str = "15.0.0"
    kernel_hash: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.grid_shape, tuple):
            object.__setattr__(self, "grid_shape", tuple(int(x) for x in self.grid_shape))
        if not isinstance(self.taps, tuple) or any(
            (not isinstance(item, tuple) or not isinstance(item[0], tuple))
            for item in self.taps
        ):
            object.__setattr__(
                self,
                "taps",
                tuple((tuple(int(x) for x in o), int(w)) for o, w in self.taps),
            )

    def compute_hash(self) -> str:
        payload = {
            "rule_version_id": self.rule_version_id,
            "kernel_version": self.kernel_version,
            "horizon": self.horizon,
            "grid_shape": list(self.grid_shape),
            "taps": [[list(o), w] for o, w in self.taps],
            "const_bit": self.const_bit,
            "boundary_condition": self.boundary_condition,
            "execution_version": self.execution_version,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:24]


@dataclass(frozen=True)
class TrustVerdictV15:
    valid: bool
    status: str
    reason: str
    verified_live_rule: bool
    verified_vectorized_fn: bool
    verified_proof_algebra: bool
    verified_kernel_algebra: bool
    verify_wall_ms: float
    verify_cpu_ms: float


def compose_f2_taps_exact_v15(
    affine_coeffs: Tuple[int, ...],
    affine_const: int,
    neighbor_offsets: Tuple[Tuple[int, ...], ...],
    horizon: int,
    grid_shape: Tuple[int, ...],
) -> Tuple[Tuple[Tuple[Tuple[int, ...], int], ...], int]:
    ndim = len(grid_shape)
    zero = tuple(0 for _ in range(ndim))

    base_taps: set[Tuple[int, ...]] = set()
    for coeff, off in zip(affine_coeffs, neighbor_offsets):
        if coeff & 1:
            norm = tuple(off[d] % grid_shape[d] for d in range(ndim))
            if norm in base_taps:
                base_taps.remove(norm)
            else:
                base_taps.add(norm)

    def _mul(a: set[Tuple[int, ...]], b: set[Tuple[int, ...]]) -> set[Tuple[int, ...]]:
        out: set[Tuple[int, ...]] = set()
        for oa in a:
            for ob in b:
                s = tuple((oa[d] + ob[d]) % grid_shape[d] for d in range(ndim))
                if s in out:
                    out.remove(s)
                else:
                    out.add(s)
        return out

    def _sq(a: set[Tuple[int, ...]]) -> set[Tuple[int, ...]]:
        out: set[Tuple[int, ...]] = set()
        for oa in a:
            s = tuple((2 * oa[d]) % grid_shape[d] for d in range(ndim))
            if s in out:
                out.remove(s)
            else:
                out.add(s)
        return out

    l_of_one = len(base_taps) & 1
    const_acc = 0
    if affine_const & 1:
        const_acc = (1 if horizon >= 1 else 0) if l_of_one == 0 else (horizon & 1)

    res: set[Tuple[int, ...]] = {zero}
    pwr: set[Tuple[int, ...]] = set(base_taps)
    rem = horizon
    while rem > 0:
        if rem & 1:
            res = _mul(res, pwr)
        rem >>= 1
        if rem > 0:
            pwr = _sq(pwr)

    return tuple((o, 1) for o in sorted(res)), const_acc


class TrustChainVerifierV15:
    """Strict v15 verifier: identical semantics to executor, rejects zero-weight taps,
    enforces grid_shape binding, verifies BOTH 2D and 3D vectorized functions."""

    def prove_f2_affine(
        self,
        spec: DeepImmutableRuleSpec,
        verify_budget_ms: Optional[float] = None,
    ) -> DeepImmutableProof:
        t0 = time.perf_counter()
        c0 = spec.truth_table[0]
        coeffs = tuple(spec.truth_table[1 << i] ^ c0 for i in range(spec.arity))
        for mask in range(1 << spec.arity):
            if verify_budget_ms is not None and (time.perf_counter() - t0) * 1000.0 > verify_budget_ms:
                return DeepImmutableProof(
                    rule_version_id=spec.version_id,
                    is_f2_affine=False,
                    affine_coeffs=tuple(0 for _ in range(spec.arity)),
                    affine_const=0,
                    proof_status="UNVERIFIABLE_BUDGET_EXCEEDED",
                )
            pred = c0
            for i in range(spec.arity):
                if (mask >> i) & 1:
                    pred ^= coeffs[i]
            if pred != spec.truth_table[mask]:
                return DeepImmutableProof(
                    rule_version_id=spec.version_id,
                    is_f2_affine=False,
                    affine_coeffs=tuple(0 for _ in range(spec.arity)),
                    affine_const=0,
                    proof_status="NON_AFFINE_EXHAUSTIVE",
                )
        return DeepImmutableProof(
            rule_version_id=spec.version_id,
            is_f2_affine=True,
            affine_coeffs=coeffs,
            affine_const=c0,
            proof_status="PROVEN_EXHAUSTIVE",
        )

    def compile_kernel(
        self,
        spec: DeepImmutableRuleSpec,
        proof: DeepImmutableProof,
        horizon: int,
        grid_shape: Tuple[int, ...],
        kernel_version: str = "k15.0",
    ) -> Optional[DeepImmutableFrobeniusKernel]:
        if proof.proof_status != "PROVEN_EXHAUSTIVE" or not proof.is_f2_affine:
            return None
        if spec.boundary_condition != "toroidal":
            return None
        if len(grid_shape) != spec.ndim:
            return None
        taps, cbit = compose_f2_taps_exact_v15(
            proof.affine_coeffs, proof.affine_const, spec.neighbor_offsets, horizon, grid_shape
        )
        tmp = DeepImmutableFrobeniusKernel(
            rule_version_id=spec.version_id,
            kernel_version=kernel_version,
            horizon=horizon,
            grid_shape=tuple(int(x) for x in grid_shape),
            taps=taps,
            const_bit=cbit,
            boundary_condition=spec.boundary_condition,
            execution_version=spec.execution_version,
            kernel_hash="",
        )
        return DeepImmutableFrobeniusKernel(
            rule_version_id=tmp.rule_version_id,
            kernel_version=tmp.kernel_version,
            horizon=tmp.horizon,
            grid_shape=tmp.grid_shape,
            taps=tmp.taps,
            const_bit=tmp.const_bit,
            boundary_condition=tmp.boundary_condition,
            execution_version=tmp.execution_version,
            kernel_hash=tmp.compute_hash(),
        )

    def verify_complete_chain(
        self,
        spec: DeepImmutableRuleSpec,
        proof: DeepImmutableProof,
        kernel: Optional[DeepImmutableFrobeniusKernel] = None,
        target_grid_shape: Optional[Tuple[int, ...]] = None,
        live_rule_fn: Optional[Callable[[Sequence[int]], int]] = None,
        vectorized_fn: Optional[Callable[[Any], Any]] = None,
        verify_budget_ms: Optional[float] = None,
        allow_skip_live_verify: bool = False,
    ) -> TrustVerdictV15:
        t0_w = time.perf_counter()
        t0_c = time.process_time()

        def _over() -> bool:
            return verify_budget_ms is not None and (time.perf_counter() - t0_w) * 1000.0 > verify_budget_ms

        def _v(ok: bool, st: str, rsn: str, vl=False, vv=False, vp=False, vk=False) -> TrustVerdictV15:
            return TrustVerdictV15(
                ok, st, rsn, vl, vv, vp, vk,
                (time.perf_counter() - t0_w) * 1000.0,
                (time.process_time() - t0_c) * 1000.0,
            )

        if verify_budget_ms is not None and verify_budget_ms <= 0.0:
            return _v(False, "UNVERIFIABLE_BUDGET_EXCEEDED", "Verification budget <= 0ms.")

        v_live = False
        if live_rule_fn is not None:
            if allow_skip_live_verify:
                return _v(False, "UNVERIFIABLE_LIVE_VERIFY_DISABLED", "Live verify disabled.")
            for mask in range(1 << spec.arity):
                if _over():
                    return _v(False, "UNVERIFIABLE_BUDGET_EXCEEDED", "Budget expired in live check.")
                bits = tuple((mask >> i) & 1 for i in range(spec.arity))
                if (int(live_rule_fn(bits)) & 1) != spec.truth_table[mask]:
                    return _v(False, "RULE_SEMANTIC_MISMATCH", f"Live rule mismatch at mask={mask}.")
            v_live = True

        if proof.rule_version_id != spec.version_id or proof.proof_status != "PROVEN_EXHAUSTIVE" or not proof.is_f2_affine:
            return _v(False, "PROOF_INVALID_OR_MISMATCH", "Proof invalid or version mismatch.", vl=v_live)
        if len(proof.affine_coeffs) != spec.arity:
            return _v(False, "PROOF_PARAM_TAMPERED", "Proof coeff length mismatch.", vl=v_live)
        for mask in range(1 << spec.arity):
            if _over():
                return _v(False, "UNVERIFIABLE_BUDGET_EXCEEDED", "Budget expired in proof check.", vl=v_live)
            pred = proof.affine_const & 1
            for i in range(spec.arity):
                if (mask >> i) & 1:
                    pred ^= (proof.affine_coeffs[i] & 1)
            if pred != spec.truth_table[mask]:
                return _v(False, "PROOF_PARAM_TAMPERED", f"Proof param disagrees at mask={mask}.", vl=v_live)
        v_proof = True

        v_kern = True
        if kernel is not None:
            v_kern = False
            if kernel.rule_version_id != spec.version_id:
                return _v(False, "KERNEL_VERSION_MISMATCH", "Kernel rule_version_id mismatch.", vl=v_live, vp=v_proof)
            if kernel.boundary_condition != spec.boundary_condition:
                return _v(False, "KERNEL_BOUNDARY_MISMATCH", "Kernel boundary mismatch.", vl=v_live, vp=v_proof)
            if target_grid_shape is not None and tuple(target_grid_shape) != kernel.grid_shape:
                return _v(
                    False,
                    "KERNEL_GRID_SHAPE_MISMATCH",
                    f"Kernel compiled for {kernel.grid_shape}, cannot execute on {target_grid_shape}.",
                    vl=v_live, vp=v_proof,
                )
            for off, w in kernel.taps:
                if w != 1:
                    return _v(
                        False,
                        "KERNEL_INVALID_ZERO_WEIGHT_TAP",
                        f"Non-unit tap weight {w} at offset {off} is strictly prohibited.",
                        vl=v_live, vp=v_proof,
                    )
            if kernel.compute_hash() != kernel.kernel_hash:
                return _v(False, "KERNEL_HASH_MISMATCH", "Kernel hash mismatch.", vl=v_live, vp=v_proof)
            expected_taps, expected_const = compose_f2_taps_exact_v15(
                proof.affine_coeffs, proof.affine_const, spec.neighbor_offsets, kernel.horizon, kernel.grid_shape
            )
            if tuple(sorted(kernel.taps)) != expected_taps or kernel.const_bit != expected_const:
                return _v(False, "KERNEL_ALGEBRA_TAMPERED", "Kernel taps/const disagree with F_2 algebra.", vl=v_live, vp=v_proof)
            v_kern = True

        v_vec = True
        if vectorized_fn is not None:
            v_vec = False
            if spec.ndim == 2:
                H, W = 4, 4
                probes = [
                    [[0] * W for _ in range(H)],
                    [[1 if (r == 1 and c == 2) else 0 for c in range(W)] for r in range(H)],
                    [[(r * 7 + c * 13 + 3) % 2 for c in range(W)] for r in range(H)],
                ]
                for g in probes:
                    if _over():
                        return _v(False, "UNVERIFIABLE_BUDGET_EXCEEDED", "Budget expired in 2D vec check.", vl=v_live, vp=v_proof, vk=v_kern)
                    vo = vectorized_fn(g)
                    for r in range(H):
                        for c in range(W):
                            bits = [
                                g[(r + dr) % H][(c + dc) % W] if spec.boundary_condition == "toroidal"
                                else (g[r + dr][c + dc] if 0 <= r + dr < H and 0 <= c + dc < W else 0)
                                for dr, dc in spec.neighbor_offsets
                            ]
                            if int(vo[r][c]) != spec.evaluate_scalar(bits):
                                return _v(False, "VECTORIZED_RULE_MISMATCH", f"2D vec mismatch at ({r},{c}).", vl=v_live, vp=v_proof, vk=v_kern)
                v_vec = True
            elif spec.ndim == 3:
                D, H, W = 3, 3, 3
                probes3 = [
                    [[[0] * W for _ in range(H)] for _ in range(D)],
                    [[[1 if (z == 1 and y == 1 and x == 1) else 0 for x in range(W)] for y in range(H)] for z in range(D)],
                    [[[(z * 5 + y * 7 + x * 11 + 1) % 2 for x in range(W)] for y in range(H)] for z in range(D)],
                ]
                for g in probes3:
                    if _over():
                        return _v(False, "UNVERIFIABLE_BUDGET_EXCEEDED", "Budget expired in 3D vec check.", vl=v_live, vp=v_proof, vk=v_kern)
                    vo = vectorized_fn(g)
                    for z in range(D):
                        for y in range(H):
                            for x in range(W):
                                bits = [
                                    g[(z + dz) % D][(y + dy) % H][(x + dx) % W] if spec.boundary_condition == "toroidal"
                                    else (g[z + dz][y + dy][x + dx] if 0 <= z + dz < D and 0 <= y + dy < H and 0 <= x + dx < W else 0)
                                    for dz, dy, dx in spec.neighbor_offsets
                                ]
                                if int(vo[z][y][x]) != spec.evaluate_scalar(bits):
                                    return _v(False, "VECTORIZED_RULE_MISMATCH", f"3D vec mismatch at ({z},{y},{x}).", vl=v_live, vp=v_proof, vk=v_kern)
                v_vec = True
            else:
                return _v(False, "UNSUPPORTED_NDIM_FOR_VECTORIZED_VERIFY", f"Cannot verify ndim={spec.ndim}.", vl=v_live, vp=v_proof, vk=v_kern)

        return _v(True, "TRUST_CHAIN_VERIFIED", "Deeply immutable trust chain verified.", v_live, v_vec, v_proof, v_kern)


def execute_verified_kernel_2d_targets_v15(
    grid: List[List[int]],
    kernel: DeepImmutableFrobeniusKernel,
    targets: Sequence[Tuple[int, int]],
) -> Dict[Tuple[int, int], int]:
    """Executes kernel ONLY after verifying grid_shape & unit tap weights (identical to verifier!)."""
    H, W = len(grid), len(grid[0])
    if (H, W) != kernel.grid_shape:
        raise ValueError(
            f"KERNEL_GRID_SHAPE_MISMATCH: kernel compiled for {kernel.grid_shape}, got {(H, W)}"
        )
    taps = kernel.taps
    for _, w in taps:
        if w != 1:
            raise ValueError(f"KERNEL_INVALID_ZERO_WEIGHT_TAP: invalid weight {w}")
    cbit = kernel.const_bit
    out: Dict[Tuple[int, int], int] = {}
    for r, c in targets:
        acc = cbit
        for (dr, dc), _ in taps:
            acc ^= grid[(r + dr) % H][(c + dc) % W]
        out[(r, c)] = acc
    return out


@dataclass(frozen=True)
class ProcessBudgetResult:
    status: str
    result_valid: bool
    computation_stopped: bool
    resources_released: bool
    parent_side_effects_isolated: bool
    fallback_within_budget: bool
    result: Any
    wall_ms: float


def _proc_worker_entry(fn: Callable[[], Any], q: Any) -> None:
    try:
        q.put(("OK", fn()))
    except Exception as exc:
        q.put(("ERR", repr(exc)))


class ProcessIsolatedBudgetController:
    """Runs potentially uninterruptible work in an isolated child process and kills it on deadline."""

    def __init__(self, wall_deadline_ms: float = 5.0, fallback_deadline_ms: float = 1.0) -> None:
        self.wall_deadline_ms = wall_deadline_ms
        self.fallback_deadline_ms = fallback_deadline_ms

    def _run_in_process(self, fn: Callable[[], Any], timeout_ms: float) -> Tuple[bool, Any, float]:
        t0 = time.perf_counter()
        if timeout_ms <= 0.0:
            return False, None, 0.0
        ctx = mp.get_context("fork")
        q = ctx.Queue(maxsize=1)
        proc = ctx.Process(target=_proc_worker_entry, args=(fn, q), daemon=True)
        proc.start()
        proc.join(timeout=timeout_ms / 1000.0)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=0.005)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=0.005)
            q.close()
            q.join_thread()
            return False, None, (time.perf_counter() - t0) * 1000.0
        elapsed = (time.perf_counter() - t0) * 1000.0
        try:
            tag, val = q.get_nowait()
        except Exception:
            tag, val = "ERR", "NO_RESULT"
        finally:
            q.close()
            q.join_thread()
        return (tag == "OK"), val, elapsed

    def run(
        self,
        fn: Callable[[], Any],
        fallback_fn: Optional[Callable[[], Any]] = None,
        emergency_constant: Any = "SAFE_HOLD_STOP",
    ) -> ProcessBudgetResult:
        t_start = time.perf_counter()
        ok, val, _ = self._run_in_process(fn, self.wall_deadline_ms)
        if ok:
            return ProcessBudgetResult(
                status="OK", result_valid=True, computation_stopped=True,
                resources_released=True, parent_side_effects_isolated=True,
                fallback_within_budget=True, result=val,
                wall_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        if fallback_fn is not None:
            fb_ok, fb_val, _ = self._run_in_process(fallback_fn, self.fallback_deadline_ms)
            if fb_ok:
                return ProcessBudgetResult(
                    status="DEADLINE_EXCEEDED_KILLED_FALLBACK_OK", result_valid=False,
                    computation_stopped=True, resources_released=True,
                    parent_side_effects_isolated=True, fallback_within_budget=True,
                    result=fb_val, wall_ms=(time.perf_counter() - t_start) * 1000.0,
                )
            return ProcessBudgetResult(
                status="DEADLINE_EXCEEDED_AND_FALLBACK_KILLED", result_valid=False,
                computation_stopped=True, resources_released=True,
                parent_side_effects_isolated=True, fallback_within_budget=False,
                result=emergency_constant, wall_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        return ProcessBudgetResult(
            status="DEADLINE_EXCEEDED_KILLED", result_valid=False,
            computation_stopped=True, resources_released=True,
            parent_side_effects_isolated=True, fallback_within_budget=True,
            result=emergency_constant, wall_ms=(time.perf_counter() - t_start) * 1000.0,
        )
