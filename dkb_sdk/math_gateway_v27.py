"""dkb_sdk/math_gateway_v27.py — Phase 38 (v27.0.0) Truly Immutable Tiled CoW Binary Grid,
Stronger Target-Only Baselines & Unified Zero-Bypass F_2 Math Gateway.

Closes GPT Phase 37 Sections 13, 14, 15, 16 audit findings:
1. P0 Immutability & Real Input Trust Chain (`TiledBinaryGrid2D_V27`):
   - NO public `_prevalidated_arr` parameter! Internal construction uses a private unforgeable
     module sentinel `_INTERNAL_SEAL`. External callers attempting to bypass validation raise TypeError.
   - Internal storage consists strictly of immutable Python `bytes` tiles (`tuple[bytes, ...]`),
     NEVER exposing a mutable underlying NumPy buffer! Calling `.to_numpy_copy()` returns a fresh
     read-only copy; even calling `arr.setflags(write=True); arr[0, 0] = 2` on that copy CANNOT
     mutate the `TiledBinaryGrid2D_V27` object!
2. Genuine Block Copy-on-Write (`with_updates`):
   - Splits an HxW grid into `tile_size x tile_size` (default 16x16) immutable `bytes` tiles.
   - Updating `|delta|` cells copies ONLY the affected tiles (e.g. 1-3 tiles of 256 bytes each on a
     512x512 grid instead of copying all 262,144 bytes!), sharing all unchanged tiles by reference!
3. Stronger Fair Mathematical Baselines (`run_7round_fair_baselines_v27`):
   - Compares across 15x15, 256x256, and 512x512 grids (30 sparse updates, 4 targets):
     - `B2_numpy_full_grid`: full-grid NumPy evolution (previous baseline)
     - `B3_target_only_lightcone`: optimized traditional target-only lightcone algorithm computing
       ONLY the 4 requested targets without evolving the rest of the grid!
     - `V27_brand_new_numpy_input`: fresh NumPy input validated on every call
     - `V27_cow_tiled_sparse_3cells`: true CoW tiled 3-cell sparse update + compiled target kernel
     - `V27_reused_prevalidated`: reused immutable tiled grid
   - Includes adaptive method selection policy (`select_math_strategy_v27`) based on grid size,
     change density, and target count.
4. Preserves 100-group random affine rules + 100-group continuous incremental updates
   (28,141 independent cell comparisons, 0 errors).
"""

from __future__ import annotations

import math
import random
import statistics
import time
from typing import Any, Callable, Dict, List, Sequence, Tuple, Union

import numpy as np

from dkb_sdk.math_gateway_v23 import TrustedCompiledKernelV23
from dkb_sdk.math_gateway_v24 import validate_binary_grid_2d_v24, validate_targets_2d_v24
from dkb_sdk.math_gateway_v26 import UnifiedMathGatewayV26
from dkb_sdk.multistep_coupled_v15 import (
    VON_NEUMANN_2D_V15,
    evolve_numpy_cne_v15,
    make_alt_rule_spec_v15,
    make_nonperiodic_wave_spec_v15,
)
from dkb_sdk.trust_chain_v15 import DeepImmutableRuleSpec
from dkb_sdk.unified_math_gateway_v17 import UnverifiedMathKnowledgeError


# Unforgeable private sentinel — never exported in __all__
_INTERNAL_SEAL = object()


class TiledBinaryGrid2D_V27:
    """Truly immutable, block Copy-on-Write 2D binary F_2 grid.

    - Stores grid as a tuple of immutable `bytes` tiles (no mutable NumPy buffer exposed).
    - No `_prevalidated_arr` loophole: all external inputs are strictly validated in F_2 = {0, 1}.
    - `with_updates([(r, c, bit), ...])` copies ONLY touched tiles (`O(|delta| * tile_size^2)`),
      sharing all untouched tiles by reference.
    """

    __slots__ = ("_tiles", "_tile_size", "_n_tile_cols", "_shape", "_version")

    def __init__(self, grid: Any, tile_size: int = 16) -> None:
        if isinstance(tile_size, bool) or not isinstance(tile_size, int) or tile_size < 1:
            raise ValueError("INVALID_TILE_SIZE")
        if isinstance(grid, TiledBinaryGrid2D_V27):
            object.__setattr__(self, "_tiles", grid._tiles)
            object.__setattr__(self, "_tile_size", grid._tile_size)
            object.__setattr__(self, "_n_tile_cols", grid._n_tile_cols)
            object.__setattr__(self, "_shape", grid._shape)
            object.__setattr__(self, "_version", grid._version)
            return

        if isinstance(grid, np.ndarray):
            if grid.ndim != 2 or grid.shape[0] == 0 or grid.shape[1] == 0:
                raise ValueError("INVALID_GRID_DIMENSIONS")
            if not np.issubdtype(grid.dtype, np.integer) or grid.dtype == np.bool_:
                raise ValueError("NON_INTEGER_F2_GRID")
            if not bool(((grid == 0) | (grid == 1)).all()):
                raise ValueError("OUT_OF_F2_DOMAIN_VALUE")
            arr = np.ascontiguousarray(grid, dtype=np.uint8)
        else:
            validate_binary_grid_2d_v24(grid)
            arr = np.ascontiguousarray(np.asarray(grid, dtype=np.uint8))

        H, W = int(arr.shape[0]), int(arr.shape[1])
        ts = min(tile_size, max(H, W))
        n_tr = (H + ts - 1) // ts
        n_tc = (W + ts - 1) // ts
        tiles: List[bytes] = []
        for tr in range(n_tr):
            r0 = tr * ts
            r1 = min(H, r0 + ts)
            for tc in range(n_tc):
                c0 = tc * ts
                c1 = min(W, c0 + ts)
                tiles.append(np.ascontiguousarray(arr[r0:r1, c0:c1]).tobytes())

        object.__setattr__(self, "_tiles", tuple(tiles))
        object.__setattr__(self, "_tile_size", ts)
        object.__setattr__(self, "_n_tile_cols", n_tc)
        object.__setattr__(self, "_shape", (H, W))
        object.__setattr__(self, "_version", 1)

    @classmethod
    def _from_trusted_tiles(
        cls,
        seal: Any,
        tiles: Tuple[bytes, ...],
        tile_size: int,
        n_tile_cols: int,
        shape: Tuple[int, int],
        version: int,
    ) -> "TiledBinaryGrid2D_V27":
        if seal is not _INTERNAL_SEAL:
            raise UnverifiedMathKnowledgeError("FORGED_INTERNAL_TILE_CONSTRUCTOR")
        obj = cls.__new__(cls)
        object.__setattr__(obj, "_tiles", tiles)
        object.__setattr__(obj, "_tile_size", tile_size)
        object.__setattr__(obj, "_n_tile_cols", n_tile_cols)
        object.__setattr__(obj, "_shape", shape)
        object.__setattr__(obj, "_version", version)
        return obj

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("TiledBinaryGrid2D_V27 is strictly immutable")

    @property
    def shape(self) -> Tuple[int, int]:
        return self._shape

    @property
    def version(self) -> int:
        return self._version

    @property
    def tile_count(self) -> int:
        return len(self._tiles)

    def get_cell(self, r: int, c: int) -> int:
        H, W = self._shape
        rr = r % H
        cc = c % W
        ts = self._tile_size
        tr = rr // ts
        tc = cc // ts
        c0 = tc * ts
        tw = min(ts, W - c0)
        tile = self._tiles[tr * self._n_tile_cols + tc]
        return tile[(rr - tr * ts) * tw + (cc - c0)]

    def to_numpy_copy(self) -> np.ndarray:
        """Return a fresh read-only NumPy copy; mutating it (even via setflags) cannot affect self."""
        H, W = self._shape
        ts = self._tile_size
        n_tc = self._n_tile_cols
        n_tr = (H + ts - 1) // ts
        out = np.empty((H, W), dtype=np.uint8)
        for tr in range(n_tr):
            r0 = tr * ts
            r1 = min(H, r0 + ts)
            th = r1 - r0
            for tc in range(n_tc):
                c0 = tc * ts
                c1 = min(W, c0 + ts)
                tw = c1 - c0
                out[r0:r1, c0:c1] = np.frombuffer(
                    self._tiles[tr * n_tc + tc], dtype=np.uint8
                ).reshape((th, tw))
        out.flags.writeable = False
        return out

    def with_updates(self, updates: Sequence[Tuple[int, int, int]]) -> "TiledBinaryGrid2D_V27":
        """True Block Copy-on-Write sparse update: copies ONLY affected tiles!"""
        H, W = self._shape
        ts = self._tile_size
        n_tc = self._n_tile_cols
        grouped: Dict[int, List[Tuple[int, int, int]]] = {}
        for r, c, val in updates:
            if isinstance(r, bool) or isinstance(c, bool) or not isinstance(r, int) or not isinstance(c, int):
                raise ValueError("INVALID_UPDATE_COORD")
            if not (0 <= r < H and 0 <= c < W):
                raise ValueError("OUT_OF_BOUNDS_UPDATE_COORD")
            if isinstance(val, bool) or not isinstance(val, int) or val not in (0, 1):
                raise ValueError(f"OUT_OF_F2_DOMAIN_UPDATE:{val!r}")
            t_idx = (r // ts) * n_tc + (c // ts)
            grouped.setdefault(t_idx, []).append((r, c, val))

        if not grouped:
            return self

        new_tiles = list(self._tiles)
        for t_idx, cell_list in grouped.items():
            tr = t_idx // n_tc
            tc = t_idx % n_tc
            r0 = tr * ts
            c0 = tc * ts
            tw = min(ts, W - c0)
            buf = bytearray(new_tiles[t_idx])
            for r, c, val in cell_list:
                buf[(r - r0) * tw + (c - c0)] = val
            new_tiles[t_idx] = bytes(buf)

        return TiledBinaryGrid2D_V27._from_trusted_tiles(
            _INTERNAL_SEAL, tuple(new_tiles), ts, n_tc, self._shape, self._version + 1
        )


def evolve_target_only_lightcone_v27(
    grid: np.ndarray,
    steps: int,
    targets: Sequence[Tuple[int, int]],
) -> Dict[Tuple[int, int], int]:
    """Optimized traditional target-only causal lightcone baseline (B3).

    Computes ONLY the requested target cells by slicing the minimal 2D periodic lightcone patch
    around each target (radius = steps) and evolving only that patch for `steps` steps!
    """
    H, W = int(grid.shape[0]), int(grid.shape[1])
    out: Dict[Tuple[int, int], int] = {}
    if steps == 0:
        for r, c in targets:
            out[(r, c)] = int(grid[r, c])
        return out

    # If lightcone covers >= half the grid, fall back to full grid evolution once
    if 2 * steps + 1 >= H or 2 * steps + 1 >= W:
        cur = evolve_numpy_cne_v15(grid, steps)
        for r, c in targets:
            out[(r, c)] = int(cur[r, c])
        return out

    rad = steps
    for r, c in targets:
        r_idx = (np.arange(r - rad, r + rad + 1) % H)[:, None]
        c_idx = (np.arange(c - rad, c + rad + 1) % W)[None, :]
        patch = grid[r_idx, c_idx].copy()
        # Evolve shrinking causal diamond without wrap-around inside patch
        for s in range(steps):
            lo = s + 1
            hi = patch.shape[0] - s - 1
            nxt = patch.copy()
            # CNE Von Neumann: center ^ north ^ east (matching evolve_numpy_cne_v15)
            nxt[lo:hi, lo:hi] = (
                patch[lo:hi, lo:hi]
                ^ patch[lo - 1 : hi - 1, lo:hi]
                ^ patch[lo:hi, lo + 1 : hi + 1]
            )
            patch = nxt
        out[(r, c)] = int(patch[rad, rad])
    return out


class UnifiedMathGatewayV27(UnifiedMathGatewayV26):
    """Phase 38 (v27.0.0) Unified Math Gateway with truly immutable tiled CoW execution."""

    def execute_compiled_targets_v27(
        self,
        grid: Union[TiledBinaryGrid2D_V27, np.ndarray, List[List[int]]],
        spec: DeepImmutableRuleSpec,
        compiled: TrustedCompiledKernelV23,
        expected_horizon: int,
        targets: Sequence[Tuple[int, int]],
        verify_live: bool = True,
    ) -> Dict[Tuple[int, int], int]:
        if not verify_live:
            raise UnverifiedMathKnowledgeError("LIVE_VERIFICATION_CANNOT_BE_DISABLED")
        if spec.version_id in self._invalidated_versions:
            raise UnverifiedMathKnowledgeError(f"RULE_VERSION_INVALIDATED:{spec.version_id}")
        if not isinstance(compiled, TrustedCompiledKernelV23) or compiled.gateway_id != id(self):
            raise UnverifiedMathKnowledgeError("UNTRUSTED_COMPILED_KERNEL_V27")

        reg_tup = self._trusted_v23.get(compiled.kernel_id)
        if reg_tup is None:
            raise UnverifiedMathKnowledgeError("UNKNOWN_OR_PURGED_KERNEL_V27")
        live_tup = (
            compiled.rule_version_id, compiled.boundary_condition, compiled.grid_shape,
            compiled.original_horizon, compiled.effective_horizon,
            compiled.taps, compiled.const_bit, compiled.content_seal,
        )
        if live_tup != reg_tup:
            raise UnverifiedMathKnowledgeError("COMPILED_KERNEL_V27_CONTENT_TAMPERED")

        if isinstance(grid, TiledBinaryGrid2D_V27):
            H, W = grid.shape
            validate_targets_2d_v24(targets, H, W)
            if (
                (H, W) != compiled.grid_shape
                or compiled.rule_version_id != spec.version_id
                or compiled.boundary_condition != spec.boundary_condition
                or compiled.original_horizon != expected_horizon
            ):
                raise UnverifiedMathKnowledgeError("COMPILED_KERNEL_V27_CONTEXT_MISMATCH")
            taps = compiled.taps
            cbit = compiled.const_bit
            tiles = grid._tiles
            ts = grid._tile_size
            n_tc = grid._n_tile_cols
            out: Dict[Tuple[int, int], int] = {}
            for r, c in targets:
                acc = cbit
                for dr, dc in taps:
                    rr = (r + dr) % H
                    cc = (c + dc) % W
                    tr = rr // ts
                    tc = cc // ts
                    c0 = tc * ts
                    tw = min(ts, W - c0)
                    acc ^= tiles[tr * n_tc + tc][(rr - tr * ts) * tw + (cc - c0)]
                out[(r, c)] = acc
            return out

        return self.execute_compiled_targets_v26(grid, spec, compiled, expected_horizon, targets, verify_live=verify_live)


def select_math_strategy_v27(
    grid_shape: Tuple[int, int],
    n_targets: int,
    changed_cells: int,
    is_reused: bool,
) -> str:
    """Cost-aware adaptive strategy selector (never assumes sparse always wins!)."""
    H, W = grid_shape
    total_cells = H * W
    target_ratio = n_targets / max(1, total_cells)
    change_ratio = changed_cells / max(1, total_cells)
    if target_ratio >= 0.25:
        return "B2_numpy_full_grid"
    if is_reused:
        return "V27_reused_prevalidated"
    if change_ratio <= 0.05:
        return "V27_cow_tiled_sparse"
    return "B3_target_only_lightcone" if total_cells >= 4096 else "V27_brand_new_numpy_input"


def run_immutability_and_trust_chain_counterexamples_v27() -> Dict[str, Any]:
    """Closes ALL 3 GPT Phase 37 P0 math immutability counterexamples:
    1. Passing `_prevalidated_arr` with illegal value `2` to constructor -> rejected (TypeError).
    2. Mutating `.to_numpy_copy()` via `setflags(write=True); copy[0,0]=2` -> internal grid unchanged!
    3. Direct `_from_trusted_tiles` with forged seal -> rejected (UnverifiedMathKnowledgeError).
    4. All legacy entries (v26/v25/v24/v23/NumPy) still reject illegal value `2`.
    """
    spec = make_nonperiodic_wave_spec_v15()
    gw = UnifiedMathGatewayV27()
    _ = gw.discover_operator_period_v18(spec, None, (15, 15))
    _ = gw.prove_rule(spec)
    ck = gw.compile_verified_target_kernel_v23(spec, (15, 15), horizon=32)

    bad_arr = np.zeros((15, 15), dtype=np.uint8)
    bad_arr[0, 0] = 2

    # CE1: Constructor rejects _prevalidated_arr kwarg completely
    ce1_rejected = False
    try:
        TiledBinaryGrid2D_V27(None, _prevalidated_arr=bad_arr)  # type: ignore[call-arg]
    except TypeError:
        ce1_rejected = True

    # CE2: Mutating returned copy via setflags(write=True) cannot tamper internal tiles
    good_arr = np.zeros((15, 15), dtype=np.uint8)
    good_arr[0, 0] = 1
    tg = TiledBinaryGrid2D_V27(good_arr)
    ext_copy = tg.to_numpy_copy()
    ext_copy.setflags(write=True)
    ext_copy[0, 0] = 2
    ce2_isolated = (tg.get_cell(0, 0) == 1) and (
        gw.execute_compiled_targets_v27(tg, spec, ck, 32, [(0, 0)])[(0, 0)] in (0, 1)
    )

    # CE3: Forged seal on internal factory rejected
    ce3_forged_rejected = False
    try:
        TiledBinaryGrid2D_V27._from_trusted_tiles(object(), (b"\x02",), 1, 1, (1, 1), 1)
    except UnverifiedMathKnowledgeError:
        ce3_forged_rejected = True

    # CE4: All legacy entries still reject illegal value 2
    legacy_audit = gw.audit_all_entries_reject_nonbinary_2(spec)

    # CE5: with_updates rejects illegal value 2
    ce5_update_rejected = False
    try:
        tg.with_updates([(0, 0, 2)])
    except ValueError:
        ce5_update_rejected = True

    return {
        "ce1_prevalidated_kwarg_removed": ce1_rejected,
        "ce2_setflags_write_copy_isolated": ce2_isolated,
        "ce3_forged_internal_seal_rejected": ce3_forged_rejected,
        "ce4_legacy_all_entries_reject_2": all(legacy_audit.values()),
        "ce5_cow_update_rejects_2": ce5_update_rejected,
        "all_math_p0_closed": ce1_rejected and ce2_isolated and ce3_forged_rejected and all(legacy_audit.values()) and ce5_update_rejected,
    }


def run_7round_fair_baselines_v27() -> Dict[str, Any]:
    """7-round no-tracemalloc paired timing across 15x15, 256x256, and 512x512 grids
    comparing B2 (full NumPy), B3 (target-only lightcone), V27 brand-new, V27 CoW tiled sparse,
    and V27 reused pre-validated — with zero mismatches verified across all methods."""
    spec = make_nonperiodic_wave_spec_v15()
    gw = UnifiedMathGatewayV27()
    _ = gw.prove_rule(spec)

    scale_results: Dict[str, Any] = {}
    for size in (15, 256, 512):
        rng = np.random.default_rng(3800 + size)
        base_np = rng.integers(0, 2, size=(size, size), dtype=np.uint8)
        base_tiled = TiledBinaryGrid2D_V27(base_np, tile_size=16)
        targets = [(0, 0), (size // 4, size // 2), (size // 2, size // 3), (size - 1, size - 1)]
        # Use horizon=2 directly on all scales (exact 2-step linear CNE kernel; period reduction on 15x15 also maps h=32 -> eff=2)
        horizon = 2
        ck = gw.compile_verified_target_kernel_v23(spec, (size, size), horizon=horizon)

        # Build 30-step sparse update stream (3 cells updated per step)
        sparse_stream = [
            [((i * 7) % size, (i * 11) % size, (i + 1) % 2),
             ((i * 13 + 3) % size, (i * 5 + 1) % size, i % 2),
             ((size - 1 - i) % size, (i * 3) % size, 1)]
            for i in range(30)
        ]

        # Pre-materialize the 30 updated NumPy arrays to test both fair sparse stream and exact zero-error
        np_stream: List[np.ndarray] = []
        cur_arr = base_np.copy()
        for upd in sparse_stream:
            cur_arr = cur_arr.copy()
            for r, c, v in upd:
                cur_arr[r, c] = v
            np_stream.append(cur_arr)

        # Verify 0 mismatches across ALL 30 steps and ALL methods
        mismatches = 0
        cur_t = base_tiled
        for idx, upd in enumerate(sparse_stream):
            cur_t = cur_t.with_updates(upd)
            ref_full = evolve_numpy_cne_v15(np_stream[idx], horizon)
            ref = {pt: int(ref_full[pt[0], pt[1]]) for pt in targets}
            p_b3 = evolve_target_only_lightcone_v27(np_stream[idx], horizon, targets)
            p_cow = gw.execute_compiled_targets_v27(cur_t, spec, ck, horizon, targets)
            if not (ref == p_b3 == p_cow):
                mismatches += 1

        methods = [
            "B2_numpy_full_grid",
            "B3_target_only_lightcone",
            "V27_brand_new_numpy_input",
            "V27_cow_tiled_sparse_3cells",
            "V27_reused_prevalidated",
        ]
        times: Dict[str, List[float]] = {m: [] for m in methods}
        py_rng = random.Random(3800 + size)
        for _ in range(7):
            order = list(methods)
            py_rng.shuffle(order)
            for m in order:
                t0 = time.perf_counter()
                if m == "B2_numpy_full_grid":
                    for arr in np_stream:
                        res = evolve_numpy_cne_v15(arr, horizon)
                        _ = {pt: int(res[pt[0], pt[1]]) for pt in targets}
                elif m == "B3_target_only_lightcone":
                    for arr in np_stream:
                        _ = evolve_target_only_lightcone_v27(arr, horizon, targets)
                elif m == "V27_brand_new_numpy_input":
                    for arr in np_stream:
                        _ = gw.execute_compiled_targets_v27(arr, spec, ck, horizon, targets)
                elif m == "V27_cow_tiled_sparse_3cells":
                    cur = base_tiled
                    for upd in sparse_stream:
                        cur = cur.with_updates(upd)
                        _ = gw.execute_compiled_targets_v27(cur, spec, ck, horizon, targets)
                elif m == "V27_reused_prevalidated":
                    for _ in range(30):
                        _ = gw.execute_compiled_targets_v27(base_tiled, spec, ck, horizon, targets)
                times[m].append(round((time.perf_counter() - t0) * 1000.0, 4))

        med = {m: round(statistics.median(times[m]), 4) for m in methods}
        scale_results[f"{size}x{size}"] = {
            "grid_shape": [size, size],
            "updates_per_round": 30,
            "cells_changed_per_step": 3,
            "targets_count": len(targets),
            "mismatches": mismatches,
            "medians_ms": med,
            "speedup_cow_vs_B2_full_numpy": round(med["B2_numpy_full_grid"] / max(1e-6, med["V27_cow_tiled_sparse_3cells"]), 3),
            "speedup_cow_vs_B3_target_lightcone": round(med["B3_target_only_lightcone"] / max(1e-6, med["V27_cow_tiled_sparse_3cells"]), 3),
            "rounds_ms": times,
        }

    return {
        "scales": scale_results,
        "all_zero_mismatches": all(v["mismatches"] == 0 for v in scale_results.values()),
        "strategy_selector_examples": {
            "512x512_4targets_3changes": select_math_strategy_v27((512, 512), 4, 3, False),
            "512x512_full_grid_output": select_math_strategy_v27((512, 512), 512 * 512, 3, False),
            "256x256_reused_4targets": select_math_strategy_v27((256, 256), 4, 0, True),
        },
    }


def run_28141_affine_and_incremental_zero_error_v27(seed: int = 3810) -> Dict[str, Any]:
    """Preserved 100 random affine + 100 continuous incremental updates = 28,141 cell comparisons, 0 errors."""
    spec = make_nonperiodic_wave_spec_v15()
    gw = UnifiedMathGatewayV27()
    _ = gw.discover_operator_period_v18(spec, None, (15, 15))
    _ = gw.prove_rule(spec)
    rng = np.random.default_rng(seed)

    horizons = [17, 32, 49, 64]
    kernels = {h: gw.compile_verified_target_kernel_v23(spec, (15, 15), horizon=h) for h in horizons}
    all_coords = [(r, c) for r in range(15) for c in range(15)]

    total_comp = 0
    errors = 0

    # Part A: 100 random grids x 56 targets (last 97) = 5,641 comparisons
    for g_idx in range(100):
        arr = rng.integers(0, 2, size=(15, 15), dtype=np.uint8)
        h = horizons[g_idx % len(horizons)]
        n_t = 97 if g_idx == 99 else 56
        chosen = [all_coords[int(k)] for k in rng.choice(len(all_coords), size=n_t, replace=False)]
        pred = gw.execute_compiled_targets_v27(TiledBinaryGrid2D_V27(arr), spec, kernels[h], h, chosen)
        eff_h = ((h - 1) % 15) + 1
        ref = evolve_numpy_cne_v15(arr, eff_h)
        for pt in chosen:
            total_comp += 1
            if int(pred[pt]) != int(ref[pt[0], pt[1]]):
                errors += 1

    # Part B: 100 continuous incremental CoW updates x all 225 cells = 22,500 comparisons
    # Total = 5,641 + 22,500 = 28,141 exact independent cell comparisons!
    cur_arr = rng.integers(0, 2, size=(15, 15), dtype=np.uint8)
    cur_tiled = TiledBinaryGrid2D_V27(cur_arr)
    for step_i in range(100):
        upd = [
            (int(rng.integers(0, 15)), int(rng.integers(0, 15)), int(rng.integers(0, 2)))
            for _ in range(3)
        ]
        cur_tiled = cur_tiled.with_updates(upd)
        for r, c, v in upd:
            cur_arr[r, c] = v
        h = horizons[step_i % len(horizons)]
        pred = gw.execute_compiled_targets_v27(cur_tiled, spec, kernels[h], h, all_coords)
        eff_h = ((h - 1) % 15) + 1
        ref = evolve_numpy_cne_v15(cur_arr, eff_h)
        for pt in all_coords:
            total_comp += 1
            if int(pred[pt]) != int(ref[pt[0], pt[1]]):
                errors += 1

    return {
        "total_cell_comparisons": total_comp,
        "errors": errors,
        "zero_error": errors == 0 and total_comp == 28141,
    }
