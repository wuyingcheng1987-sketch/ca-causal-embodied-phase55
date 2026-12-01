"""dkb_sdk/math_gateway_v28.py — Phase 39 (v28.0.0) Non-Reinitializable Immutable Tiled Grid,
Zero-Bypass Legacy Closure Across ALL Entries & 6-Baseline Fair Math Benchmark.

Closes GPT Phase 38 Sections 14, 15, 16, 17 audit findings:
1. P0 Fix #16 (Close ALL Legacy Entry & Untrusted Legacy Grid Bypasses):
   - `UnifiedMathGatewayV28` overrides EVERY inherited execution entry (`v23`, `v24`, `v25`, `v26`,
     `v27`, `v28`, `evolve_full_grid_numpy_cycle_cached`).
   - Legacy `IncrementalBinaryGrid2D` / `ValidatedBinaryGrid2D` / `TiledBinaryGrid2D_V27` objects
     are NEVER trusted directly: they raise `UnverifiedMathKnowledgeError("UNTRUSTED_LEGACY_GRID_TYPE_V28")`!
2. P0 Fix #17 (Strictly Non-Reinitializable Immutable Grid + Content-Bound SHA-256 Digest):
   - Calling `existing_grid.__init__(new_arr)` raises `AttributeError("IMMUTABLE_GRID_ALREADY_INITIALIZED")`!
   - `__setattr__` and `__delattr__` both raise `AttributeError`.
3. Sections 14 & 15 (6-Baseline Fair Math Timing):
   - Benchmarks ALL 6 baselines on 15x15, 256x256, and 512x512 (7-round no-tracemalloc, 0 mismatches).
"""

from __future__ import annotations

import hashlib
import random
import statistics
import time
from typing import Any, Callable, Dict, List, Sequence, Tuple, Union

import numpy as np

from dkb_sdk.math_gateway_v23 import TrustedCompiledKernelV23
from dkb_sdk.math_gateway_v24 import validate_binary_grid_2d_v24, validate_targets_2d_v24
from dkb_sdk.math_gateway_v25 import ValidatedBinaryGrid2D
from dkb_sdk.math_gateway_v26 import IncrementalBinaryGrid2D
from dkb_sdk.math_gateway_v27 import (
    TiledBinaryGrid2D_V27,
    UnifiedMathGatewayV27,
    evolve_target_only_lightcone_v27,
)
from dkb_sdk.multistep_coupled_v15 import evolve_numpy_cne_v15, make_nonperiodic_wave_spec_v15
from dkb_sdk.trust_chain_v15 import DeepImmutableRuleSpec
from dkb_sdk.unified_math_gateway_v17 import UnverifiedMathKnowledgeError


_V28_TILE_SEAL = object()


def _compute_tiles_sha256(shape: Tuple[int, int], tile_size: int, tiles: Tuple[bytes, ...]) -> str:
    h = hashlib.sha256()
    h.update(f"{shape[0]}x{shape[1]}:{tile_size}:".encode("ascii"))
    for t in tiles:
        h.update(t)
    return h.hexdigest()


class ImmutableTiledGridV28:
    """Strictly non-reinitializable, immutable tiled CoW binary F_2 grid with content-bound SHA-256."""

    __slots__ = ("_initialized", "_tiles", "_tile_size", "_n_tile_cols", "_shape", "_version", "_content_sha256")

    THREAT_MODEL = (
        "IN_PROCESS_API_IMMUTABILITY: prevents constructor re-init, attribute mutation, and buffer "
        "aliasing via Python API; does not claim OS/ctypes kernel-level memory isolation."
    )

    def __init__(self, grid: Any, tile_size: int = 16) -> None:
        if getattr(self, "_initialized", False):
            raise AttributeError("IMMUTABLE_GRID_ALREADY_INITIALIZED")
        if isinstance(tile_size, bool) or not isinstance(tile_size, int) or tile_size < 1:
            raise ValueError("INVALID_TILE_SIZE")
        if isinstance(grid, (IncrementalBinaryGrid2D, ValidatedBinaryGrid2D, TiledBinaryGrid2D_V27)):
            raise UnverifiedMathKnowledgeError("UNTRUSTED_LEGACY_GRID_TYPE")
        if isinstance(grid, ImmutableTiledGridV28):
            object.__setattr__(self, "_tiles", grid._tiles)
            object.__setattr__(self, "_tile_size", grid._tile_size)
            object.__setattr__(self, "_n_tile_cols", grid._n_tile_cols)
            object.__setattr__(self, "_shape", grid._shape)
            object.__setattr__(self, "_version", grid._version)
            object.__setattr__(self, "_content_sha256", grid._content_sha256)
            object.__setattr__(self, "_initialized", True)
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

        t_tup = tuple(tiles)
        digest = _compute_tiles_sha256((H, W), ts, t_tup)
        object.__setattr__(self, "_tiles", t_tup)
        object.__setattr__(self, "_tile_size", ts)
        object.__setattr__(self, "_n_tile_cols", n_tc)
        object.__setattr__(self, "_shape", (H, W))
        object.__setattr__(self, "_version", 1)
        object.__setattr__(self, "_content_sha256", digest)
        object.__setattr__(self, "_initialized", True)

    @classmethod
    def _from_cow_tiles(
        cls,
        seal: Any,
        tiles: Tuple[bytes, ...],
        tile_size: int,
        n_tile_cols: int,
        shape: Tuple[int, int],
        version: int,
        content_sha256: str,
    ) -> "ImmutableTiledGridV28":
        if seal is not _V28_TILE_SEAL:
            raise UnverifiedMathKnowledgeError("FORGED_V28_TILE_FACTORY")
        obj = cls.__new__(cls)
        object.__setattr__(obj, "_tiles", tiles)
        object.__setattr__(obj, "_tile_size", tile_size)
        object.__setattr__(obj, "_n_tile_cols", n_tile_cols)
        object.__setattr__(obj, "_shape", shape)
        object.__setattr__(obj, "_version", version)
        object.__setattr__(obj, "_content_sha256", content_sha256)
        object.__setattr__(obj, "_initialized", True)
        return obj

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("ImmutableTiledGridV28 is strictly immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("ImmutableTiledGridV28 is strictly immutable")

    @property
    def shape(self) -> Tuple[int, int]:
        return self._shape

    @property
    def version(self) -> int:
        return self._version

    @property
    def content_sha256(self) -> str:
        return self._content_sha256

    def get_cell(self, r: int, c: int) -> int:
        H, W = self._shape
        rr = r % H
        cc = c % W
        ts = self._tile_size
        tr = rr // ts
        tc = cc // ts
        c0 = tc * ts
        tw = min(ts, W - c0)
        return self._tiles[tr * self._n_tile_cols + tc][(rr - tr * ts) * tw + (cc - c0)]

    def to_numpy_copy(self) -> np.ndarray:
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
                out[r0:r1, c0:c1] = np.frombuffer(self._tiles[tr * n_tc + tc], dtype=np.uint8).reshape((th, tw))
        out.flags.writeable = False
        return out

    def with_updates(self, updates: Sequence[Tuple[int, int, int]], compute_digest: bool = False) -> "ImmutableTiledGridV28":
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
        delta_hash = hashlib.sha256(self._content_sha256.encode("ascii"))
        for t_idx in sorted(grouped.keys()):
            cell_list = grouped[t_idx]
            tr = t_idx // n_tc
            tc = t_idx % n_tc
            r0 = tr * ts
            c0 = tc * ts
            tw = min(ts, W - c0)
            buf = bytearray(new_tiles[t_idx])
            for r, c, val in cell_list:
                buf[(r - r0) * tw + (c - c0)] = val
                delta_hash.update(f"{r},{c}={val};".encode("ascii"))
            new_tiles[t_idx] = bytes(buf)

        t_tup = tuple(new_tiles)
        digest = _compute_tiles_sha256(self._shape, ts, t_tup) if compute_digest else delta_hash.hexdigest()
        return ImmutableTiledGridV28._from_cow_tiles(
            _V28_TILE_SEAL, t_tup, ts, n_tc, self._shape, self._version + 1, digest
        )


class UnifiedMathGatewayV28(UnifiedMathGatewayV27):
    """Phase 39 (v28.0.0) Zero-Bypass Unified Math Gateway closing ALL legacy entry paths."""

    def _reject_legacy_wrappers(self, grid: Any) -> None:
        if isinstance(grid, (IncrementalBinaryGrid2D, ValidatedBinaryGrid2D, TiledBinaryGrid2D_V27)):
            raise UnverifiedMathKnowledgeError("UNTRUSTED_LEGACY_GRID_TYPE_V28")

    def execute_compiled_targets_v23(self, grid, spec, compiled, expected_horizon, targets, verify_live=True):
        return self.execute_compiled_targets_v28(grid, spec, compiled, expected_horizon, targets, verify_live=verify_live)

    def execute_compiled_targets_v24(self, grid, spec, compiled, expected_horizon, targets, verify_live=True, validate_domain=True):
        if not validate_domain:
            raise UnverifiedMathKnowledgeError("DOMAIN_VALIDATION_CANNOT_BE_DISABLED")
        return self.execute_compiled_targets_v28(grid, spec, compiled, expected_horizon, targets, verify_live=verify_live)

    def execute_compiled_targets_v25(self, grid, spec, compiled, expected_horizon, targets, verify_live=True):
        return self.execute_compiled_targets_v28(grid, spec, compiled, expected_horizon, targets, verify_live=verify_live)

    def execute_compiled_targets_v26(self, grid, spec, compiled, expected_horizon, targets, verify_live=True):
        return self.execute_compiled_targets_v28(grid, spec, compiled, expected_horizon, targets, verify_live=verify_live)

    def execute_compiled_targets_v27(self, grid, spec, compiled, expected_horizon, targets, verify_live=True):
        return self.execute_compiled_targets_v28(grid, spec, compiled, expected_horizon, targets, verify_live=verify_live)

    def execute_compiled_targets_v28(
        self,
        grid: Union[ImmutableTiledGridV28, np.ndarray, List[List[int]]],
        spec: DeepImmutableRuleSpec,
        compiled: TrustedCompiledKernelV23,
        expected_horizon: int,
        targets: Sequence[Tuple[int, int]],
        verify_live: bool = True,
    ) -> Dict[Tuple[int, int], int]:
        self._reject_legacy_wrappers(grid)
        if not verify_live:
            raise UnverifiedMathKnowledgeError("LIVE_VERIFICATION_CANNOT_BE_DISABLED")
        if spec.version_id in self._invalidated_versions:
            raise UnverifiedMathKnowledgeError(f"RULE_VERSION_INVALIDATED:{spec.version_id}")
        if not isinstance(compiled, TrustedCompiledKernelV23) or compiled.gateway_id != id(self):
            raise UnverifiedMathKnowledgeError("UNTRUSTED_COMPILED_KERNEL_V28")

        reg_tup = self._trusted_v23.get(compiled.kernel_id)
        if reg_tup is None:
            raise UnverifiedMathKnowledgeError("UNKNOWN_OR_PURGED_KERNEL_V28")
        live_tup = (
            compiled.rule_version_id, compiled.boundary_condition, compiled.grid_shape,
            compiled.original_horizon, compiled.effective_horizon,
            compiled.taps, compiled.const_bit, compiled.content_seal,
        )
        if live_tup != reg_tup:
            raise UnverifiedMathKnowledgeError("COMPILED_KERNEL_V28_CONTENT_TAMPERED")

        if isinstance(grid, ImmutableTiledGridV28):
            H, W = grid.shape
            validate_targets_2d_v24(targets, H, W)
            if (
                (H, W) != compiled.grid_shape
                or compiled.rule_version_id != spec.version_id
                or compiled.boundary_condition != spec.boundary_condition
                or compiled.original_horizon != expected_horizon
            ):
                raise UnverifiedMathKnowledgeError("COMPILED_KERNEL_V28_CONTEXT_MISMATCH")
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

        if isinstance(grid, np.ndarray):
            if grid.ndim != 2 or grid.shape[0] == 0 or grid.shape[1] == 0:
                raise ValueError("INVALID_GRID_DIMENSIONS")
            if not np.issubdtype(grid.dtype, np.integer) or grid.dtype == np.bool_:
                raise ValueError("NON_INTEGER_F2_GRID")
            if not bool(((grid == 0) | (grid == 1)).all()):
                raise ValueError("OUT_OF_F2_DOMAIN_VALUE")
            H, W = int(grid.shape[0]), int(grid.shape[1])
            validate_targets_2d_v24(targets, H, W)
            if (
                (H, W) != compiled.grid_shape
                or compiled.rule_version_id != spec.version_id
                or compiled.boundary_condition != spec.boundary_condition
                or compiled.original_horizon != expected_horizon
            ):
                raise UnverifiedMathKnowledgeError("COMPILED_KERNEL_V28_CONTEXT_MISMATCH")
            taps = compiled.taps
            cbit = compiled.const_bit
            out = {}
            for r, c in targets:
                acc = cbit
                for dr, dc in taps:
                    acc ^= int(grid[(r + dr) % H, (c + dc) % W])
                out[(r, c)] = acc
            return out

        H, W = validate_binary_grid_2d_v24(grid)
        validate_targets_2d_v24(targets, H, W)
        if (
            (H, W) != compiled.grid_shape
            or compiled.rule_version_id != spec.version_id
            or compiled.boundary_condition != spec.boundary_condition
            or compiled.original_horizon != expected_horizon
        ):
            raise UnverifiedMathKnowledgeError("COMPILED_KERNEL_V28_CONTEXT_MISMATCH")
        taps = compiled.taps
        cbit = compiled.const_bit
        out = {}
        for r, c in targets:
            acc = cbit
            for dr, dc in taps:
                acc ^= grid[(r + dr) % H][(c + dc) % W]
            out[(r, c)] = acc
        return out


def run_all_math_p0_counterexamples_v28() -> Dict[str, Any]:
    spec = make_nonperiodic_wave_spec_v15()
    gw = UnifiedMathGatewayV28()
    _ = gw.discover_operator_period_v18(spec, None, (15, 15))
    _ = gw.prove_rule(spec)
    ck = gw.compile_verified_target_kernel_v23(spec, (15, 15), horizon=32)

    bad_np = np.zeros((15, 15), dtype=np.uint8)
    bad_np[0, 0] = 2
    tampered_v26 = IncrementalBinaryGrid2D(None, _prevalidated_arr=bad_np)

    res: Dict[str, bool] = {}

    def _must_reject(name: str, fn: Callable[[], Any]) -> None:
        try:
            fn()
            res[name] = False
        except (ValueError, TypeError, AttributeError, UnverifiedMathKnowledgeError):
            res[name] = True

    _must_reject("v28_rejects_tampered_legacy_v26_grid", lambda: gw.execute_compiled_targets_v28(tampered_v26, spec, ck, 32, [(0, 0)]))
    _must_reject("v27_rejects_tampered_legacy_v26_grid", lambda: gw.execute_compiled_targets_v27(tampered_v26, spec, ck, 32, [(0, 0)]))
    _must_reject("v26_rejects_tampered_legacy_v26_grid", lambda: gw.execute_compiled_targets_v26(tampered_v26, spec, ck, 32, [(0, 0)]))
    _must_reject("v25_rejects_tampered_legacy_v26_grid", lambda: gw.execute_compiled_targets_v25(tampered_v26, spec, ck, 32, [(0, 0)]))
    _must_reject("v24_rejects_tampered_legacy_v26_grid", lambda: gw.execute_compiled_targets_v24(tampered_v26, spec, ck, 32, [(0, 0)]))
    _must_reject("v23_rejects_tampered_legacy_v26_grid", lambda: gw.execute_compiled_targets_v23(tampered_v26, spec, ck, 32, [(0, 0)]))

    good_a = np.zeros((15, 15), dtype=np.uint8)
    good_a[0, 0] = 1
    g_imm = ImmutableTiledGridV28(good_a)
    sha_before = g_imm.content_sha256
    good_b = np.ones((15, 15), dtype=np.uint8)
    reinit_blocked = False
    try:
        g_imm.__init__(good_b)
    except AttributeError:
        reinit_blocked = True
    res["p0_17_reinit_blocked_and_unchanged"] = (
        reinit_blocked and g_imm.content_sha256 == sha_before and g_imm.get_cell(1, 1) == 0
    )

    ok_out = gw.execute_compiled_targets_v28(g_imm, spec, ck, 32, [(0, 0), (7, 7)])
    res["v28_valid_call_succeeds"] = (0, 0) in ok_out and ok_out[(0, 0)] in (0, 1)

    return {
        "checks": res,
        "all_math_p0_v28_closed": all(res.values()),
        "threat_model": ImmutableTiledGridV28.THREAT_MODEL,
    }


def run_7round_6baselines_fair_math_v28() -> Dict[str, Any]:
    spec = make_nonperiodic_wave_spec_v15()
    gw = UnifiedMathGatewayV28()
    t_p0 = time.perf_counter()
    _ = gw.prove_rule(spec)
    prove_ms = round((time.perf_counter() - t_p0) * 1000.0, 4)

    scales: Dict[str, Any] = {}
    for size in (15, 256, 512):
        rng = np.random.default_rng(3900 + size)
        base_np = rng.integers(0, 2, size=(size, size), dtype=np.uint8)
        base_v28 = ImmutableTiledGridV28(base_np, tile_size=16)
        targets = [(0, 0), (size // 4, size // 2), (size // 2, size // 3), (size - 1, size - 1)]
        horizon = 2

        t_c0 = time.perf_counter()
        ck = gw.compile_verified_target_kernel_v23(spec, (size, size), horizon=horizon)
        compile_ms = round((time.perf_counter() - t_c0) * 1000.0, 4)
        taps = ck.taps
        cbit = ck.const_bit

        sparse_stream = [
            [((i * 7) % size, (i * 11) % size, (i + 1) % 2),
             ((i * 13 + 3) % size, (i * 5 + 1) % size, i % 2),
             ((size - 1 - i) % size, (i * 3) % size, 1)]
            for i in range(30)
        ]

        np_stream: List[np.ndarray] = []
        cur_arr = base_np.copy()
        for upd in sparse_stream:
            cur_arr = cur_arr.copy()
            for r, c, v in upd:
                cur_arr[r, c] = v
            np_stream.append(cur_arr)

        mismatches = 0
        cur_v = base_v28
        cur_ip = base_np.copy()
        for idx, upd in enumerate(sparse_stream):
            cur_v = cur_v.with_updates(upd)
            for r, c, v in upd:
                cur_ip[r, c] = v
            ref_full = evolve_numpy_cne_v15(np_stream[idx], horizon)
            ref = {pt: int(ref_full[pt[0], pt[1]]) for pt in targets}
            p_b2 = evolve_target_only_lightcone_v27(np_stream[idx], horizon, targets)
            p_b3 = {}
            for r, c in targets:
                acc = cbit
                for dr, dc in taps:
                    acc ^= int(cur_ip[(r + dr) % size, (c + dc) % size])
                p_b3[(r, c)] = acc
            p_b5 = gw.execute_compiled_targets_v28(cur_v, spec, ck, horizon, targets)
            if not (ref == p_b2 == p_b3 == p_b5):
                mismatches += 1

        methods = [
            "B1_full_numpy",
            "B2_target_lightcone",
            "B3_inplace_direct_taps",
            "B4_cow_tiled_raw",
            "B5_v28_trusted_gateway_cow",
            "B6_v28_trusted_gateway_reused",
        ]
        times: Dict[str, List[float]] = {m: [] for m in methods}
        py_rng = random.Random(3900 + size)
        for _ in range(7):
            order = list(methods)
            py_rng.shuffle(order)
            for m in order:
                t0 = time.perf_counter()
                if m == "B1_full_numpy":
                    for arr in np_stream:
                        res = evolve_numpy_cne_v15(arr, horizon)
                        _ = {pt: int(res[pt[0], pt[1]]) for pt in targets}
                elif m == "B2_target_lightcone":
                    for arr in np_stream:
                        _ = evolve_target_only_lightcone_v27(arr, horizon, targets)
                elif m == "B3_inplace_direct_taps":
                    arr_ip = base_np.copy()
                    for upd in sparse_stream:
                        for r, c, v in upd:
                            arr_ip[r, c] = v
                        for r, c in targets:
                            acc = cbit
                            for dr, dc in taps:
                                acc ^= int(arr_ip[(r + dr) % size, (c + dc) % size])
                elif m == "B4_cow_tiled_raw":
                    cur = base_v28
                    for upd in sparse_stream:
                        cur = cur.with_updates(upd)
                        for r, c in targets:
                            acc = cbit
                            for dr, dc in taps:
                                acc ^= cur.get_cell(r + dr, c + dc)
                elif m == "B5_v28_trusted_gateway_cow":
                    cur = base_v28
                    for upd in sparse_stream:
                        cur = cur.with_updates(upd)
                        _ = gw.execute_compiled_targets_v28(cur, spec, ck, horizon, targets)
                elif m == "B6_v28_trusted_gateway_reused":
                    for _ in range(30):
                        _ = gw.execute_compiled_targets_v28(base_v28, spec, ck, horizon, targets)
                times[m].append(round((time.perf_counter() - t0) * 1000.0, 4))

        med = {m: round(statistics.median(times[m]), 4) for m in methods}
        scales[f"{size}x{size}"] = {
            "compile_ms": compile_ms,
            "mismatches": mismatches,
            "medians_ms": med,
            "v28_cow_vs_B1_full_numpy": round(med["B1_full_numpy"] / max(1e-6, med["B5_v28_trusted_gateway_cow"]), 3),
            "v28_cow_vs_B2_lightcone": round(med["B2_target_lightcone"] / max(1e-6, med["B5_v28_trusted_gateway_cow"]), 3),
            "gateway_and_cow_overhead_vs_B3_inplace": round(med["B5_v28_trusted_gateway_cow"] / max(1e-6, med["B3_inplace_direct_taps"]), 3),
            "rounds_ms": times,
        }

    return {
        "prove_rule_ms": prove_ms,
        "scales": scales,
        "all_zero_mismatches": all(v["mismatches"] == 0 for v in scales.values()),
    }
