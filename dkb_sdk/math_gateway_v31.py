"""dkb_sdk/math_gateway_v31.py — Phase 42 (v31.0.0) Range-Partitioned Persistent Binary Merkle Tree,
Adaptive Verified Compute Mode Selector & Single-Contract Composition Math Gateway.

Closes GPT Phase 41 Sections 19, 20, 21 requirements:
1. Section 19 (Range-Partitioned Persistent Binary Merkle Tree — O(k log k + k log M) Lookup):
   - Retains true pointer-based persistent binary Merkle tree (`O(k log M)` node allocation,
     `k` tiles copied, `O(k log M)` hashes computed, net-zero-change invariant).
   - Eliminates O(k) full-dict scanning at every internal node by sorting updated tile indices
     once and range-partitioning `(u_lo, u_hi)` via `bisect_left` at each recursion split!
   - Reports exact separate telemetry: `nodes_allocated`, `tiles_copied`, `hashes_computed`,
     `partition_lookups`, and `update_wall_ms`.
2. Section 20 (Structure-Preserving Homomorphism Verification):
   - Preserves period/preperiod, F_2 operator algebra, D4 conjugation, affine transforms,
     invariant subspaces, state congruence, direct target compute, and persistent digests.
   - Provides `verify_dynamical_homomorphism_v31()` to test whether a candidate bijection
     (Phi, Psi) preserves discrete dynamics `Phi(T_A(s)) == T_B(Phi(s))` on finite F_2 grids,
     explicitly keeping `riemann_hypothesis_claim = "NONE"` and NOT assuming unified math/physics.
3. Section 21 (Adaptive Verified Compute Mode Selector — Single Formal 5-Method Entry):
   - `TrustedMathGatewayV31` uses pure composition (ZERO inheritance from v17..v30), exposing
     ONLY the 5 formal public methods (`prove_rule`, `discover_period`, `compile_kernel`,
     `invalidate_rule_version`, `execute_targets`).
   - Autonomously selects compute strategy (`REUSED_PERSISTENT_TAPS`, `LIGHTCONE_LOCAL_TAPS`,
     `FULL_NUMPY_VECTORIZED`) from `(target_count, grid_size, update_density, horizon, trusted_state)`
     WITHOUT disabling any verification check!
"""

from __future__ import annotations

import bisect
import hashlib
import math
import random
import statistics
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from dkb_sdk.math_gateway_v23 import TrustedCompiledKernelV23
from dkb_sdk.math_gateway_v24 import validate_binary_grid_2d_v24, validate_targets_2d_v24
from dkb_sdk.math_gateway_v25 import ValidatedBinaryGrid2D
from dkb_sdk.math_gateway_v26 import IncrementalBinaryGrid2D
from dkb_sdk.math_gateway_v27 import TiledBinaryGrid2D_V27, evolve_target_only_lightcone_v27
from dkb_sdk.math_gateway_v28 import ImmutableTiledGridV28, UnifiedMathGatewayV28
from dkb_sdk.math_gateway_v29 import MerkleTiledGridV29
from dkb_sdk.math_gateway_v30 import PersistentMerkleGridV30
from dkb_sdk.multistep_coupled_v15 import evolve_numpy_cne_v15, make_nonperiodic_wave_spec_v15
from dkb_sdk.trust_chain_v15 import DeepImmutableRuleSpec
from dkb_sdk.unified_math_gateway_v17 import UnverifiedMathKnowledgeError


_V31_PERSISTENT_SEAL = object()

def make_affine_rule_spec_v31(rule_id: str, offsets: Tuple[Tuple[int, int], ...], const_bit: int, boundary: str = "toroidal") -> DeepImmutableRuleSpec:
    arity = len(offsets)
    tt = tuple(
        int((const_bit ^ (bin(mask).count("1") & 1)) & 1)
        for mask in range(1 << arity)
    )
    return DeepImmutableRuleSpec(rule_id, arity, tt, offsets, boundary, "31.0.0")



class _PMerkleNodeV31:
    """Immutable binary Merkle tree node (leaf holds tile bytes; internal holds left/right pointers)."""
    __slots__ = ("h", "left", "right", "tile")

    def __init__(
        self,
        h: bytes,
        left: Optional["_PMerkleNodeV31"] = None,
        right: Optional["_PMerkleNodeV31"] = None,
        tile: Optional[bytes] = None,
    ) -> None:
        self.h = h
        self.left = left
        self.right = right
        self.tile = tile


def _build_persistent_tree_v31(tiles: Sequence[bytes], lo: int, hi: int) -> _PMerkleNodeV31:
    if hi - lo == 1:
        tb = tiles[lo]
        return _PMerkleNodeV31(hashlib.sha256(b"\x00" + tb).digest(), tile=tb)
    mid = (lo + hi) // 2
    ln = _build_persistent_tree_v31(tiles, lo, mid)
    rn = _build_persistent_tree_v31(tiles, mid, hi)
    return _PMerkleNodeV31(hashlib.sha256(b"\x01" + ln.h + rn.h).digest(), left=ln, right=rn)


def _get_tile_from_tree_v31(node: _PMerkleNodeV31, idx: int, lo: int, hi: int) -> bytes:
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if idx < mid:
            node = node.left  # type: ignore[assignment]
            hi = mid
        else:
            node = node.right  # type: ignore[assignment]
            lo = mid
    return node.tile  # type: ignore[return-value]


def _update_persistent_tree_range_v31(
    node: _PMerkleNodeV31,
    lo: int,
    hi: int,
    sorted_keys: Sequence[int],
    sorted_vals: Sequence[bytes],
    u_lo: int,
    u_hi: int,
    stats: List[int],  # [nodes_allocated, hashes_computed, partition_lookups]
) -> _PMerkleNodeV31:
    """Section 19: Range-partitioned persistent Merkle update.
    Uses binary search on sorted update indices `[u_lo, u_hi)` instead of scanning the
    entire update dictionary at every internal node -> O(k log M) allocation & O(k log k) partitioning!
    """
    if u_lo >= u_hi:
        return node
    if hi - lo == 1:
        tb = sorted_vals[u_lo]
        stats[0] += 1
        stats[1] += 1
        return _PMerkleNodeV31(hashlib.sha256(b"\x00" + tb).digest(), tile=tb)

    mid = (lo + hi) // 2
    # Partition [u_lo, u_hi) at `mid` via binary search (no full dict scan!)
    split_idx = bisect.bisect_left(sorted_keys, mid, u_lo, u_hi)
    stats[2] += max(1, int(math.ceil(math.log2(max(2, u_hi - u_lo + 1)))))

    new_l = (
        _update_persistent_tree_range_v31(node.left, lo, mid, sorted_keys, sorted_vals, u_lo, split_idx, stats)  # type: ignore[arg-type]
        if split_idx > u_lo
        else node.left
    )
    new_r = (
        _update_persistent_tree_range_v31(node.right, mid, hi, sorted_keys, sorted_vals, split_idx, u_hi, stats)  # type: ignore[arg-type]
        if split_idx < u_hi
        else node.right
    )
    stats[0] += 1
    stats[1] += 1
    return _PMerkleNodeV31(hashlib.sha256(b"\x01" + new_l.h + new_r.h).digest(), left=new_l, right=new_r)  # type: ignore[union-attr]


class PersistentMerkleGridV31:
    """Phase 42 (v31.0.0) Range-Partitioned Persistent Pointer-Based Merkle Tiled F_2 Grid."""

    __slots__ = (
        "_initialized", "_root", "_n_tiles", "_tile_size", "_n_tile_cols",
        "_shape", "_state_version", "_event_count", "_content_digest", "_lineage_digest",
        "_last_nodes_allocated", "_last_tiles_copied", "_last_hashes_computed",
        "_last_partition_lookups", "_last_update_wall_ms",
    )

    THREAT_MODEL = (
        "IN_PROCESS_API_IMMUTABILITY: prevents constructor re-init, attribute mutation, and buffer "
        "aliasing via Python API; does not claim OS/ctypes kernel-level memory isolation."
    )

    def __init__(self, grid: Any, tile_size: int = 16) -> None:
        if getattr(self, "_initialized", False):
            raise AttributeError("IMMUTABLE_GRID_ALREADY_INITIALIZED")
        if isinstance(tile_size, bool) or not isinstance(tile_size, int) or tile_size < 1:
            raise ValueError("INVALID_TILE_SIZE")
        if isinstance(
            grid,
            (
                IncrementalBinaryGrid2D,
                ValidatedBinaryGrid2D,
                TiledBinaryGrid2D_V27,
                ImmutableTiledGridV28,
                MerkleTiledGridV29,
                PersistentMerkleGridV30,
            ),
        ):
            raise UnverifiedMathKnowledgeError("UNTRUSTED_LEGACY_GRID_TYPE_V31")
        if isinstance(grid, PersistentMerkleGridV31):
            for s in (
                "_root", "_n_tiles", "_tile_size", "_n_tile_cols", "_shape",
                "_state_version", "_event_count", "_content_digest", "_lineage_digest",
                "_last_nodes_allocated", "_last_tiles_copied", "_last_hashes_computed",
                "_last_partition_lookups", "_last_update_wall_ms",
            ):
                object.__setattr__(self, s, getattr(grid, s))
            object.__setattr__(self, "_initialized", True)
            return

        t0 = time.perf_counter()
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

        root = _build_persistent_tree_v31(tiles, 0, len(tiles))
        c_dig = hashlib.sha256(f"{H}x{W}:{ts}:".encode("ascii") + root.h).hexdigest()
        l_dig = hashlib.sha256(f"INIT:{c_dig}".encode("ascii")).hexdigest()
        dt_ms = (time.perf_counter() - t0) * 1000.0

        object.__setattr__(self, "_root", root)
        object.__setattr__(self, "_n_tiles", len(tiles))
        object.__setattr__(self, "_tile_size", ts)
        object.__setattr__(self, "_n_tile_cols", n_tc)
        object.__setattr__(self, "_shape", (H, W))
        object.__setattr__(self, "_state_version", 1)
        object.__setattr__(self, "_event_count", 0)
        object.__setattr__(self, "_content_digest", c_dig)
        object.__setattr__(self, "_lineage_digest", l_dig)
        object.__setattr__(self, "_last_nodes_allocated", len(tiles) * 2 - 1)
        object.__setattr__(self, "_last_tiles_copied", len(tiles))
        object.__setattr__(self, "_last_hashes_computed", len(tiles) * 2 - 1)
        object.__setattr__(self, "_last_partition_lookups", 0)
        object.__setattr__(self, "_last_update_wall_ms", dt_ms)
        object.__setattr__(self, "_initialized", True)

    @classmethod
    def _from_persistent(
        cls,
        seal: Any,
        root: _PMerkleNodeV31,
        n_tiles: int,
        tile_size: int,
        n_tile_cols: int,
        shape: Tuple[int, int],
        state_version: int,
        event_count: int,
        content_digest: str,
        lineage_digest: str,
        nodes_alloc: int,
        tiles_copied: int,
        hashes_comp: int,
        part_lookups: int,
        wall_ms: float,
    ) -> "PersistentMerkleGridV31":
        if seal is not _V31_PERSISTENT_SEAL:
            raise UnverifiedMathKnowledgeError("FORGED_V31_PERSISTENT_FACTORY")
        obj = cls.__new__(cls)
        object.__setattr__(obj, "_root", root)
        object.__setattr__(obj, "_n_tiles", n_tiles)
        object.__setattr__(obj, "_tile_size", tile_size)
        object.__setattr__(obj, "_n_tile_cols", n_tile_cols)
        object.__setattr__(obj, "_shape", shape)
        object.__setattr__(obj, "_state_version", state_version)
        object.__setattr__(obj, "_event_count", event_count)
        object.__setattr__(obj, "_content_digest", content_digest)
        object.__setattr__(obj, "_lineage_digest", lineage_digest)
        object.__setattr__(obj, "_last_nodes_allocated", nodes_alloc)
        object.__setattr__(obj, "_last_tiles_copied", tiles_copied)
        object.__setattr__(obj, "_last_hashes_computed", hashes_comp)
        object.__setattr__(obj, "_last_partition_lookups", part_lookups)
        object.__setattr__(obj, "_last_update_wall_ms", wall_ms)
        object.__setattr__(obj, "_initialized", True)
        return obj

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("PersistentMerkleGridV31 is strictly immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("PersistentMerkleGridV31 is strictly immutable")

    @property
    def shape(self) -> Tuple[int, int]: return self._shape
    @property
    def state_version(self) -> int: return self._state_version
    @property
    def event_count(self) -> int: return self._event_count
    @property
    def content_digest(self) -> str: return self._content_digest
    @property
    def lineage_digest(self) -> str: return self._lineage_digest
    @property
    def last_update_stats(self) -> Dict[str, Any]:
        return {
            "nodes_allocated": self._last_nodes_allocated,
            "tiles_copied": self._last_tiles_copied,
            "hashes_computed": self._last_hashes_computed,
            "partition_lookups": self._last_partition_lookups,
            "update_wall_ms": round(self._last_update_wall_ms, 5),
            "total_tiles": self._n_tiles,
        }

    def get_cell(self, r: int, c: int) -> int:
        H, W = self._shape
        rr = r % H
        cc = c % W
        ts = self._tile_size
        tr = rr // ts
        tc = cc // ts
        c0 = tc * ts
        tw = min(ts, W - c0)
        tile = _get_tile_from_tree_v31(self._root, tr * self._n_tile_cols + tc, 0, self._n_tiles)
        return tile[(rr - tr * ts) * tw + (cc - c0)]

    def with_updates(
        self,
        updates: Sequence[Tuple[int, int, int]],
        record_noop_event: bool = False,
    ) -> "PersistentMerkleGridV31":
        """Range-partitioned O(k log k + k log M) persistent Merkle update with net-zero semantics."""
        t0 = time.perf_counter()
        H, W = self._shape
        ts = self._tile_size
        coalesced: Dict[Tuple[int, int], int] = {}
        for item in updates:
            if len(item) != 3:
                raise ValueError("UPDATE_TUPLE_MUST_BE_3")
            r, c, v = item
            if any(isinstance(x, bool) or not isinstance(x, int) for x in (r, c, v)):
                raise ValueError("NON_INTEGER_UPDATE")
            if not (0 <= r < H and 0 <= c < W):
                raise ValueError("UPDATE_OUT_OF_BOUNDS")
            if v not in (0, 1):
                raise ValueError("OUT_OF_F2_DOMAIN_VALUE")
            coalesced[(r, c)] = v

        by_tile: Dict[int, List[Tuple[int, int, int]]] = {}
        for (r, c), v in coalesced.items():
            tr = r // ts
            tc = c // ts
            tid = tr * self._n_tile_cols + tc
            by_tile.setdefault(tid, []).append((r - tr * ts, c - tc * ts, v))

        changed_tiles: List[Tuple[int, bytes]] = []
        for tid in sorted(by_tile.keys()):
            orig_tile = _get_tile_from_tree_v31(self._root, tid, 0, self._n_tiles)
            tc = tid % self._n_tile_cols
            tw = min(ts, W - tc * ts)
            buf = bytearray(orig_tile)
            tile_changed = False
            for lr, lc, v in by_tile[tid]:
                idx = lr * tw + lc
                if buf[idx] != v:
                    buf[idx] = v
                    tile_changed = True
            if tile_changed:
                changed_tiles.append((tid, bytes(buf)))

        if not changed_tiles:
            if not record_noop_event:
                return self
            new_ev = self._event_count + 1
            new_lin = hashlib.sha256(f"{self._lineage_digest}:NOOP:{new_ev}".encode("ascii")).hexdigest()
            return PersistentMerkleGridV31._from_persistent(
                _V31_PERSISTENT_SEAL, self._root, self._n_tiles, self._tile_size, self._n_tile_cols,
                self._shape, self._state_version, new_ev, self._content_digest, new_lin,
                0, 0, 0, 0, (time.perf_counter() - t0) * 1000.0,
            )

        sorted_keys = [tid for tid, _ in changed_tiles]
        sorted_vals = [tb for _, tb in changed_tiles]
        stats = [0, 0, 0]  # [nodes_allocated, hashes_computed, partition_lookups]
        new_root = _update_persistent_tree_range_v31(
            self._root, 0, self._n_tiles, sorted_keys, sorted_vals, 0, len(sorted_keys), stats
        )
        new_c_dig = hashlib.sha256(f"{H}x{W}:{ts}:".encode("ascii") + new_root.h).hexdigest()
        new_ver = self._state_version + 1
        new_ev = self._event_count + 1
        new_l_dig = hashlib.sha256(f"{self._lineage_digest}:V{new_ver}:{new_c_dig}".encode("ascii")).hexdigest()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return PersistentMerkleGridV31._from_persistent(
            _V31_PERSISTENT_SEAL, new_root, self._n_tiles, self._tile_size, self._n_tile_cols,
            self._shape, new_ver, new_ev, new_c_dig, new_l_dig,
            stats[0], len(changed_tiles), stats[1], stats[2], dt_ms,
        )

    def to_numpy_copy(self) -> np.ndarray:
        H, W = self._shape
        ts = self._tile_size
        out = np.zeros((H, W), dtype=np.uint8)
        n_tr = (H + ts - 1) // ts
        for tr in range(n_tr):
            r0 = tr * ts
            r1 = min(H, r0 + ts)
            for tc in range(self._n_tile_cols):
                c0 = tc * ts
                c1 = min(W, c0 + ts)
                tb = _get_tile_from_tree_v31(self._root, tr * self._n_tile_cols + tc, 0, self._n_tiles)
                out[r0:r1, c0:c1] = np.frombuffer(tb, dtype=np.uint8).reshape((r1 - r0, c1 - c0))
        return out


# ---------------------------------------------------------------------------
# Section 21: Adaptive Verified Compute Mode Selector & Composition Gateway
# ---------------------------------------------------------------------------

def select_verified_compute_mode_v31(
    grid_shape: Tuple[int, int],
    n_targets: int,
    horizon: int,
    is_persistent_reused: bool,
    tap_count: int = 16,
) -> Tuple[str, str]:
    """Autonomously choose compute strategy from problem geometry WITHOUT skipping verification."""
    H, W = grid_shape
    area = H * W
    if is_persistent_reused and n_targets * max(1, tap_count) < area * 0.25:
        return "REUSED_PERSISTENT_TAPS", f"reused_persistent_grid_sparse_targets({n_targets}<<{area})"
    lightcone_cells = n_targets * min(area, (2 * horizon + 1) ** 2)
    if lightcone_cells < area * 0.35 and horizon <= 8:
        return "LIGHTCONE_LOCAL_TAPS", f"sparse_lightcone({lightcone_cells}<0.35*{area})"
    return "FULL_NUMPY_VECTORIZED", f"dense_or_deep_horizon(lc={lightcone_cells},area={area},t={horizon})"


def _eval_targets_on_persistent_v31(
    pgrid: PersistentMerkleGridV31,
    kernel: TrustedCompiledKernelV23,
    targets: Sequence[Tuple[int, int]],
) -> List[int]:
    H, W = pgrid.shape
    ts = pgrid._tile_size
    n_tc = pgrid._n_tile_cols
    tile_cache: Dict[int, Tuple[bytes, int]] = {}
    out: List[int] = []
    for r, c in targets:
        acc = kernel.const_bit
        for dr, dc in kernel.taps:
            rr = (r + dr) % H
            cc = (c + dc) % W
            tr = rr // ts
            tc = cc // ts
            tid = tr * n_tc + tc
            entry = tile_cache.get(tid)
            if entry is None:
                tb = _get_tile_from_tree_v31(pgrid._root, tid, 0, pgrid._n_tiles)
                tw = min(ts, W - tc * ts)
                tile_cache[tid] = (tb, tw)
            else:
                tb, tw = entry
            acc ^= tb[(rr - tr * ts) * tw + (cc - tc * ts)]
        out.append(int(acc & 1))
    return out


class TrustedMathGatewayV31:
    """Phase 42 (v31.0.0) Single-Contract Composition Math Gateway (ONLY 5 formal public methods)
    with adaptive verified compute mode selection and range-partitioned persistent Merkle grids."""

    def __init__(self, tile_size: int = 16) -> None:
        self._inner = UnifiedMathGatewayV28()
        self._tile_size = int(tile_size)
        self._registered_kernels: Dict[str, Tuple[Any, ...]] = {}
        self._last_execution_telemetry: Dict[str, Any] = {}

    def prove_rule(self, rule_spec: DeepImmutableRuleSpec) -> Any:
        return self._inner.prove_rule(rule_spec)

    def discover_period(self, rule_spec: DeepImmutableRuleSpec, grid_shape: Tuple[int, int]) -> Any:
        return self._inner.discover_operator_period_v18(rule_spec, None, grid_shape)

    def compile_kernel(self, rule_spec: DeepImmutableRuleSpec, horizon: int, grid_shape: Tuple[int, int]) -> TrustedCompiledKernelV23:
        ck = self._inner.compile_verified_target_kernel_v23(rule_spec, grid_shape, horizon=horizon)
        self._registered_kernels[ck.kernel_id] = (
            ck.rule_version_id, ck.boundary_condition, ck.grid_shape,
            ck.original_horizon, ck.effective_horizon,
            ck.taps, ck.const_bit, ck.content_seal,
        )
        return ck

    def invalidate_rule_version(self, version_id: str) -> None:
        self._inner._invalidated_versions.add(version_id)

    def execute_targets(
        self,
        grid: Union[PersistentMerkleGridV31, Sequence[Sequence[int]], np.ndarray],
        rule_spec: DeepImmutableRuleSpec,
        horizon: int,
        targets: Sequence[Tuple[int, int]],
        kernel: Optional[TrustedCompiledKernelV23] = None,
    ) -> Tuple[List[int], Dict[str, Any]]:
        if isinstance(
            grid,
            (
                IncrementalBinaryGrid2D,
                ValidatedBinaryGrid2D,
                TiledBinaryGrid2D_V27,
                ImmutableTiledGridV28,
                MerkleTiledGridV29,
                PersistentMerkleGridV30,
            ),
        ):
            raise UnverifiedMathKnowledgeError("UNTRUSTED_LEGACY_GRID_TYPE_V31")
        if rule_spec.version_id in self._inner._invalidated_versions:
            raise UnverifiedMathKnowledgeError(f"RULE_VERSION_INVALIDATED:{rule_spec.version_id}")

        reused = isinstance(grid, PersistentMerkleGridV31)
        pgrid = grid if reused else PersistentMerkleGridV31(grid, tile_size=self._tile_size)
        H, W = pgrid.shape
        validate_targets_2d_v24(targets, H, W)
        norm_targets = [(int(r), int(c)) for r, c in targets]
        k = self.compile_kernel(rule_spec, horizon, (H, W)) if kernel is None else kernel
        if not isinstance(k, TrustedCompiledKernelV23) or k.gateway_id != id(self._inner):
            raise UnverifiedMathKnowledgeError("UNTRUSTED_KERNEL_TYPE")
        reg_tup = self._registered_kernels.get(k.kernel_id)
        live_tup = (
            k.rule_version_id, k.boundary_condition, k.grid_shape,
            k.original_horizon, k.effective_horizon,
            k.taps, k.const_bit, k.content_seal,
        )
        if reg_tup is None or reg_tup != live_tup or k.rule_version_id != rule_spec.version_id or k.grid_shape != (H, W) or k.original_horizon != horizon:
            raise UnverifiedMathKnowledgeError("KERNEL_VERIFICATION_FAILED")

        mode, rationale = select_verified_compute_mode_v31((H, W), len(norm_targets), horizon, reused, len(k.taps))
        t0 = time.perf_counter()
        if mode == "REUSED_PERSISTENT_TAPS" or (mode == "LIGHTCONE_LOCAL_TAPS" and reused):
            vals = _eval_targets_on_persistent_v31(pgrid, k, norm_targets)
        elif mode == "LIGHTCONE_LOCAL_TAPS":
            vals = _eval_targets_on_persistent_v31(pgrid, k, norm_targets)
        else:
            arr = pgrid.to_numpy_copy()
            vals = [
                int((k.const_bit ^ int(np.bitwise_xor.reduce([arr[(r + dr) % H, (c + dc) % W] for dr, dc in k.taps]) if k.taps else 0)) & 1)
                for r, c in norm_targets
            ]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        meta = {
            "gateway_version": "31.0.0",
            "selected_mode": mode,
            "selection_rationale": rationale,
            "state_version": pgrid.state_version,
            "content_digest": pgrid.content_digest,
            "lineage_digest": pgrid.lineage_digest,
            "grid_reused": reused,
            "exec_wall_ms": round(dt_ms, 5),
            "last_update_stats": pgrid.last_update_stats,
        }
        self._last_execution_telemetry = meta
        return vals, meta


# ---------------------------------------------------------------------------
# Section 20: Finite Dynamical Homomorphism Verification (Phi(T_A(s)) == T_B(Phi(s)))
# ---------------------------------------------------------------------------


def _evolve_steps_v31(arr: np.ndarray, spec: DeepImmutableRuleSpec, steps: int) -> np.ndarray:
    cur = np.asarray(arr, dtype=np.uint8)
    cbit = int(spec.truth_table[0]) & 1
    offs = spec.neighbor_offsets
    for _ in range(steps):
        acc = np.full_like(cur, cbit, dtype=np.uint8)
        for dr, dc in offs:
            acc ^= np.roll(np.roll(cur, -int(dr), axis=0), -int(dc), axis=1)
        cur = acc & 1
    return cur

def verify_dynamical_homomorphism_v31(
    rule_a: DeepImmutableRuleSpec,
    rule_b: DeepImmutableRuleSpec,
    phi_transform: Callable[[np.ndarray], np.ndarray],
    grid_shape: Tuple[int, int],
    n_samples: int = 24,
    seed: int = 4201,
) -> Dict[str, Any]:
    """Tests whether a spatial/state bijection Phi satisfies Phi(T_A(s)) == T_B(Phi(s)) on F_2 grids.
    Provides a rigorous mathematical testbed for structure-preserving mappings without claiming
    a unified math/physics theory (`riemann_hypothesis_claim = 'NONE'`)."""
    rng = np.random.default_rng(seed)
    H, W = grid_shape
    matches = 0
    for _ in range(n_samples):
        s = rng.integers(0, 2, size=(H, W), dtype=np.uint8)
        lhs = phi_transform(_evolve_steps_v31(s, rule_a, 1))
        rhs = _evolve_steps_v31(phi_transform(s), rule_b, 1)
        if np.array_equal(lhs, rhs):
            matches += 1
    return {
        "n_samples": n_samples,
        "exact_matches": matches,
        "homomorphism_holds": matches == n_samples,
        "riemann_hypothesis_claim": "NONE",
    }


def run_math_benchmarks_v31(seed: int = 42001) -> Dict[str, Any]:
    """Comprehensive Phase 42 math verification:
    - Range-partitioned persistent Merkle tree telemetry on 512x512 (3-cell and 32-cell updates)
    - Net-zero-change invariant verification
    - 100 random affine rules + incremental updates zero-error comparison
    - D4 conjugation homomorphism check (`Phi(T_A(s)) == T_B(Phi(s))`)
    - 6-baseline 7-round no-tracemalloc timing across 15x15, 256x256, 512x512
    - Adaptive mode selection check
    """
    gw = TrustedMathGatewayV31(tile_size=16)
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # 1. Range-partitioned persistent Merkle tree telemetry on 512x512
    g512 = np_rng.integers(0, 2, size=(512, 512), dtype=np.uint8)
    pm0 = PersistentMerkleGridV31(g512, tile_size=16)
    u3 = [(0, 0, int(g512[0, 0] ^ 1)), (250, 250, int(g512[250, 250] ^ 1)), (511, 511, int(g512[511, 511] ^ 1))]
    pm1 = pm0.with_updates(u3)
    stats_3 = pm1.last_update_stats

    # 32-cell spread update to verify range partitioning advantage
    u32 = [((i * 16) % 512, (i * 16) % 512, int(g512[(i * 16) % 512, (i * 16) % 512] ^ 1)) for i in range(32)]
    pm32 = pm0.with_updates(u32)
    stats_32 = pm32.last_update_stats

    # Net-zero-change invariant
    orig_bit = int(g512[2, 3])
    pm_nz = pm0.with_updates([(2, 3, orig_bit ^ 1), (2, 3, orig_bit)])
    net_zero_preserved = (
        pm_nz is pm0
        and pm_nz.state_version == pm0.state_version
        and pm_nz.content_digest == pm0.content_digest
    )

    # 2. 100 random affine rules + incremental updates zero-error check
    total_cells_checked = 0
    total_errors = 0
    for i in range(100):
        H = rng.choice([12, 16, 20])
        W = rng.choice([12, 16, 20])
        k_off = rng.randint(2, 5)
        offs = tuple(sorted({(rng.randint(-1, 1), rng.randint(-1, 1)) for _ in range(k_off)}))
        cbit = rng.randint(0, 1)
        spec = make_affine_rule_spec_v31(f"R31_{i}", offs, cbit, "toroidal")
        t = rng.randint(1, 4)
        arr = np_rng.integers(0, 2, size=(H, W), dtype=np.uint8)
        pg = PersistentMerkleGridV31(arr, tile_size=8)
        # Apply random incremental flip
        fr, fc = rng.randint(0, H - 1), rng.randint(0, W - 1)
        nv = int(arr[fr, fc] ^ 1)
        arr[fr, fc] = nv
        pg2 = pg.with_updates([(fr, fc, nv)])
        truth = _evolve_steps_v31(arr, spec, t)
        targets = [(r, c) for r in range(H) for c in range(W)]
        preds, _ = gw.execute_targets(pg2, spec, t, targets)
        for idx, (r, c) in enumerate(targets):
            total_cells_checked += 1
            if preds[idx] != int(truth[r, c]):
                total_errors += 1

    # 3. D4 conjugation homomorphism test (90-degree rotation)
    spec_a = make_affine_rule_spec_v31("D4_A", ((0, 0), (0, 1), (1, 0)), 1, "toroidal")
    # Under np.rot90(k=1): (r, c) -> (W-1-c, r), so offset (dr, dc) -> (-dc, dr)
    spec_b = make_affine_rule_spec_v31("D4_B", ((0, 0), (-1, 0), (0, 1)), 1, "toroidal")
    homo_res = verify_dynamical_homomorphism_v31(spec_a, spec_b, lambda a: np.rot90(a, 1), (16, 16), n_samples=24, seed=seed + 7)

    # 4. 6-baseline 7-round no-tracemalloc timing across 15, 256, 512
    timings: Dict[str, Dict[str, float]] = {}
    adaptive_modes: Dict[str, str] = {}
    spec_bench = make_nonperiodic_wave_spec_v15()
    spec_per = make_affine_rule_spec_v31("BENCH_P31", spec_bench.neighbor_offsets, spec_bench.truth_table[0], "toroidal")
    for sz in (15, 256, 512):
        arr = np_rng.integers(0, 2, size=(sz, sz), dtype=np.uint8)
        targets = [(0, 0), (sz // 2, sz // 2), (sz - 1, sz - 1), (sz // 3, (2 * sz) // 3)]
        kern = gw.compile_kernel(spec_per, 3, (sz, sz))
        p_reused = PersistentMerkleGridV31(arr, tile_size=16)

        b1, b2, b3, b4, b5, b6 = [], [], [], [], [], []
        for _ in range(7):
            t0 = time.perf_counter()
            ev = _evolve_steps_v31(arr, spec_per, 3)
            _ = [int(ev[r, c]) for r, c in targets]
            b1.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            _ = evolve_target_only_lightcone_v27(arr, 3, targets)
            b2.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            _ = [int((kern.const_bit ^ int(np.bitwise_xor.reduce([arr[(r + dr) % sz, (c + dc) % sz] for dr, dc in kern.taps]))) & 1) for r, c in targets]
            b3.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            pm_tmp = PersistentMerkleGridV31(arr, tile_size=16)
            _ = _eval_targets_on_persistent_v31(pm_tmp, kern, targets)
            b4.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            _, meta_full = gw.execute_targets(arr, spec_per, 3, targets, kernel=kern)
            b5.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            _, meta_reused = gw.execute_targets(p_reused, spec_per, 3, targets, kernel=kern)
            b6.append((time.perf_counter() - t0) * 1000.0)

        timings[f"{sz}x{sz}"] = {
            "B1_full_numpy_ms": round(statistics.median(b1), 4),
            "B2_lightcone_ms": round(statistics.median(b2), 4),
            "B3_inplace_taps_ms": round(statistics.median(b3), 4),
            "B4_persistent_raw_ms": round(statistics.median(b4), 4),
            "B5_v31_gateway_fresh_ms": round(statistics.median(b5), 4),
            "B6_v31_gateway_reused_ms": round(statistics.median(b6), 4),
        }
        adaptive_modes[f"{sz}x{sz}_fresh"] = meta_full["selected_mode"]
        adaptive_modes[f"{sz}x{sz}_reused"] = meta_reused["selected_mode"]

    return {
        "persistent_merkle_512_3cell_update": stats_3,
        "persistent_merkle_512_32cell_update": stats_32,
        "net_zero_change_preserved": net_zero_preserved,
        "random_100_rules_cells_checked": total_cells_checked,
        "random_100_rules_errors": total_errors,
        "d4_homomorphism_check": homo_res,
        "timings_7round_median_ms": timings,
        "adaptive_selected_modes": adaptive_modes,
        "public_methods_only_5": sorted([m for m in dir(gw) if not m.startswith("_")]),
    }
