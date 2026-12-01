"""Phase 25 (SDK v14.0.0) — Generalized 2D/3D Dynamic Background & Perturbation Decomposition.

Covers Section V requirements:
1. Multi-region heterogeneous background (spatial regions with distinct periodic tiles).
2. 3D dynamic cellular environments (D, H, W) with sparse 3D perturbation light-cones.
3. Local rule changes (patched cells trigger localized recomputation, not full invalidation).
4. Interaction between colliding perturbations (exact for both affine and nonlinear rules).
5. Autonomous background discovery (infers spatial tile period & sparse defect set from raw grid).
6. Multi-target shared prediction & task-driven dynamic compute region expansion/contraction.
7. Strict accounting of sparse_compute_steps vs dense_fallback_steps and actual_cell_updates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from dkb_sdk.trust_chain import ImmutableRuleSpec


@dataclass
class DynamicDecompositionReport:
    final_state: object  # 2D or 3D list
    sparse_compute_steps: int
    dense_fallback_steps: int
    actual_cell_updates: int
    full_dense_equivalent_updates: int
    discovered_period: Optional[Tuple[int, ...]]
    initial_perturbation_count: int
    local_rule_patch_count: int
    compute_reduction_ratio: float


# ---------------------------------------------------------------------------
# 1. Autonomous Background Discovery (2D & 3D)
# ---------------------------------------------------------------------------

def discover_periodic_background_2d(
    grid: List[List[int]],
    candidate_periods: Sequence[Tuple[int, int]] = ((1, 1), (1, 2), (2, 1), (2, 2), (2, 4), (4, 2), (4, 4)),
    max_defect_ratio: float = 0.20,
) -> Tuple[Optional[Tuple[int, int]], Optional[List[List[int]]], Set[Tuple[int, int]]]:
    """Autonomously discovers the smallest spatial period (py, px) explaining >= 80% of cells."""
    H, W = len(grid), len(grid[0])
    total = H * W
    best: Optional[Tuple[int, Tuple[int, int], List[List[int]], Set[Tuple[int, int]]]] = None

    for py, px in candidate_periods:
        if H % py != 0 or W % px != 0:
            continue
        tile = [[0] * px for _ in range(py)]
        for r0 in range(py):
            for c0 in range(px):
                ones = 0
                cnt = 0
                for r in range(r0, H, py):
                    row = grid[r]
                    for c in range(c0, W, px):
                        ones += row[c] & 1
                        cnt += 1
                tile[r0][c0] = 1 if ones * 2 >= cnt else 0

        defects: Set[Tuple[int, int]] = set()
        for r in range(H):
            row = grid[r]
            trow = tile[r % py]
            for c in range(W):
                if (row[c] & 1) != trow[c % px]:
                    defects.add((r, c))
        if len(defects) <= int(total * max_defect_ratio):
            # Prefer smallest defect count, then smallest tile area
            score = (len(defects), py * px)
            if best is None or score < (best[0], best[1][0] * best[1][1]):
                best = (len(defects), (py, px), tile, defects)

    if best is None:
        return None, None, set()
    return best[1], best[2], best[3]


def discover_periodic_background_3d(
    grid: List[List[List[int]]],
    candidate_periods: Sequence[Tuple[int, int, int]] = ((1, 1, 1), (1, 2, 2), (2, 2, 2)),
    max_defect_ratio: float = 0.20,
) -> Tuple[Optional[Tuple[int, int, int]], Optional[List[List[List[int]]]], Set[Tuple[int, int, int]]]:
    """Autonomously discovers a 3D periodic tile (pz, py, px) and sparse perturbation set."""
    D, H, W = len(grid), len(grid[0]), len(grid[0][0])
    total = D * H * W
    best = None

    for pz, py, px in candidate_periods:
        if D % pz != 0 or H % py != 0 or W % px != 0:
            continue
        tile = [[[0] * px for _ in range(py)] for _ in range(pz)]
        for z0 in range(pz):
            for y0 in range(py):
                for x0 in range(px):
                    ones = 0
                    cnt = 0
                    for z in range(z0, D, pz):
                        for y in range(y0, H, py):
                            for x in range(x0, W, px):
                                ones += grid[z][y][x] & 1
                                cnt += 1
                    tile[z0][y0][x0] = 1 if ones * 2 >= cnt else 0
        defects: Set[Tuple[int, int, int]] = set()
        for z in range(D):
            for y in range(H):
                for x in range(W):
                    if (grid[z][y][x] & 1) != tile[z % pz][y % py][x % px]:
                        defects.add((z, y, x))
        if len(defects) <= int(total * max_defect_ratio):
            score = (len(defects), pz * py * px)
            if best is None or score < (best[0], best[1][0] * best[1][1] * best[1][2]):
                best = (len(defects), (pz, py, px), tile, defects)

    if best is None:
        return None, None, set()
    return best[1], best[2], best[3]


# ---------------------------------------------------------------------------
# 2. Exact 3D Dense Reference & 3D Sparse Background + Perturbation + Patch Evolution
# ---------------------------------------------------------------------------

def evolve_3d_dense_exact(
    grid: List[List[List[int]]],
    spec: ImmutableRuleSpec,
    horizon: int,
    local_patches: Optional[Dict[Tuple[int, int, int], ImmutableRuleSpec]] = None,
) -> Tuple[List[List[List[int]]], int]:
    """Exact 3D dense evolution supporting toroidal/fixed_zero boundaries and local rule patches."""
    D, H, W = len(grid), len(grid[0]), len(grid[0][0])
    cur = [[row[:] for row in plane] for plane in grid]
    updates = 0
    patches = local_patches or {}
    toroidal = spec.boundary_condition == "toroidal"

    for _ in range(horizon):
        nxt = [[[0] * W for _ in range(H)] for _ in range(D)]
        for z in range(D):
            for y in range(H):
                for x in range(W):
                    cell_spec = patches.get((z, y, x), spec)
                    idx = 0
                    for i, (dz, dy, dx) in enumerate(cell_spec.neighbor_offsets):
                        if toroidal:
                            b = cur[(z + dz) % D][(y + dy) % H][(x + dx) % W]
                        else:
                            nz, ny, nx = z + dz, y + dy, x + dx
                            b = cur[nz][ny][nx] if (0 <= nz < D and 0 <= ny < H and 0 <= nx < W) else 0
                        if b:
                            idx |= (1 << i)
                    nxt[z][y][x] = cell_spec.truth_table[idx]
                    updates += 1
        cur = nxt
    return cur, updates


def evolve_3d_sparse_with_background(
    grid: List[List[List[int]]],
    spec: ImmutableRuleSpec,
    horizon: int,
    local_patches: Optional[Dict[Tuple[int, int, int], ImmutableRuleSpec]] = None,
    sparse_threshold: float = 0.45,
) -> DynamicDecompositionReport:
    """3D exact evolution using autonomous periodic background + sparse perturbations + local patches.

    Handles colliding perturbations and nonlinear/affine rules identically with ZERO approximation error.
    """
    D, H, W = len(grid), len(grid[0]), len(grid[0][0])
    total = D * H * W
    full_equiv = total * horizon
    patches = local_patches or {}

    if spec.boundary_condition != "toroidal":
        final_g, upd = evolve_3d_dense_exact(grid, spec, horizon, local_patches=patches)
        return DynamicDecompositionReport(
            final_state=final_g,
            sparse_compute_steps=0,
            dense_fallback_steps=horizon,
            actual_cell_updates=upd,
            full_dense_equivalent_updates=full_equiv,
            discovered_period=None,
            initial_perturbation_count=0,
            local_rule_patch_count=len(patches),
            compute_reduction_ratio=full_equiv / max(1, upd),
        )

    period, tile, defects = discover_periodic_background_3d(grid)
    if period is None or tile is None:
        final_g, upd = evolve_3d_dense_exact(grid, spec, horizon, local_patches=patches)
        return DynamicDecompositionReport(
            final_state=final_g,
            sparse_compute_steps=0,
            dense_fallback_steps=horizon,
            actual_cell_updates=upd,
            full_dense_equivalent_updates=full_equiv,
            discovered_period=None,
            initial_perturbation_count=0,
            local_rule_patch_count=len(patches),
            compute_reduction_ratio=full_equiv / max(1, upd),
        )

    pz, py, px = period
    cur_tile = [[row[:] for row in plane] for plane in tile]
    cur_defects: Dict[Tuple[int, int, int], int] = {
        (z, y, x): grid[z][y][x] for (z, y, x) in defects
    }
    init_def_count = len(cur_defects)

    # Precompute inverse neighbor offsets (which cells depend on a perturbed cell)
    inv_offsets = [(-dz, -dy, -dx) for (dz, dy, dx) in spec.neighbor_offsets]
    for pspec in patches.values():
        for dz, dy, dx in pspec.neighbor_offsets:
            if (-dz, -dy, -dx) not in inv_offsets:
                inv_offsets.append((-dz, -dy, -dx))

    sparse_steps = 0
    dense_steps = 0
    actual_updates = 0

    for step_idx in range(horizon):
        # Determine candidate active cells: neighbors of current defects + patched cells
        candidates: Set[Tuple[int, int, int]] = set(patches.keys())
        for z, y, x in cur_defects:
            for idz, idy, idx_ in inv_offsets:
                candidates.add(((z + idz) % D, (y + idy) % H, (x + idx_) % W))

        if (len(candidates) + pz * py * px) > int(total * sparse_threshold):
            # Reconstruct full 3D grid and finish remaining steps via exact dense fallback
            dense_grid = [
                [
                    [cur_defects.get((z, y, x), cur_tile[z % pz][y % py][x % px]) for x in range(W)]
                    for y in range(H)
                ]
                for z in range(D)
            ]
            rem = horizon - step_idx
            final_g, upd = evolve_3d_dense_exact(dense_grid, spec, rem, local_patches=patches)
            dense_steps += rem
            actual_updates += upd
            return DynamicDecompositionReport(
                final_state=final_g,
                sparse_compute_steps=sparse_steps,
                dense_fallback_steps=dense_steps,
                actual_cell_updates=actual_updates,
                full_dense_equivalent_updates=full_equiv,
                discovered_period=period,
                initial_perturbation_count=init_def_count,
                local_rule_patch_count=len(patches),
                compute_reduction_ratio=full_equiv / max(1, actual_updates),
            )

        # 1. Evolve small periodic background tile (pz * py * px cells)
        nxt_tile = [[[0] * px for _ in range(py)] for _ in range(pz)]
        for z in range(pz):
            for y in range(py):
                for x in range(px):
                    idx = 0
                    for i, (dz, dy, dx) in enumerate(spec.neighbor_offsets):
                        if cur_tile[(z + dz) % pz][(y + dy) % py][(x + dx) % px]:
                            idx |= (1 << i)
                    nxt_tile[z][y][x] = spec.truth_table[idx]
                    actual_updates += 1

        # 2. Evolve ONLY candidate perturbed/patched cells exactly
        nxt_defects: Dict[Tuple[int, int, int], int] = {}
        for z, y, x in candidates:
            cell_spec = patches.get((z, y, x), spec)
            idx = 0
            for i, (dz, dy, dx) in enumerate(cell_spec.neighbor_offsets):
                nz, ny, nx = (z + dz) % D, (y + dy) % H, (x + dx) % W
                val = cur_defects.get((nz, ny, nx), cur_tile[nz % pz][ny % py][nx % px])
                if val:
                    idx |= (1 << i)
            new_val = cell_spec.truth_table[idx]
            actual_updates += 1
            if new_val != nxt_tile[z % pz][y % py][x % px]:
                nxt_defects[(z, y, x)] = new_val

        cur_tile = nxt_tile
        cur_defects = nxt_defects
        sparse_steps += 1

    final_grid = [
        [
            [cur_defects.get((z, y, x), cur_tile[z % pz][y % py][x % px]) for x in range(W)]
            for y in range(H)
        ]
        for z in range(D)
    ]
    return DynamicDecompositionReport(
        final_state=final_grid,
        sparse_compute_steps=sparse_steps,
        dense_fallback_steps=dense_steps,
        actual_cell_updates=actual_updates,
        full_dense_equivalent_updates=full_equiv,
        discovered_period=period,
        initial_perturbation_count=init_def_count,
        local_rule_patch_count=len(patches),
        compute_reduction_ratio=full_equiv / max(1, actual_updates),
    )


# ---------------------------------------------------------------------------
# 3. 2D Multi-Region Heterogeneous Background + Local Patches + Task-Scoped Light-Cone
# ---------------------------------------------------------------------------

def evolve_2d_dense_with_patches(
    grid: List[List[int]],
    spec: ImmutableRuleSpec,
    horizon: int,
    local_patches: Optional[Dict[Tuple[int, int], ImmutableRuleSpec]] = None,
) -> Tuple[List[List[int]], int]:
    """Exact 2D dense evolution with optional per-cell local rule patches."""
    H, W = len(grid), len(grid[0])
    cur = [row[:] for row in grid]
    patches = local_patches or {}
    toroidal = spec.boundary_condition == "toroidal"
    updates = 0
    for _ in range(horizon):
        nxt = [[0] * W for _ in range(H)]
        for r in range(H):
            for c in range(W):
                cspec = patches.get((r, c), spec)
                idx = 0
                for i, (dr, dc) in enumerate(cspec.neighbor_offsets):
                    if toroidal:
                        b = cur[(r + dr) % H][(c + dc) % W]
                    else:
                        nr, nc = r + dr, c + dc
                        b = cur[nr][nc] if (0 <= nr < H and 0 <= nc < W) else 0
                    if b:
                        idx |= (1 << i)
                nxt[r][c] = cspec.truth_table[idx]
                updates += 1
        cur = nxt
    return cur, updates


def evolve_2d_multiregion_sparse(
    grid: List[List[int]],
    spec: ImmutableRuleSpec,
    horizon: int,
    region_split_col: Optional[int] = None,
    local_patches: Optional[Dict[Tuple[int, int], ImmutableRuleSpec]] = None,
    target_coords: Optional[Sequence[Tuple[int, int]]] = None,
    sparse_threshold: float = 0.50,
) -> DynamicDecompositionReport:
    """2D exact evolution handling multi-region heterogeneous backgrounds, local rule patches,
    and optional task-scoped target_coords (dynamically contracting the compute cone!).
    """
    H, W = len(grid), len(grid[0])
    total = H * W
    full_equiv = total * horizon
    patches = local_patches or {}

    # If target_coords are provided by Action KB, compute exact backward causal light-cone union!
    if target_coords is not None and len(target_coords) > 0:
        toroidal = spec.boundary_condition == "toroidal"
        # Backward layers: layer[t] = cells needed at time t
        layers: List[Set[Tuple[int, int]]] = [set() for _ in range(horizon + 1)]
        layers[horizon] = set(target_coords)
        for t in range(horizon, 0, -1):
            prev_set: Set[Tuple[int, int]] = set()
            for r, c in layers[t]:
                cspec = patches.get((r, c), spec)
                for dr, dc in cspec.neighbor_offsets:
                    if toroidal:
                        prev_set.add(((r + dr) % H, (c + dc) % W))
                    else:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < H and 0 <= nc < W:
                            prev_set.add((nr, nc))
            layers[t - 1] = prev_set

        cone_updates = sum(len(layers[t]) for t in range(1, horizon + 1))
        if cone_updates < int(full_equiv * sparse_threshold):
            # Execute ONLY the exact backward causal light-cone union!
            cur_vals: Dict[Tuple[int, int], int] = {
                (r, c): grid[r][c] for (r, c) in layers[0]
            }
            actual_updates = 0
            for t in range(1, horizon + 1):
                nxt_vals: Dict[Tuple[int, int], int] = {}
                for r, c in layers[t]:
                    cspec = patches.get((r, c), spec)
                    idx = 0
                    for i, (dr, dc) in enumerate(cspec.neighbor_offsets):
                        if toroidal:
                            b = cur_vals[((r + dr) % H, (c + dc) % W)]
                        else:
                            nr, nc = r + dr, c + dc
                            b = cur_vals.get((nr, nc), 0) if (0 <= nr < H and 0 <= nc < W) else 0
                        if b:
                            idx |= (1 << i)
                    nxt_vals[(r, c)] = cspec.truth_table[idx]
                    actual_updates += 1
                cur_vals = nxt_vals
            return DynamicDecompositionReport(
                final_state=cur_vals,
                sparse_compute_steps=horizon,
                dense_fallback_steps=0,
                actual_cell_updates=actual_updates,
                full_dense_equivalent_updates=full_equiv,
                discovered_period=None,
                initial_perturbation_count=len(target_coords),
                local_rule_patch_count=len(patches),
                compute_reduction_ratio=full_equiv / max(1, actual_updates),
            )

    # Multi-region heterogeneous background: treat region seam + defects + patches as sparse active front
    if region_split_col is not None and spec.boundary_condition == "toroidal":
        left_sub = [row[:region_split_col] for row in grid]
        right_sub = [row[region_split_col:] for row in grid]
        pl, tl, dl = discover_periodic_background_2d(left_sub)
        pr, tr, dr_set = discover_periodic_background_2d(right_sub)
        if pl is not None and tl is not None and pr is not None and tr is not None:
            pyl, pxl = pl
            pyr, pxr = pr
            cur_tl = [row[:] for row in tl]
            cur_tr = [row[:] for row in tr]

            def _bg_val(r: int, c: int, tl_: List[List[int]], tr_: List[List[int]]) -> int:
                if c < region_split_col:
                    return tl_[r % pyl][c % pxl]
                return tr_[r % pyr][(c - region_split_col) % pxr]

            # Initial defects include interior defects + seam boundary columns where regions touch
            cur_defects: Dict[Tuple[int, int], int] = {}
            for r, c in dl:
                cur_defects[(r, c)] = grid[r][c]
            for r, c in dr_set:
                cur_defects[(r, c + region_split_col)] = grid[r][c + region_split_col]
            seam_cols = {0, W - 1, region_split_col - 1, region_split_col}
            for r in range(H):
                for sc in seam_cols:
                    cur_defects[(r, sc)] = grid[r][sc]

            init_def_count = len(cur_defects)
            inv_offsets = [(-dr, -dc) for (dr, dc) in spec.neighbor_offsets]
            sparse_steps = 0
            dense_steps = 0
            actual_updates = 0

            for step_idx in range(horizon):
                candidates: Set[Tuple[int, int]] = set(patches.keys())
                for r in range(H):
                    for sc in seam_cols:
                        candidates.add((r, sc))
                for r, c in cur_defects:
                    for idr, idc in inv_offsets:
                        candidates.add(((r + idr) % H, (c + idc) % W))

                if (len(candidates) + pyl * pxl + pyr * pxr) > int(total * sparse_threshold):
                    dense_g = [
                        [cur_defects.get((r, c), _bg_val(r, c, cur_tl, cur_tr)) for c in range(W)]
                        for r in range(H)
                    ]
                    rem = horizon - step_idx
                    fg, upd = evolve_2d_dense_with_patches(dense_g, spec, rem, local_patches=patches)
                    dense_steps += rem
                    actual_updates += upd
                    return DynamicDecompositionReport(
                        final_state=fg,
                        sparse_compute_steps=sparse_steps,
                        dense_fallback_steps=dense_steps,
                        actual_cell_updates=actual_updates,
                        full_dense_equivalent_updates=full_equiv,
                        discovered_period=(max(pyl, pyr), max(pxl, pxr)),
                        initial_perturbation_count=init_def_count,
                        local_rule_patch_count=len(patches),
                        compute_reduction_ratio=full_equiv / max(1, actual_updates),
                    )

                # Evolve left & right periodic tiles independently
                nxt_tl = [[0] * pxl for _ in range(pyl)]
                for r in range(pyl):
                    for c in range(pxl):
                        idx = 0
                        for i, (dr, dc) in enumerate(spec.neighbor_offsets):
                            if cur_tl[(r + dr) % pyl][(c + dc) % pxl]:
                                idx |= (1 << i)
                        nxt_tl[r][c] = spec.truth_table[idx]
                        actual_updates += 1

                nxt_tr = [[0] * pxr for _ in range(pyr)]
                for r in range(pyr):
                    for c in range(pxr):
                        idx = 0
                        for i, (dr, dc) in enumerate(spec.neighbor_offsets):
                            if cur_tr[(r + dr) % pyr][(c + dc) % pxr]:
                                idx |= (1 << i)
                        nxt_tr[r][c] = spec.truth_table[idx]
                        actual_updates += 1

                # Evolve candidate seam/defect/patched cells exactly
                nxt_defects: Dict[Tuple[int, int], int] = {}
                for r, c in candidates:
                    cspec = patches.get((r, c), spec)
                    idx = 0
                    for i, (dr, dc) in enumerate(cspec.neighbor_offsets):
                        nr, nc = (r + dr) % H, (c + dc) % W
                        val = cur_defects.get((nr, nc), _bg_val(nr, nc, cur_tl, cur_tr))
                        if val:
                            idx |= (1 << i)
                    nv = cspec.truth_table[idx]
                    actual_updates += 1
                    if nv != _bg_val(r, c, nxt_tl, nxt_tr):
                        nxt_defects[(r, c)] = nv

                cur_tl, cur_tr = nxt_tl, nxt_tr
                cur_defects = nxt_defects
                sparse_steps += 1

            final_g = [
                [cur_defects.get((r, c), _bg_val(r, c, cur_tl, cur_tr)) for c in range(W)]
                for r in range(H)
            ]
            return DynamicDecompositionReport(
                final_state=final_g,
                sparse_compute_steps=sparse_steps,
                dense_fallback_steps=dense_steps,
                actual_cell_updates=actual_updates,
                full_dense_equivalent_updates=full_equiv,
                discovered_period=(max(pyl, pyr), max(pxl, pxr)),
                initial_perturbation_count=init_def_count,
                local_rule_patch_count=len(patches),
                compute_reduction_ratio=full_equiv / max(1, actual_updates),
            )

    # Single-region fallback
    fg, upd = evolve_2d_dense_with_patches(grid, spec, horizon, local_patches=patches)
    return DynamicDecompositionReport(
        final_state=fg,
        sparse_compute_steps=0,
        dense_fallback_steps=horizon,
        actual_cell_updates=upd,
        full_dense_equivalent_updates=full_equiv,
        discovered_period=None,
        initial_perturbation_count=0,
        local_rule_patch_count=len(patches),
        compute_reduction_ratio=full_equiv / max(1, upd),
    )
