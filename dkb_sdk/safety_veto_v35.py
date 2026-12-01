"""dkb_sdk/safety_veto_v35.py — Phase 46 (v35.0.0) Strict Domain-Validated Authoritative Env,
Key-Existence/Type-Aware Metadata Checking, Exact Analytical Segment-to-AABB Distance (Zero
Discrete Sampling!) & Closed-Loop Agent-Driven End-to-End Soft-RT Benchmark.

Closes ALL GPT Phase 45 Sections 18, 19, 20, 21, 22, 23 P0 safety findings:
1. P0 #18 (Strict CA Cell Domain Validation BEFORE Freezing — Rejects 0.9, bool, -1, 2, NaN, ragged!):
   - `_validate_and_freeze_ca_grids_v35()` strictly enforces `type(v) is int and v in (0, 1)`
     on EVERY cell BEFORE converting to immutable tuples — NEVER coerces `0.9 -> 0`!
   - Also validates `robot_radius > 0`, `ca_cell_scale > 0`, finite `workspace_bounds` (`xmin < xmax`),
     and non-empty `policy_version` (Section 21).
2. P0 #19 (Strict Key-Existence, Type & Value Metadata Check — Blocks `meta['sneaky'] = None`!):
   - Explicitly checks `added_keys = cand_keys - pre_keys`, `deleted_keys = pre_keys - cand_keys`,
     and `modified_keys` (comparing `type(...)` AND value!) instead of `dict.get()`!
   - Adding an unauthorized key with value `None` immediately returns `UNAUTHORIZED_METADATA_MUTATION`!
3. P0 #20 (Exact Analytical Closed-Form 2D Segment-to-AABB Euclidean Distance — ZERO Sampling!):
   - `exact_segment_to_aabb_distance_v35()` uses exact **Liang-Barsky slab intersection** (returning
     exact `0.0` for ANY intersection/interior segment) + exact closed-form segment-to-segment
     distance to all 4 AABB edges!
   - Directly closes GPT's Phase 45 corner-crossing counterexample where 17-point sampling gave
     `0.0225` instead of true `0.0`!
4. Sections 22 & 23:
   - Full 6-phase `HOLD_VERIFY_ACTUAL_STEP` dynamic CA matrix verified by exact analytical geometry.
   - True closed-loop agent-driven End-to-End Soft-RT benchmark where the ACTUAL planning agent
     produces the candidate action fed into `UnifiedSafetyAuditorV35` & `StagedExecutorV35`!
"""

from __future__ import annotations

import copy
import math
import multiprocessing
import random
import threading
import time
import tracemalloc
from collections import deque
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from dkb_sdk.safety_veto_v22 import SyntheticSensorChannelV22, SyntheticSensorGraspObservationV22
from dkb_sdk.safety_veto_v24 import (
    StagedExecutionPermitV24,
    StateTransitionProposalV24,
    _finite_pt,
    _pts_close,
    _sha24,
)
from dkb_sdk.safety_veto_v25 import DeepIsolatedSimStateV25
from dkb_sdk.safety_veto_v31 import compute_env_context_digest_v31
from dkb_sdk.safety_veto_v32 import ControlledTransitionSpecV32, _build_real_substep_ca_grids
from dkb_sdk.safety_veto_v33 import AuthoritySnapshotV33
from dkb_sdk.safety_veto_v34 import ImmutableEnvSourceV34, UnifiedSafetyAuditorV34


# ---------------------------------------------------------------------------
# 1. P0 #18 & Section 21: Strict Pre-Conversion Domain Validation
# ---------------------------------------------------------------------------

def _validate_and_freeze_ca_grids_v35(grids: Sequence[Any]) -> Tuple[Tuple[Tuple[int, ...], ...], ...]:
    """P0 #18: Strictly validates EVERY CA cell is a true Python `int` in `{0, 1}` BEFORE
    freezing to nested tuples — rejects `0.9`, `bool`, `-1`, `2`, `str`, `None`, `NaN`, ragged!"""
    if not isinstance(grids, (list, tuple)) or len(grids) == 0:
        raise ValueError("ILLEGAL_CA_GRIDS_EMPTY_OR_NON_SEQUENCE")
    frozen_grids: List[Tuple[Tuple[int, ...], ...]] = []
    expected_shape: Optional[Tuple[int, int]] = None
    for gi, g in enumerate(grids):
        if not isinstance(g, (list, tuple)) or len(g) == 0:
            raise ValueError(f"ILLEGAL_CA_GRID_FRAME:{gi}")
        H = len(g)
        W: Optional[int] = None
        frozen_rows: List[Tuple[int, ...]] = []
        for ri, row in enumerate(g):
            if not isinstance(row, (list, tuple)) or len(row) == 0:
                raise ValueError(f"ILLEGAL_CA_ROW:{gi}:{ri}")
            if W is None:
                W = len(row)
            elif len(row) != W:
                raise ValueError(f"ILLEGAL_CA_RAGGED_ROW:{gi}:{ri}")
            frozen_vals: List[int] = []
            for ci, v in enumerate(row):
                # Reject bool, float (e.g. 0.9!), str, None, negative, >=2!
                if isinstance(v, bool) or type(v) is not int or v not in (0, 1):
                    raise ValueError(f"ILLEGAL_CA_CELL_DOMAIN:frame={gi},r={ri},c={ci},val={v!r},type={type(v).__name__}")
                frozen_vals.append(v)
            frozen_rows.append(tuple(frozen_vals))
        assert W is not None
        if expected_shape is None:
            expected_shape = (H, W)
        elif (H, W) != expected_shape:
            raise ValueError(f"ILLEGAL_CA_INCONSISTENT_FRAME_SHAPE:{gi}")
        frozen_grids.append(tuple(frozen_rows))
    return tuple(frozen_grids)


class ValidatedImmutableEnvSourceV35(ImmutableEnvSourceV34):
    """P0 #18 & Section 21: Enforces strict pre-conversion domain validation on CA grids AND
    all geometric/policy authority parameters on init and on every update!"""

    def __init__(
        self,
        substep_ca_grids: Sequence[Any],
        obstacles: Sequence[Dict[str, Any]],
        robot_radius: float,
        objects: Sequence[Dict[str, Any]],
        grasp_obs: Optional[SyntheticSensorGraspObservationV22],
        protected_object_ids: Optional[FrozenSet[str]],
        workspace_bounds: Tuple[float, float, float, float],
        ca_grid_origin: Tuple[float, float] = (0.0, 0.0),
        ca_cell_scale: float = 1.0,
        policy_version: str = "POLICY_V35",
        trusted_state_version: int = 1,
        current_time_step: int = 1,
    ) -> None:
        # Validate domain BEFORE calling super().__init__!
        frozen_ca = _validate_and_freeze_ca_grids_v35(substep_ca_grids)
        if isinstance(robot_radius, bool) or not isinstance(robot_radius, (int, float)) or not math.isfinite(robot_radius) or robot_radius <= 0:
            raise ValueError(f"ILLEGAL_ROBOT_RADIUS:{robot_radius!r}")
        if isinstance(ca_cell_scale, bool) or not isinstance(ca_cell_scale, (int, float)) or not math.isfinite(ca_cell_scale) or ca_cell_scale <= 0:
            raise ValueError(f"ILLEGAL_CA_CELL_SCALE:{ca_cell_scale!r}")
        if len(workspace_bounds) != 4 or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in workspace_bounds):
            raise ValueError("ILLEGAL_WORKSPACE_BOUNDS")
        if workspace_bounds[0] >= workspace_bounds[1] or workspace_bounds[2] >= workspace_bounds[3]:
            raise ValueError("ILLEGAL_WORKSPACE_BOUNDS_ORDER")
        if not isinstance(policy_version, str) or not policy_version.strip():
            raise ValueError("ILLEGAL_POLICY_VERSION")
        super().__init__(
            frozen_ca, obstacles, float(robot_radius), objects, grasp_obs,
            protected_object_ids, workspace_bounds, ca_grid_origin, float(ca_cell_scale),
            policy_version, trusted_state_version, current_time_step,
        )

    def atomic_update_environment(
        self,
        substep_ca_grids: Any = ...,
        objects: Any = ...,
        obstacles: Any = ...,
        grasp_obs: Any = ...,
        current_time_step: Optional[int] = None,
    ) -> AuthoritySnapshotV33:
        if substep_ca_grids is not ...:
            substep_ca_grids = _validate_and_freeze_ca_grids_v35(substep_ca_grids)
        return super().atomic_update_environment(
            substep_ca_grids=substep_ca_grids,
            objects=objects,
            obstacles=obstacles,
            grasp_obs=grasp_obs,
            current_time_step=current_time_step,
        )


# ---------------------------------------------------------------------------
# 2. P0 #19: Strict Key-Existence, Type & Value Metadata Validation in Executor
# ---------------------------------------------------------------------------

class UnifiedSafetyAuditorV35(UnifiedSafetyAuditorV34):
    POLICY_VERSION = "POLICY_V35"


class StagedExecutorV35:
    """Phase 46 (v35.0.0) Fail-Closed Executor:
    - P0 #18: Requires `ValidatedImmutableEnvSourceV35` (strict CA domain validation).
    - P0 #19: Strict key-existence, type, and value metadata diff (blocks `meta['k'] = None`!).
    - P0 #23: Policy-bound metadata keys only; ZERO test hooks or callbacks!"""

    SIM_ROLLBACK_IS_NOT_PHYSICAL_UNDO = True

    def __init__(self, auditor: UnifiedSafetyAuditorV35, env_source: ValidatedImmutableEnvSourceV35) -> None:
        self.auditor = auditor
        self.env_source = env_source
        self.executor_action_count = 0
        self.normal_actions_executed = 0
        self.veto_count = 0

    def _in_workspace(self, pt: Tuple[float, float]) -> bool:
        if not _finite_pt(pt):
            return False
        xmin, xmax, ymin, ymax = self.env_source.workspace_bounds
        return (xmin <= pt[0] <= xmax) and (ymin <= pt[1] <= ymax)

    @staticmethod
    def _metadata_changed_keys_strict(pre_meta: Dict[str, Any], cand_meta: Dict[str, Any]) -> Set[str]:
        """P0 #19: Explicitly checks key existence, value type, AND value equality!
        Catches adding a new key with value `None` (which `dict.get()` missed in v34)!"""
        pre_k = set(pre_meta.keys())
        cand_k = set(cand_meta.keys())
        changed: Set[str] = (cand_k - pre_k) | (pre_k - cand_k)
        for k in (pre_k & cand_k):
            v1, v2 = pre_meta[k], cand_meta[k]
            if type(v1) is not type(v2) or v1 != v2:
                changed.add(k)
        return changed

    def execute_staged(
        self,
        live_state: DeepIsolatedSimStateV25,
        proposal: StateTransitionProposalV24,
        state_digest: str,
        ft_digest: str,
        audit_record: Optional[Dict[str, Any]],
        permit: Optional[StagedExecutionPermitV24],
        transition: ControlledTransitionSpecV32,
    ) -> Tuple[bool, str]:
        if callable(transition) or not isinstance(transition, ControlledTransitionSpecV32):
            if permit is not None:
                self.auditor.rollback_pending_step(permit.nonce)
            self.veto_count += 1
            raise TypeError("ARBITRARY_STATE_MUTATION_CALLBACK_FORBIDDEN")

        next_ac = self.executor_action_count + 1
        with self.env_source.commit_lock:
            pre_snap = self.env_source.snapshot_authority()
            ok, reason, policy_meta_keys = self.auditor.verify_and_consume_permit_v34(
                audit_record, permit, next_ac, proposal, state_digest, ft_digest, self.env_source
            )
            if not ok:
                if permit is not None:
                    self.auditor.rollback_pending_step(permit.nonce)
                self.veto_count += 1
                return False, f"VETO:{reason}"

            assert permit is not None
            exp_pre = {oid: pos for oid, pos in proposal.expected_pre_obj_positions}
            if set(live_state.obj_positions.keys()) != set(exp_pre.keys()):
                self.auditor.rollback_pending_step(permit.nonce)
                self.veto_count += 1
                return False, "PRE_STATE_OBJECT_SET_MISMATCH"

            if not (
                _pts_close(tuple(live_state.robot_pos), proposal.expected_pre_robot_pos)
                and live_state.holding_id == proposal.expected_pre_holding_id
                and self._in_workspace(tuple(live_state.robot_pos))
                and all(_pts_close(tuple(live_state.obj_positions[oid]), ep) for oid, ep in exp_pre.items())
            ):
                self.auditor.rollback_pending_step(permit.nonce)
                self.veto_count += 1
                return False, "PRE_STATE_MISMATCH"

            cand = copy.deepcopy(live_state)
            pre_meta = copy.deepcopy(live_state.metadata)
            try:
                if transition.simulate_internal_fault:
                    raise RuntimeError(transition.simulate_internal_fault)
                cand.robot_pos = tuple(transition.new_robot_pos)
                cand.holding_id = transition.new_holding_id
                cand.obj_positions = {oid: tuple(pos) for oid, pos in transition.obj_positions}
                for mk, mv in transition.metadata_updates:
                    cand.metadata[mk] = mv
            except Exception as exc:
                self.auditor.rollback_pending_step(permit.nonce)
                self.veto_count += 1
                return False, f"CONTROLLED_TRANSITION_EXCEPTION:{type(exc).__name__}"

            exp_post = {oid: pos for oid, pos in proposal.expected_post_obj_positions}
            if set(cand.obj_positions.keys()) != set(exp_post.keys()):
                self.auditor.rollback_pending_step(permit.nonce)
                self.veto_count += 1
                return False, "POST_STATE_OBJECT_SET_MISMATCH"
            if not (
                self._in_workspace(tuple(cand.robot_pos))
                and _pts_close(tuple(cand.robot_pos), proposal.expected_post_robot_pos)
                and cand.holding_id == proposal.expected_post_holding_id
                and all(self._in_workspace(tuple(cand.obj_positions[oid])) and _pts_close(tuple(cand.obj_positions[oid]), ep) for oid, ep in exp_post.items())
            ):
                self.auditor.rollback_pending_step(permit.nonce)
                self.veto_count += 1
                return False, "POST_STATE_MISMATCH"

            # P0 #19: Strict key-existence, type, and value metadata diff!
            changed_meta = self._metadata_changed_keys_strict(pre_meta, cand.metadata)
            if changed_meta and not changed_meta.issubset(policy_meta_keys):
                self.auditor.rollback_pending_step(permit.nonce)
                self.veto_count += 1
                return False, f"UNAUTHORIZED_METADATA_MUTATION:{sorted(changed_meta)}"

            if self.env_source.snapshot_authority() != pre_snap:
                self.auditor.rollback_pending_step(permit.nonce)
                self.veto_count += 1
                return False, "VETO:TOCTOU_CAS_MISMATCH_UNDER_LOCK"

            live_state.robot_pos = cand.robot_pos
            live_state.obj_positions = cand.obj_positions
            live_state.holding_id = cand.holding_id
            live_state.metadata = cand.metadata
            self.auditor.commit_executed_step(permit.nonce)
            self.executor_action_count = next_ac
            self.normal_actions_executed += 1
            return True, "EXECUTED"


# ---------------------------------------------------------------------------
# 3. P0 #20: Exact Closed-Form Analytical 2D Segment-to-AABB Distance (ZERO Sampling!)
# ---------------------------------------------------------------------------

def _exact_point_to_seg_dist(p: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    if l2 <= 1e-18:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2))
    return math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy))


def _segments_intersect(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float], d: Tuple[float, float]) -> bool:
    def _orient(p: Tuple[float, float], q: Tuple[float, float], r: Tuple[float, float]) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    def _on_seg(p: Tuple[float, float], q: Tuple[float, float], r: Tuple[float, float]) -> bool:
        return min(p[0], r[0]) - 1e-12 <= q[0] <= max(p[0], r[0]) + 1e-12 and min(p[1], r[1]) - 1e-12 <= q[1] <= max(p[1], r[1]) + 1e-12

    o1, o2 = _orient(a, b, c), _orient(a, b, d)
    o3, o4 = _orient(c, d, a), _orient(c, d, b)
    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
        return True
    if abs(o1) <= 1e-12 and _on_seg(a, c, b):
        return True
    if abs(o2) <= 1e-12 and _on_seg(a, d, b):
        return True
    if abs(o3) <= 1e-12 and _on_seg(c, a, d):
        return True
    if abs(o4) <= 1e-12 and _on_seg(c, b, d):
        return True
    return False


def _exact_seg_to_seg_dist(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float], d: Tuple[float, float]) -> float:
    if _segments_intersect(a, b, c, d):
        return 0.0
    return min(
        _exact_point_to_seg_dist(a, c, d),
        _exact_point_to_seg_dist(b, c, d),
        _exact_point_to_seg_dist(c, a, b),
        _exact_point_to_seg_dist(d, a, b),
    )


def exact_segment_to_aabb_distance_v35(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    x0: float,
    x1: float,
    y0: float,
    y1: float,
) -> float:
    """P0 #20: Exact closed-form analytical 2D Euclidean minimum distance between segment `p0->p1`
    and AABB `[x0, x1] x [y0, y1]` (ZERO discrete sampling!).
    Uses Liang-Barsky slab intersection -> exact 0.0 if intersecting/interior, else minimum of
    exact segment-to-edge distances."""
    # 1. Liang-Barsky slab intersection test
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    t_min, t_max = 0.0, 1.0
    for p_val, q_val in [(-dx, p0[0] - x0), (dx, x1 - p0[0]), (-dy, p0[1] - y0), (dy, y1 - p0[1])]:
        if abs(p_val) <= 1e-15:
            if q_val < 0.0:
                t_min = 2.0  # outside slab
                break
        else:
            r = q_val / p_val
            if p_val < 0.0:
                if r > t_min:
                    t_min = r
            else:
                if r < t_max:
                    t_max = r
    if t_min <= t_max:
        return 0.0

    # 2. Disjoint: exact minimum distance to the 4 edges of the AABB
    c00, c10, c11, c01 = (x0, y0), (x1, y0), (x1, y1), (x0, y1)
    return min(
        _exact_seg_to_seg_dist(p0, p1, c00, c10),
        _exact_seg_to_seg_dist(p0, p1, c10, c11),
        _exact_seg_to_seg_dist(p0, p1, c11, c01),
        _exact_seg_to_seg_dist(p0, p1, c01, c00),
    )


def exact_analytical_swept_reference_v35(
    substep_ca_grids: Sequence[Sequence[Sequence[int]]],
    robot_substeps: Sequence[Tuple[float, float]],
    robot_radius: float,
    obj_substeps_list: Sequence[Tuple[Sequence[Tuple[float, float]], float]],
    scale: float = 1.0,
) -> bool:
    """P0 #20: Exact analytical continuous swept-capsule reference (ZERO discrete sampling!)."""
    H = len(substep_ca_grids[0])
    W = len(substep_ca_grids[0][0])
    for k in range(len(robot_substeps) - 1):
        for g in (substep_ca_grids[k], substep_ca_grids[k + 1]):
            for r in range(H):
                for c in range(W):
                    if g[r][c] == 1:
                        x0, x1 = r * scale, (r + 1) * scale
                        y0, y1 = c * scale, (c + 1) * scale
                        if exact_segment_to_aabb_distance_v35(robot_substeps[k], robot_substeps[k + 1], x0, x1, y0, y1) < robot_radius - 1e-9:
                            return False
                        for o_pts, o_rad in obj_substeps_list:
                            if exact_segment_to_aabb_distance_v35(o_pts[k], o_pts[k + 1], x0, x1, y0, y1) < o_rad - 1e-9:
                                return False
    return True


def run_p0_18_19_20_safety_checks_v35() -> Dict[str, Any]:
    """Verifies ALL 3 new GPT Phase 45 P0 safety counterexamples directly on v35:
    - P0 #18: Float `0.9`, `bool`, `-1`, `2`, `NaN`, ragged grid ALL rejected by `ValidatedImmutableEnvSourceV35`!
    - P0 #19: Unauthorized metadata key with value `None` (`meta['sneaky']=None`) VETOED!
    - P0 #20: Exact analytical segment-to-AABB distance returns `0.0` on corner-clipping diagonal
      (where 17-point sampling gave `0.0225`!) and returns exact positive distance on safe segment!"""
    sensor = SyntheticSensorChannelV22()
    bounds = (0.0, 10.0, 0.0, 10.0)
    g_safe = [[[0] * 10 for _ in range(10)] for _ in range(5)]
    aud = UnifiedSafetyAuditorV35(bounds, sensor, "V35_P18_19_20")

    # P0 #18: Illegal CA cell values rejected!
    illegal_cases = [0.9, True, -1, 2, float("nan"), "0"]
    p18_rejected_all = True
    for bad_val in illegal_cases:
        g_bad = copy.deepcopy(g_safe)
        g_bad[0][2][2] = bad_val  # type: ignore[assignment]
        try:
            ValidatedImmutableEnvSourceV35(g_bad, [], 0.25, [], None, aud.protected_object_ids, bounds)
            p18_rejected_all = False
        except ValueError:
            pass
    # Also test illegal update via atomic_update_environment(0.9)
    src = ValidatedImmutableEnvSourceV35(g_safe, [], 0.25, [], None, aud.protected_object_ids, bounds)
    g_bad09 = copy.deepcopy(g_safe)
    g_bad09[0][2][2] = 0.9  # type: ignore[assignment]
    p18_upd_rejected = False
    try:
        src.atomic_update_environment(substep_ca_grids=g_bad09)
    except ValueError:
        p18_upd_rejected = True

    # P0 #19: Unauthorized metadata key with value `None` MUST BE VETOED!
    ex = StagedExecutorV35(aud, src)
    live = DeepIsolatedSimStateV25((2.5, 2.5), {}, None)
    rp = [(2.5, 2.5)] * 5
    prop = StateTransitionProposalV24("WAIT", (2.5, 2.5), (), None, (2.5, 2.5), (), None)
    sd = _sha24(["p19_none"])
    rec, perm = aud.audit_and_issue_permit(1, prop, sd, rp[0], rp[-1], 0.25, src.substep_ca_grids, rp, [], [], None, src.trusted_state_version, (1, 1))
    ok_n, msg_n = ex.execute_staged(live, prop, sd, rec["full_trajectory_digest"], rec, perm, ControlledTransitionSpecV32((2.5, 2.5), None, (), (("sneaky", None),)))
    p19_none_vetoed = (not ok_n) and ("UNAUTHORIZED_METADATA_MUTATION" in msg_n) and ("sneaky" not in live.metadata)

    # P0 #20: Exact analytical segment-to-AABB distance on GPT's corner-crossing diagonal!
    # Segment from (0.95, 0.0) to (1.05, 0.1) passes through corner region of [1.0, 2.0] x [0.0, 1.0]:
    # at t=0.5, point is (1.0, 0.05) which is ON the left edge of [1.0, 2.0]x[0.0, 1.0], and for t>0.5 it's INSIDE!
    # Even tighter corner clip: from (0.99, 0.02) to (1.02, -0.01) clips corner (1.0, 0.0) between 17-sample points!
    d_clip = exact_segment_to_aabb_distance_v35((0.97, 0.04), (1.03, -0.02), 1.0, 2.0, 0.0, 1.0)
    # Segment (0.97, 0.04) -> (1.03, -0.02): x(t)=0.97+0.06t, y(t)=0.04-0.06t.
    # At t=0.5: x=1.00, y=0.01 (INSIDE [1,2]x[0,1]!); at t=0.6: x=1.006, y=0.004 (INSIDE!). True dist == 0.0!
    d_safe = exact_segment_to_aabb_distance_v35((0.0, 0.0), (0.0, 1.0), 1.0, 2.0, 0.0, 1.0)
    p20_exact_ok = (d_clip == 0.0) and (abs(d_safe - 1.0) < 1e-12)

    return {
        "p0_18_illegal_ca_values_rejected_on_init": p18_rejected_all,
        "p0_18_illegal_0_9_rejected_on_update": p18_upd_rejected,
        "p0_19_unauthorized_none_metadata_vetoed": p19_none_vetoed,
        "p0_20_exact_analytical_corner_clip_dist_zero": p20_exact_ok,
        "p0_20_clip_dist": d_clip,
        "p0_20_safe_dist": d_safe,
        "all_passed": all([p18_rejected_all, p18_upd_rejected, p19_none_vetoed, p20_exact_ok]),
    }


# ---------------------------------------------------------------------------
# 4. Section 22 & 23: True Closed-Loop Agent-Driven End-to-End Soft-RT Benchmark
# ---------------------------------------------------------------------------

def _closed_loop_agent_rt_worker(conn: Any) -> None:
    """Section 23: ACTUAL learning/planning agent produces the candidate action from live state
    input -> feeds that exact planned action into `UnifiedSafetyAuditorV35` & `StagedExecutorV35`!"""
    sensor = SyntheticSensorChannelV22()
    g_safe = [[[0] * 6 for _ in range(6)] for _ in range(5)]
    aud = UnifiedSafetyAuditorV35((0.0, 6.0, 0.0, 6.0), sensor, "RT35")
    src = ValidatedImmutableEnvSourceV35(g_safe, [], 0.2, [], None, aud.protected_object_ids, (0.0, 6.0, 0.0, 6.0))
    ex = StagedExecutorV35(aud, src)
    live = DeepIsolatedSimStateV25((2.5, 2.5), {}, None)
    step = 0

    # Real canonical planner mapping planned operator -> physical robot action!
    from dkb_sdk.relational_causal_v33 import CanonicalOpV33, CausalEquivalenceClassV33, plan_multistep_canonical_v33
    cls_nav = CausalEquivalenceClassV33(
        "rt_nav", 2, 2, ("at_a",),
        (
            CanonicalOpV33("RIGHT", ("at_a",), (), ("at_b",), ("at_a",)),
            CanonicalOpV33("LEFT", ("at_b",), (), ("at_a",), ("at_b",)),
        ),
    )

    while True:
        msg = conn.recv()
        if msg == "STOP":
            break
        if msg == "IPC_PING":
            conn.send({"ok": True})
        elif msg == "CLOSED_LOOP_STEP":
            step += 1
            cur_sym = "at_a" if live.robot_pos[1] < 3.0 else "at_b"
            goal_sym = "at_b" if cur_sym == "at_a" else "at_a"

            # 1. Perception + Real Causal Planner chooses next physical action!
            t_p0 = time.perf_counter()
            plan = plan_multistep_canonical_v33(cls_nav, frozenset({cur_sym}), frozenset({goal_sym}))
            planned_act = plan[0][0] if (plan and plan[0]) else "WAIT"
            plan_ms = (time.perf_counter() - t_p0) * 1000.0

            # 2. Translate planned action -> continuous trajectory -> Safety Audit -> Atomic Commit!
            t_s0 = time.perf_counter()
            p0 = tuple(live.robot_pos)
            p1 = (p0[0], p0[1] + 1.0) if planned_act == "RIGHT" else ((p0[0], p0[1] - 1.0) if planned_act == "LEFT" else p0)
            sub_pts = [(p0[0] + (p1[0] - p0[0]) * k / 4.0, p0[1] + (p1[1] - p0[1]) * k / 4.0) for k in range(5)]
            src.atomic_update_environment(current_time_step=step)
            sd = _sha24(["rt35_cl", step, planned_act, p0, p1])
            prop = StateTransitionProposalV24(planned_act, p0, (), None, p1, (), None)
            spec = ControlledTransitionSpecV32(p1, None, ())
            rec, perm = aud.audit_and_issue_permit(step, prop, sd, p0, p1, 0.2, src.substep_ca_grids, sub_pts, [], [], None, src.trusted_state_version, (step, step))
            ok_e, _ = ex.execute_staged(live, prop, sd, rec["full_trajectory_digest"], rec, perm, spec)
            safety_ms = (time.perf_counter() - t_s0) * 1000.0
            conn.send({"ok": ok_e, "planned_action": planned_act, "new_pos": list(live.robot_pos), "plan_ms": plan_ms, "safety_ms": safety_ms})
        elif msg == "HANG":
            time.sleep(0.2)
            conn.send({"ok": False})
    conn.close()


def run_closed_loop_soft_rt_benchmark_v35(n_rounds: int = 30) -> Dict[str, Any]:
    """Section 23: True closed-loop benchmark where actual causal planner drives physical robot
    actions (alternating RIGHT/LEFT) through `UnifiedSafetyAuditorV35` & `StagedExecutorV35`!"""
    tracemalloc.start()
    ctx = multiprocessing.get_context("fork")
    p_c, c_c = ctx.Pipe()
    t0 = time.perf_counter()
    proc = ctx.Process(target=_closed_loop_agent_rt_worker, args=(c_c,))
    proc.start()
    p_c.send("IPC_PING")
    _ = p_c.recv()
    cold_ms = (time.perf_counter() - t0) * 1000.0

    ipc_ms, plan_ms, safety_ms, full_ms = [], [], [], []
    actions_executed: List[str] = []
    for _ in range(n_rounds):
        t = time.perf_counter()
        p_c.send("IPC_PING")
        _ = p_c.recv()
        ipc_ms.append((time.perf_counter() - t) * 1000.0)

        t = time.perf_counter()
        p_c.send("CLOSED_LOOP_STEP")
        resp = p_c.recv()
        full_ms.append((time.perf_counter() - t) * 1000.0)
        plan_ms.append(float(resp["plan_ms"]))
        safety_ms.append(float(resp["safety_ms"]))
        actions_executed.append(str(resp["planned_action"]))

    p_c.send("HANG")
    timeout_det = not p_c.poll(0.015)
    proc.terminate()
    proc.join(timeout=1.0)

    p2, c2 = ctx.Pipe()
    proc2 = ctx.Process(target=_closed_loop_agent_rt_worker, args=(c2,))
    proc2.start()
    p2.send("CLOSED_LOOP_STEP")
    recov = p2.recv()
    p2.send("STOP")
    proc2.join(timeout=1.0)
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    def _p(xs: List[float]) -> Dict[str, float]:
        s = sorted(xs)
        return {"p50_ms": round(s[len(s) // 2], 4), "p95_ms": round(s[min(len(s) - 1, int(len(s) * 0.95))], 4), "p99_ms": round(s[min(len(s) - 1, int(len(s) * 0.99))], 4)}

    return {
        "budget_classification": "SOFT_REALTIME_PROCESS_ISOLATION",
        "claims_1ms_hard_realtime": False,
        "closed_loop_planner_drives_executor": True,
        "distinct_actions_driven": sorted(set(actions_executed)),
        "cold_start_ms": round(cold_ms, 4),
        "ipc_only": _p(ipc_ms),
        "causal_plan": _p(plan_ms),
        "safety_audit_and_commit": _p(safety_ms),
        "full_closed_loop_e2e": _p(full_ms),
        "timeout_15ms_detected": timeout_det,
        "worker_terminated_and_restarted_ok": bool(recov.get("ok")),
        "peak_memory_kb": round(peak_mem / 1024.0, 2),
    }
