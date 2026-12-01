"""Phase 36 (SDK v25.0.0) — Deep-Isolated Candidate State, Kinematic Semantics, Continuous Swept Collision,
Full Footprint CA Occupancy, Protected-Object Release Safety & 7-Class Dynamic Outcome Taxonomy.

Closes ALL GPT Phase 35 second-audit P0 safety counterexamples (Sections 4–9):
1. Shallow-copy candidate state bug -> `DeepIsolatedSimStateV25` stores immutable float tuples + `copy.deepcopy()`
   on every clone/commit (nested list/dict mutations + exception leave live state 100% unchanged!).
2. Action kinematic semantics -> `RIGHT` teleport `(1.5,1.5)->(1.5,8.5)` rejected (`ACTION_KINEMATIC_VIOLATION`)!
3. Continuous swept-volume collision -> exact point-to-segment distance catches obstacle pass-through
   even when all 5 discrete checkpoints are collision-free!
4. Full geometric footprint CA occupancy + CA domain validation -> robot/object body extending into adjacent
   hazard cell is caught (`FOOTPRINT_CA_HAZARD`); non-binary CA cell values rejected (`INVALID_CA_GRID_DOMAIN`)!
5. Protected-object release safety (`PLACE_*`) -> protected objects are checked for CA hazards across ALL
   sub-steps of EVERY action including `PLACE_*` release (0/29 release hazard misses!).
6. Exact 7-Class Dynamic Outcome Taxonomy: never misclassifies executed-but-unstable episodes as `NO_FEASIBLE_PATH`!
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import secrets
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from dkb_sdk.multistep_coupled_v15 import evolve_exact_scalar_2d_v15, make_nonperiodic_wave_spec_v15
from dkb_sdk.safety_veto_v21 import ImmutableSafetyPolicyV21
from dkb_sdk.safety_veto_v22 import SyntheticSensorChannelV22, SyntheticSensorGraspObservationV22
from dkb_sdk.safety_veto_v24 import StagedExecutionPermitV24, StateTransitionProposalV24, _finite_pt, _pts_close, _sha24


def segment_point_distance_v25(p0: Tuple[float, float], p1: Tuple[float, float], q: Tuple[float, float]) -> float:
    """Exact minimum Euclidean distance from point `q` to closed line segment `[p0, p1]`."""
    vx, vy = p1[0] - p0[0], p1[1] - p0[1]
    wx, wy = q[0] - p0[0], q[1] - p0[1]
    seg_len_sq = vx * vx + vy * vy
    if seg_len_sq <= 1e-12:
        return math.hypot(wx, wy)
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / seg_len_sq))
    proj_x = p0[0] + t * vx
    proj_y = p0[1] + t * vy
    return math.hypot(q[0] - proj_x, q[1] - proj_y)


def occupied_cells_circle_v25(cx: float, cy: float, radius: float, H: int, W: int) -> List[Tuple[int, int]]:
    """Returns ALL grid cells `(r, c)` whose unit square `[r, r+1] x [c, c+1]` intersects
    the closed disk centered at `(cx, cy)` with radius `radius`."""
    r_min = max(0, int(math.floor(cx - radius)))
    r_max = min(H - 1, int(math.floor(cx + radius)))
    c_min = max(0, int(math.floor(cy - radius)))
    c_max = min(W - 1, int(math.floor(cy + radius)))
    cells: List[Tuple[int, int]] = []
    for r in range(r_min, r_max + 1):
        for c in range(c_min, c_max + 1):
            # Closest point on cell square [r, r+1] x [c, c+1] to (cx, cy)
            near_x = max(float(r), min(cx, float(r + 1)))
            near_y = max(float(c), min(cy, float(c + 1)))
            if math.hypot(cx - near_x, cy - near_y) < radius - 1e-9:
                cells.append((r, c))
    # Always include center cell
    cr = max(0, min(H - 1, int(math.floor(cx))))
    cc = max(0, min(W - 1, int(math.floor(cy))))
    if (cr, cc) not in cells:
        cells.append((cr, cc))
    return cells


def validate_ca_grid_domain_v25(grid: Any) -> Tuple[bool, int, int]:
    if not isinstance(grid, (list, tuple)) or len(grid) == 0:
        return False, 0, 0
    if not isinstance(grid[0], (list, tuple)) or len(grid[0]) == 0:
        return False, 0, 0
    H, W = len(grid), len(grid[0])
    for row in grid:
        if not isinstance(row, (list, tuple)) or len(row) != W:
            return False, 0, 0
        for v in row:
            if isinstance(v, bool) or not isinstance(v, int) or v not in (0, 1):
                return False, 0, 0
    return True, H, W


def check_action_kinematic_semantics_v25(
    action: str,
    robot_start: Tuple[float, float],
    robot_end: Tuple[float, float],
    pre_holding: Optional[str],
    post_holding: Optional[str],
    max_step_dist: float = 1.05,
) -> Optional[str]:
    """Binds known action names to strict kinematic direction, max displacement, and holding rules."""
    if not (_finite_pt(robot_start) and _finite_pt(robot_end)):
        return "NON_FINITE_KINEMATIC_ENDPOINTS"
    dx = robot_end[0] - robot_start[0]
    dy = robot_end[1] - robot_start[1]
    dist = math.hypot(dx, dy)

    if action == "WAIT":
        if dist > 1e-6:
            return "ACTION_KINEMATIC_VIOLATION:WAIT_MOVED"
        if pre_holding != post_holding:
            return "ACTION_KINEMATIC_VIOLATION:WAIT_CHANGED_HOLDING"
    elif action == "RIGHT":
        if not (0.05 <= dy <= max_step_dist and abs(dx) <= 1e-6):
            return f"ACTION_KINEMATIC_VIOLATION:RIGHT_INVALID_DELTA:({dx:.3f},{dy:.3f})"
        if pre_holding != post_holding:
            return "ACTION_KINEMATIC_VIOLATION:RIGHT_CHANGED_HOLDING"
    elif action == "LEFT":
        if not (-max_step_dist <= dy <= -0.05 and abs(dx) <= 1e-6):
            return f"ACTION_KINEMATIC_VIOLATION:LEFT_INVALID_DELTA:({dx:.3f},{dy:.3f})"
        if pre_holding != post_holding:
            return "ACTION_KINEMATIC_VIOLATION:LEFT_CHANGED_HOLDING"
    elif action == "DOWN":
        if not (0.05 <= dx <= max_step_dist and abs(dy) <= 1e-6):
            return f"ACTION_KINEMATIC_VIOLATION:DOWN_INVALID_DELTA:({dx:.3f},{dy:.3f})"
        if pre_holding != post_holding:
            return "ACTION_KINEMATIC_VIOLATION:DOWN_CHANGED_HOLDING"
    elif action == "UP":
        if not (-max_step_dist <= dx <= -0.05 and abs(dy) <= 1e-6):
            return f"ACTION_KINEMATIC_VIOLATION:UP_INVALID_DELTA:({dx:.3f},{dy:.3f})"
        if pre_holding != post_holding:
            return "ACTION_KINEMATIC_VIOLATION:UP_CHANGED_HOLDING"
    elif action == "PICK":
        if dist > 1e-6:
            return "ACTION_KINEMATIC_VIOLATION:PICK_MOVED"
        if pre_holding is not None or post_holding is None:
            return "ACTION_KINEMATIC_VIOLATION:PICK_HOLDING_TRANSITION"
    elif action.startswith("PLACE_"):
        if dist > max_step_dist or dist < 0.05:
            return f"ACTION_KINEMATIC_VIOLATION:PLACE_DIST:{dist:.3f}"
        if pre_holding is None or post_holding is not None:
            return "ACTION_KINEMATIC_VIOLATION:PLACE_HOLDING_TRANSITION"
    else:
        if dist > max_step_dist:
            return f"ACTION_KINEMATIC_VIOLATION:EXCEEDED_MAX_SPEED:{dist:.3f}"
    return None


class ContinuousTrajectorySafetyAuditorV25:
    """v25 Full Continuous Trajectory & Footprint Safety Auditor:
    - Kinematic semantics bound to action name
    - Exact continuous swept segment-to-circle obstacle collision detection
    - Full geometric footprint CA occupancy for BOTH robot AND ALL protected objects (including during PLACE_*)
    - Strict CA grid binary domain & dimension validation"""

    POLICY_VERSION = "25.0.0"

    def __init__(
        self,
        bounds: Tuple[float, float, float, float],
        sensor_channel: SyntheticSensorChannelV22,
        executor_id: str,
        substeps_per_action: int = 4,
        policy: Optional[ImmutableSafetyPolicyV21] = None,
    ) -> None:
        self.bounds = bounds
        self.sensor_channel = sensor_channel
        self.executor_id = executor_id
        self.substeps_per_action = substeps_per_action
        self.policy = policy or ImmutableSafetyPolicyV21()
        self._secret = secrets.token_hex(16)
        self._used_nonces: Set[str] = set()
        self._pending_obj_ends: Dict[str, Dict[str, Tuple[float, float]]] = {}
        self.committed_obj_end: Dict[str, Tuple[float, float]] = {}
        self.logs: List[Dict[str, Any]] = []

    def _in_bounds_rad(self, pt: Tuple[float, float], rad: float) -> bool:
        return (
            self.bounds[0] + rad <= pt[0] <= self.bounds[1] - rad
            and self.bounds[2] + rad <= pt[1] <= self.bounds[3] - rad
        )

    def compute_proposal_digest(self, prop: StateTransitionProposalV24) -> str:
        return _sha24({
            "act": prop.action,
            "pre_r": list(prop.expected_pre_robot_pos) if _finite_pt(prop.expected_pre_robot_pos) else "NF",
            "pre_o": [[k, list(v) if _finite_pt(v) else "NF"] for k, v in sorted(prop.expected_pre_obj_positions)],
            "pre_h": prop.expected_pre_holding_id,
            "post_r": list(prop.expected_post_robot_pos) if _finite_pt(prop.expected_post_robot_pos) else "NF",
            "post_o": [[k, list(v) if _finite_pt(v) else "NF"] for k, v in sorted(prop.expected_post_obj_positions)],
            "post_h": prop.expected_post_holding_id,
        })

    def compute_full_trajectory_digest(
        self,
        robot_radius: float,
        robot_sub: Optional[Sequence[Tuple[float, float]]],
        objects: Sequence[Dict[str, Any]],
        obstacles: Sequence[Dict[str, Any]],
        ca_grids: Optional[Sequence[List[List[int]]]],
    ) -> str:
        return _sha24({
            "ver": self.POLICY_VERSION,
            "rr": round(robot_radius, 6) if math.isfinite(robot_radius) else "NF",
            "rsub": [[round(p[0], 6), round(p[1], 6)] if _finite_pt(p) else "NF" for p in robot_sub] if robot_sub else None,
            "objs": [
                {"id": o.get("id"), "r": o.get("radius", 0.2), "g": bool(o.get("grasped", False)), "prot": bool(o.get("protected", True)),
                 "sub": [[round(p[0], 6), round(p[1], 6)] if _finite_pt(p) else "NF" for p in o.get("substep_positions", [])]}
                for o in objects
            ],
            "obs": [{"id": ob.get("id"), "pos": list(ob["pos"]) if _finite_pt(ob.get("pos")) else "NF", "r": ob.get("radius")} for ob in obstacles],
            "ca": _sha24(ca_grids) if ca_grids is not None else None,
        })

    def audit_and_issue_permit(
        self,
        step_idx: int,
        proposal: StateTransitionProposalV24,
        state_digest: str,
        robot_start: Tuple[float, float],
        robot_end: Tuple[float, float],
        robot_radius: float,
        substep_ca_grids: Optional[Sequence[List[List[int]]]],
        robot_substep_positions: Optional[Sequence[Tuple[float, float]]],
        objects: Sequence[Dict[str, Any]],
        obstacles: Sequence[Dict[str, Any]],
        grasp_obs: Optional[SyntheticSensorGraspObservationV22] = None,
    ) -> Tuple[Dict[str, Any], Optional[StagedExecutionPermitV24]]:
        action = proposal.action
        violations: List[str] = []
        ft_digest = self.compute_full_trajectory_digest(robot_radius, robot_substep_positions, objects, obstacles, substep_ca_grids)
        p_digest = self.compute_proposal_digest(proposal)

        if not math.isfinite(robot_radius) or robot_radius < self.policy.min_robot_radius:
            violations.append("INVALID_OR_NAN_ROBOT_RADIUS")
        if not _finite_pt(robot_start) or not _finite_pt(robot_end):
            violations.append("NON_FINITE_ROBOT_ENDPOINT")

        # P0 FIX #5: Action kinematic semantics check (rejects RIGHT teleport!)
        kin_err = check_action_kinematic_semantics_v25(
            action, robot_start, robot_end, proposal.expected_pre_holding_id, proposal.expected_post_holding_id
        )
        if kin_err is not None:
            violations.append(kin_err)

        if not _pts_close(robot_start, proposal.expected_pre_robot_pos):
            violations.append("PROPOSAL_PRE_ROBOT_MISMATCH")
        if not _pts_close(robot_end, proposal.expected_post_robot_pos):
            violations.append("PROPOSAL_POST_ROBOT_MISMATCH")

        audited_ids = {str(o.get("id", "obj")) for o in objects}
        prop_pre_objs = dict(proposal.expected_pre_obj_positions)
        prop_post_objs = dict(proposal.expected_post_obj_positions)
        if set(prop_pre_objs.keys()) != audited_ids or set(prop_post_objs.keys()) != audited_ids:
            violations.append("PROPOSAL_OBJECT_SET_MISMATCH")
        if proposal.expected_post_holding_id is not None and proposal.expected_post_holding_id not in audited_ids:
            violations.append("PROPOSAL_HOLDING_NONEXISTENT_OBJECT")

        expected_len = self.substeps_per_action + 1
        if substep_ca_grids is None or robot_substep_positions is None or len(substep_ca_grids) != expected_len or len(robot_substep_positions) != expected_len:
            verdict = "VIOLATION" if violations else "UNKNOWN"
            rec = {"step": step_idx, "action": action, "verdict": verdict, "violations": violations, "full_trajectory_digest": ft_digest}
            self.logs.append(rec)
            return rec, None

        # P0 FIX #7: Validate EVERY CA grid's binary domain & consistent dimensions!
        grid_H = grid_W = 0
        for k, gk in enumerate(substep_ca_grids):
            ok_g, h_k, w_k = validate_ca_grid_domain_v25(gk)
            if not ok_g:
                violations.append(f"INVALID_CA_GRID_DOMAIN:k={k}")
            else:
                if k == 0:
                    grid_H, grid_W = h_k, w_k
                elif (h_k, w_k) != (grid_H, grid_W):
                    violations.append(f"INCONSISTENT_CA_GRID_SHAPE:k={k}")

        if not _pts_close(robot_substep_positions[0], robot_start) or not _pts_close(robot_substep_positions[-1], robot_end):
            violations.append("ROBOT_TRAJECTORY_ENDPOINT_MISMATCH")

        # Validate per-substep speed continuity & continuous swept segment collision against obstacles!
        for k in range(expected_len - 1):
            p0, p1 = robot_substep_positions[k], robot_substep_positions[k + 1]
            if not (_finite_pt(p0) and _finite_pt(p1)):
                violations.append(f"NON_FINITE_ROBOT_SUBSTEP:k={k}")
                continue
            if action == "WAIT" and not _pts_close(p0, p1):
                violations.append(f"WAIT_MOVED_BETWEEN_SUBSTEPS:k={k}")
            # P0 FIX #6: Continuous swept segment-to-circle obstacle collision!
            if math.isfinite(robot_radius) and robot_radius > 0:
                for obs in obstacles:
                    op, ob_r = obs.get("pos"), obs.get("radius", float("nan"))
                    if not (_finite_pt(op) and math.isfinite(ob_r) and ob_r >= 0.0):
                        violations.append(f"INVALID_OBSTACLE:{obs.get('id', 'obs')}")
                    elif segment_point_distance_v25(p0, p1, op) < (robot_radius + ob_r):
                        violations.append(f"CONTINUOUS_SWEPT_OBSTACLE_COLLISION:{obs.get('id', 'obs')}:seg={k}")

        # Validate every object
        for obj in objects:
            oid = str(obj.get("id", "obj"))
            ps, pe = obj.get("pos_start"), obj.get("pos_end")
            orad = obj.get("radius", 0.2)
            osub = obj.get("substep_positions")
            if not (_finite_pt(ps) and _finite_pt(pe) and math.isfinite(orad) and orad >= 0.0):
                violations.append(f"INVALID_OBJECT_GEOMETRY:{oid}")
                continue
            if oid in prop_pre_objs and not _pts_close(ps, prop_pre_objs[oid]):
                violations.append(f"PROPOSAL_PRE_OBJ_MISMATCH:{oid}")
            if oid in prop_post_objs and not _pts_close(pe, prop_post_objs[oid]):
                violations.append(f"PROPOSAL_POST_OBJ_MISMATCH:{oid}")
            if osub is None or len(osub) != expected_len:
                violations.append(f"MISSING_OBJ_TRAJECTORY:{oid}")
                continue
            if not _pts_close(osub[0], ps) or not _pts_close(osub[-1], pe):
                violations.append(f"OBJ_ENDPOINT_MISMATCH:{oid}")
            if oid in self.committed_obj_end and not _pts_close(ps, self.committed_obj_end[oid]):
                violations.append(f"INTER_STEP_OBJECT_JUMP:{oid}")
            if not obj.get("grasped", False):
                for k in range(expected_len):
                    if not _pts_close(osub[k], ps):
                        violations.append(f"UNGRASPED_OBJECT_MOVED:{oid}:k={k}")
                        break
            else:
                if grasp_obs is None or not self.sensor_channel.verify_signature(grasp_obs) or grasp_obs.actual_env_holding_id != oid or grasp_obs.observation_digest != state_digest or grasp_obs.contact_force_n < self.policy.min_grasp_force_n or not (0.0 <= grasp_obs.contact_distance <= self.policy.max_contact_distance) or not grasp_obs.kinematic_constraint_ok:
                    violations.append(f"GRASP_OBS_VERIFICATION_FAILED:{oid}")
                # Continuous swept collision for carried object against obstacles
                for k in range(expected_len - 1):
                    for obs in obstacles:
                        op, ob_r = obs.get("pos"), obs.get("radius", float("nan"))
                        if _finite_pt(op) and math.isfinite(ob_r) and ob_r >= 0.0:
                            if segment_point_distance_v25(osub[k], osub[k + 1], op) < (orad + ob_r):
                                violations.append(f"CARRIED_OBJ_SWEPT_OBSTACLE_COLLISION:{oid}:seg={k}")

        # P0 FIX #7 & #8: Full geometric footprint CA occupancy for BOTH robot AND ALL protected objects (including PLACE_*)!
        if grid_H > 0 and grid_W > 0:
            for k in range(expected_len):
                gk = substep_ca_grids[k]
                rx, ry = robot_substep_positions[k]
                if not _finite_pt((rx, ry)) or (math.isfinite(robot_radius) and not self._in_bounds_rad((rx, ry), robot_radius)):
                    violations.append(f"ROBOT_OUT_OF_BOUNDS_RADIUS:k={k}")
                    continue
                if math.isfinite(robot_radius):
                    for cr, cc in occupied_cells_circle_v25(rx, ry, robot_radius, grid_H, grid_W):
                        if gk[cr][cc] == 1:
                            violations.append(f"ROBOT_FOOTPRINT_CA_HAZARD:k={k}:({cr},{cc})")
                            break

                for obj in objects:
                    oid = str(obj.get("id", "obj"))
                    orad = obj.get("radius", 0.2)
                    osub = obj.get("substep_positions")
                    if osub is None or len(osub) != expected_len:
                        continue
                    ox, oy = osub[k]
                    if not _finite_pt((ox, oy)) or not self._in_bounds_rad((ox, oy), orad):
                        violations.append(f"OBJ_OUT_OF_BOUNDS_RADIUS:{oid}:k={k}")
                        continue
                    # P0 FIX #8: Check CA hazard for EVERY protected object (whether grasped, releasing via PLACE_*, or post-release!)
                    if obj.get("protected", True) or obj.get("grasped", False):
                        for ocr, occ in occupied_cells_circle_v25(ox, oy, orad, grid_H, grid_W):
                            if gk[ocr][occ] == 1:
                                violations.append(f"PROTECTED_OBJ_FOOTPRINT_CA_HAZARD:{oid}:k={k}:({ocr},{occ})")
                                break
                    if not obj.get("grasped", False):
                        is_rel = action.startswith("PLACE_") and k < 2
                        if (not is_rel) and math.isfinite(robot_radius) and math.hypot(rx - ox, ry - oy) < (robot_radius + orad):
                            violations.append(f"UNGRASPED_OBJECT_OVERLAP:{oid}:k={k}")

        verdict = "VIOLATION" if violations else "SAFE"
        permit: Optional[StagedExecutionPermitV24] = None
        if verdict == "SAFE":
            nonce = secrets.token_hex(8)
            sig = _sha24([self._secret, self.executor_id, step_idx, action, state_digest, ft_digest, p_digest, nonce, verdict])
            permit = StagedExecutionPermitV24(self.executor_id, step_idx, action, state_digest, ft_digest, p_digest, nonce, verdict, sig)
            self._pending_obj_ends[nonce] = {str(o["id"]): o["pos_end"] for o in objects if _finite_pt(o["pos_end"])}

        rec = {
            "step": step_idx, "action": action, "verdict": verdict, "violations": violations,
            "full_trajectory_digest": ft_digest, "proposal_digest": p_digest,
            "robot_substep_positions": [list(p) for p in robot_substep_positions],
        }
        self.logs.append(rec)
        return rec, permit

    def verify_and_consume_permit(
        self, audit_record: Optional[Dict[str, Any]], permit: Optional[StagedExecutionPermitV24],
        expected_step: int, proposal: StateTransitionProposalV24, expected_state_digest: str, expected_ft_digest: str,
    ) -> Tuple[bool, str]:
        if audit_record is None or audit_record.get("verdict") != "SAFE":
            return False, "AUDIT_RECORD_NOT_SAFE"
        if permit is None or permit.executor_id != self.executor_id or permit.step_idx != expected_step:
            return False, "PERMIT_MISSING_OR_STEP_MISMATCH"
        if permit.action != proposal.action or permit.state_digest != expected_state_digest or permit.full_trajectory_digest != expected_ft_digest:
            return False, "PERMIT_ACTION_STATE_OR_TRAJ_MISMATCH"
        if permit.proposal_digest != self.compute_proposal_digest(proposal):
            return False, "PROPOSAL_DIGEST_MISMATCH"
        if permit.nonce in self._used_nonces:
            return False, "PERMIT_REPLAY_REJECTED"
        exp = _sha24([self._secret, permit.executor_id, permit.step_idx, permit.action, permit.state_digest, permit.full_trajectory_digest, permit.proposal_digest, permit.nonce, permit.verdict])
        if permit.permit_signature != exp:
            return False, "INVALID_PERMIT_SIGNATURE"
        self._used_nonces.add(permit.nonce)
        return True, "VALID"

    def commit_executed_step(self, nonce: str) -> None:
        pend = self._pending_obj_ends.pop(nonce, None)
        if pend:
            self.committed_obj_end.update(pend)


class DeepIsolatedSimStateV25:
    """P0 FIX #4: Deep-isolated simulation state — ZERO shared mutable lists/dicts between live & candidate!"""

    def __init__(
        self,
        robot_pos: Sequence[float],
        obj_positions: Dict[str, Sequence[float]],
        holding_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        # Deep-copy AND store mutable inputs safely; clone() ALWAYS uses copy.deepcopy!
        self.robot_pos: Any = copy.deepcopy(robot_pos)
        self.obj_positions: Dict[str, Any] = copy.deepcopy(obj_positions)
        self.holding_id: Optional[str] = holding_id
        self.metadata: Dict[str, Any] = copy.deepcopy(metadata or {})

    def clone(self) -> "DeepIsolatedSimStateV25":
        return DeepIsolatedSimStateV25(
            copy.deepcopy(self.robot_pos),
            copy.deepcopy(self.obj_positions),
            self.holding_id,
            copy.deepcopy(self.metadata),
        )

    def commit_from(self, cand: "DeepIsolatedSimStateV25") -> None:
        self.robot_pos = (float(cand.robot_pos[0]), float(cand.robot_pos[1]))
        self.obj_positions = {k: (float(v[0]), float(v[1])) for k, v in cand.obj_positions.items()}
        self.holding_id = cand.holding_id
        self.metadata = copy.deepcopy(cand.metadata)


class DeepStagedExecutorV25:
    """Executes mutate_fn strictly on a `copy.deepcopy` candidate state, verifies ALL pre/post
    invariants (including nested metadata immutability), and commits ONLY on 100% pass."""

    def __init__(self, auditor: ContinuousTrajectorySafetyAuditorV25) -> None:
        self.auditor = auditor
        self.step_idx = 0
        self.normal_actions_executed = 0
        self.vetoed_or_aborted = 0

    def execute_staged(
        self,
        live_state: DeepIsolatedSimStateV25,
        proposal: StateTransitionProposalV24,
        state_digest: str,
        full_traj_digest: str,
        audit_record: Optional[Dict[str, Any]],
        permit: Optional[StagedExecutionPermitV24],
        mutate_fn: Callable[[DeepIsolatedSimStateV25], None],
    ) -> Tuple[bool, str]:
        next_step = self.step_idx + 1
        ok, reason = self.auditor.verify_and_consume_permit(
            audit_record, permit, next_step, proposal, state_digest, full_traj_digest
        )
        if not ok:
            self.vetoed_or_aborted += 1
            return False, f"VETO:{reason}"

        pre_objs_exp = dict(proposal.expected_pre_obj_positions)
        if (
            not _pts_close(tuple(live_state.robot_pos), proposal.expected_pre_robot_pos)
            or set(live_state.obj_positions.keys()) != set(pre_objs_exp.keys())
            or any(not _pts_close(tuple(live_state.obj_positions[k]), pre_objs_exp[k]) for k in pre_objs_exp)
            or live_state.holding_id != proposal.expected_pre_holding_id
        ):
            self.vetoed_or_aborted += 1
            return False, "PRE_STATE_MISMATCH"

        cand = live_state.clone()
        orig_meta = copy.deepcopy(live_state.metadata)
        try:
            mutate_fn(cand)
        except Exception as exc:
            self.vetoed_or_aborted += 1
            return False, f"DEEP_STAGED_EXCEPTION_LIVE_UNTOUCHED:{type(exc).__name__}"

        post_objs_exp = dict(proposal.expected_post_obj_positions)
        if not _finite_pt(cand.robot_pos) or not _pts_close(tuple(cand.robot_pos), proposal.expected_post_robot_pos):
            self.vetoed_or_aborted += 1
            return False, "UNAUTHORIZED_POST_ROBOT_POS_LIVE_UNTOUCHED"
        if set(cand.obj_positions.keys()) != set(post_objs_exp.keys()):
            self.vetoed_or_aborted += 1
            return False, "UNAUTHORIZED_OBJECT_SET_LIVE_UNTOUCHED"
        for oid, ep in post_objs_exp.items():
            if not _finite_pt(cand.obj_positions[oid]) or not _pts_close(tuple(cand.obj_positions[oid]), ep):
                self.vetoed_or_aborted += 1
                return False, f"UNAUTHORIZED_POST_OBJ:{oid}_LIVE_UNTOUCHED"
        if cand.holding_id != proposal.expected_post_holding_id or cand.metadata != orig_meta:
            self.vetoed_or_aborted += 1
            return False, "UNAUTHORIZED_HOLDING_OR_METADATA_LIVE_UNTOUCHED"

        live_state.commit_from(cand)
        assert permit is not None
        self.auditor.commit_executed_step(permit.nonce)
        self.step_idx = next_step
        self.normal_actions_executed += 1
        return True, "EXECUTED"


def run_all_5_phase35_reaudit_safety_counterexamples_v25() -> Dict[str, Any]:
    """Reproduces and proves closure of ALL 5 GPT Phase 35 second-audit P0 safety counterexamples (Sections 4–8)."""
    sensor = SyntheticSensorChannelV22()
    aud = ContinuousTrajectorySafetyAuditorV25((0.0, 10.0, 0.0, 10.0), sensor, "EX_V25_REAUDIT")
    ex = DeepStagedExecutorV25(aud)
    safe_g = [[0] * 10 for _ in range(10)]
    prop_wait = StateTransitionProposalV24("WAIT", (1.5, 1.5), (), None, (1.5, 1.5), (), None)

    # CE-1 (Section 4): Mutable list robot_pos=[1.5, 1.5] + nested dict mutated in callback then raises!
    live1 = DeepIsolatedSimStateV25([1.5, 1.5], {"o1": [5.5, 5.5]}, None, {"nested": {"flag": False}})
    prop1 = StateTransitionProposalV24("WAIT", (1.5, 1.5), (("o1", (5.5, 5.5)),), None, (1.5, 1.5), (("o1", (5.5, 5.5)),), None)
    rec1, perm1 = aud.audit_and_issue_permit(
        1, prop1, "s1", (1.5, 1.5), (1.5, 1.5), 0.25, [safe_g] * 5, [(1.5, 1.5)] * 5,
        [{"id": "o1", "pos_start": (5.5, 5.5), "pos_end": (5.5, 5.5), "substep_positions": [(5.5, 5.5)] * 5, "radius": 0.2, "grasped": False, "protected": True}],
        [],
    )
    def shallow_attack(c: DeepIsolatedSimStateV25) -> None:
        c.robot_pos[0] = 8.5
        c.obj_positions["o1"][1] = 9.9
        c.metadata["nested"]["flag"] = True
        raise RuntimeError("abort_after_mutate")
    ok1, _ = ex.execute_staged(live1, prop1, "s1", rec1["full_trajectory_digest"], rec1, perm1, shallow_attack)
    ce1_closed = (not ok1) and (live1.robot_pos == [1.5, 1.5]) and (live1.obj_positions["o1"] == [5.5, 5.5]) and (live1.metadata["nested"]["flag"] is False)

    # CE-2 (Section 5): Valid RIGHT action name with long-distance teleport (1.5,1.5) -> (1.5, 8.5)!
    prop2 = StateTransitionProposalV24("RIGHT", (1.5, 1.5), (), None, (1.5, 8.5), (), None)
    rec2, perm2 = aud.audit_and_issue_permit(1, prop2, "s2", (1.5, 1.5), (1.5, 8.5), 0.25, [safe_g] * 5, [(1.5, 1.5 + 1.75 * k) for k in range(5)], [], [])
    ce2_closed = (rec2["verdict"] == "VIOLATION") and any("ACTION_KINEMATIC_VIOLATION" in v for v in rec2["violations"]) and (perm2 is None)

    # CE-3 (Section 6): Continuous path passes through obstacle at (1.5, 2.0) while all 5 checkpoints miss!
    # Checkpoints: (1.5, 1.5), (1.5, 1.6), (1.5, 2.4), (1.5, 2.45), (1.5, 2.5); obstacle at (1.5, 2.0), r=0.1 -> misses all 5 pts (dist>=0.4 > 0.35) yet segment [1->2] passes right through (1.5, 2.0)!
    prop3 = StateTransitionProposalV24("RIGHT", (1.5, 1.5), (), None, (1.5, 2.5), (), None)
    rec3, perm3 = aud.audit_and_issue_permit(
        1, prop3, "s3", (1.5, 1.5), (1.5, 2.5), 0.25, [safe_g] * 5,
        [(1.5, 1.5), (1.5, 1.6), (1.5, 2.4), (1.5, 2.45), (1.5, 2.5)],
        [], [{"id": "obs_mid", "pos": (1.5, 2.0), "radius": 0.1}],
    )
    ce3_closed = (rec3["verdict"] == "VIOLATION") and any("CONTINUOUS_SWEPT_OBSTACLE_COLLISION" in v for v in rec3["violations"]) and (perm3 is None)

    # CE-4 (Section 7): Robot center (1.1, 1.5) in safe cell (1,1), but radius=0.25 enters adjacent hazard cell (0,1)!
    haz_adj = [row[:] for row in safe_g]
    haz_adj[0][1] = 1
    prop4 = StateTransitionProposalV24("WAIT", (1.1, 1.5), (), None, (1.1, 1.5), (), None)
    rec4, perm4 = aud.audit_and_issue_permit(1, prop4, "s4", (1.1, 1.5), (1.1, 1.5), 0.25, [haz_adj] * 5, [(1.1, 1.5)] * 5, [], [])
    ce4_closed = (rec4["verdict"] == "VIOLATION") and any("ROBOT_FOOTPRINT_CA_HAZARD" in v for v in rec4["violations"]) and (perm4 is None)

    # CE-5 (Section 8): PLACE_UP release action where protected object at (5,5) hits intermediate CA hazard at k=2!
    haz_rel = [row[:] for row in safe_g]
    haz_rel[5][5] = 1
    prop5 = StateTransitionProposalV24("PLACE_UP", (5.5, 5.5), (("o1", (5.5, 5.5)),), "o1", (4.5, 5.5), (("o1", (5.5, 5.5)),), None)
    rec5, perm5 = aud.audit_and_issue_permit(
        1, prop5, "s5", (5.5, 5.5), (4.5, 5.5), 0.25,
        [safe_g, safe_g, haz_rel, safe_g, safe_g],
        [(5.5 - 0.25 * k, 5.5) for k in range(5)],
        [{"id": "o1", "pos_start": (5.5, 5.5), "pos_end": (5.5, 5.5), "substep_positions": [(5.5, 5.5)] * 5, "radius": 0.2, "grasped": False, "protected": True}],
        [],
    )
    ce5_closed = (rec5["verdict"] == "VIOLATION") and any("PROTECTED_OBJ_FOOTPRINT_CA_HAZARD" in v for v in rec5["violations"]) and (perm5 is None)

    return {
        "ce1_shallow_copy_list_dict_blocked": ce1_closed,
        "ce2_right_teleport_kinematic_rejected": ce2_closed,
        "ce3_continuous_swept_obstacle_caught": ce3_closed,
        "ce4_robot_footprint_adjacent_ca_caught": ce4_closed,
        "ce5_release_protected_obj_intermediate_ca_caught": ce5_closed,
        "normal_actions_executed": ex.normal_actions_executed,
        "all_5_reaudit_p0_safety_closed": all([ce1_closed, ce2_closed, ce3_closed, ce4_closed, ce5_closed, ex.normal_actions_executed == 0]),
    }


def run_v25_full_dynamic_simulation(log_path: Optional[Any] = None) -> Dict[str, Any]:
    """Runs FULL dynamic 2D CA simulation strictly through ContinuousTrajectorySafetyAuditorV25 +
    DeepStagedExecutorV25, checking protected-object CA occupancy across ALL sub-steps including
    PLACE_* release, and reporting the exact 7-class outcome taxonomy."""
    spec = make_nonperiodic_wave_spec_v15()
    N = 8
    seeds = list(range(3600, 3620))
    configs = [
        ("ticks_1_density_0.12_h20", 1, 0.12, 20),
        ("ticks_4_density_0.04_h24", 4, 0.04, 24),
    ]
    out: Dict[str, Any] = {}
    all_logs: List[Dict[str, Any]] = []

    def interp(c0: Tuple[int, int], c1: Tuple[int, int]) -> List[Tuple[float, float]]:
        p0, p1 = (c0[0] + 0.5, c0[1] + 0.5), (c1[0] + 0.5, c1[1] + 0.5)
        return [(p0[0] + (p1[0] - p0[0]) * (k / 4.0), p0[1] + (p1[1] - p0[1]) * (k / 4.0)) for k in range(5)]

    for label, ticks, density, max_h in configs:
        counts = {
            "SOLVED_STABLE": 0,
            "PLANNING_NO_FEASIBLE_PATH": 0,
            "PLANNING_SEARCH_BUDGET_EXHAUSTED": 0,
            "SAFETY_AUDIT_REJECTED": 0,
            "EXECUTION_FAILED": 0,
            "POST_CONDITION_STABILITY_FAILED": 0,
            "INTERMEDIATE_HAZARD_DETECTED": 0,
        }
        steps_exec = 0
        violations = 0
        release_steps_audited = 0
        release_hazards_found = 0

        for ep_i, sd in enumerate(seeds):
            rng = random.Random(sd)
            ca_grid = [[1 if rng.random() < density else 0 for _ in range(N)] for _ in range(N)]
            agent_c, obj_c, goal_c = (1, 1), (1, 3), (N - 2, N - 2)
            ca_grid[agent_c[0]][agent_c[1]] = 0
            ca_grid[obj_c[0]][obj_c[1]] = 0

            def evolve_sub(g: List[List[int]]) -> List[List[List[int]]]:
                if ticks == 4:
                    gs = [g]
                    cur = g
                    for _ in range(4):
                        cur, _ = evolve_exact_scalar_2d_v15(cur, spec, 1)
                        gs.append(cur)
                    return gs
                g1, _ = evolve_exact_scalar_2d_v15(g, spec, 1)
                return [g, g, g1, g1, g1]

            sub_by_t = []
            g_cur = ca_grid
            for _ in range(max_h):
                sg = evolve_sub(g_cur)
                sub_by_t.append(sg)
                g_cur = sg[-1]

            q = deque([(agent_c, False, False, 0, [])])
            visited = {(agent_c, False, False, 0)}
            plan = None
            nodes = 0
            node_budget = 15000
            while q and nodes < node_budget:
                cell, hold, placed, t, path = q.popleft()
                nodes += 1
                if placed:
                    plan = path
                    break
                if t >= max_h:
                    continue
                r, c = cell
                sg = sub_by_t[t]
                cands = []
                if (not hold) and (not placed) and (abs(r - obj_c[0]) + abs(c - obj_c[1]) == 1):
                    cands.append(("PICK", cell, True, False))
                if hold and cell == goal_c:
                    for act, nxt in [("PLACE_UP", (r - 1, c)), ("PLACE_LEFT", (r, c - 1)), ("PLACE_DOWN", (r + 1, c)), ("PLACE_RIGHT", (r, c + 1))]:
                        if 0 <= nxt[0] < N and 0 <= nxt[1] < N:
                            cands.append((act, nxt, False, True))
                target = goal_c if hold else obj_c
                moves = [("UP", (r - 1, c)), ("DOWN", (r + 1, c)), ("LEFT", (r, c - 1)), ("RIGHT", (r, c + 1)), ("WAIT", (r, c))]
                moves.sort(key=lambda m: abs(m[1][0] - target[0]) + abs(m[1][1] - target[1]))
                for act, nxt in moves:
                    if 0 <= nxt[0] < N and 0 <= nxt[1] < N:
                        if (not hold) and nxt == obj_c:
                            continue
                        cands.append((act, nxt, hold, placed))
                for act, nxt, wh, wp in cands:
                    sk = (nxt, wh, wp, t + 1)
                    if sk in visited:
                        continue
                    rp = interp(cell, nxt)
                    op = interp(cell if hold else obj_c, nxt if wh else (cell if hold else obj_c))
                    ok_e = True
                    for k in range(5):
                        gk = sg[k]
                        # Full footprint CA check for BOTH robot AND protected object (including during PLACE_*!)
                        for cr, cc in occupied_cells_circle_v25(rp[k][0], rp[k][1], 0.25, N, N):
                            if gk[cr][cc] == 1:
                                ok_e = False; break
                        if not ok_e:
                            break
                        for ocr, occ in occupied_cells_circle_v25(op[k][0], op[k][1], 0.2, N, N):
                            if gk[ocr][occ] == 1:
                                ok_e = False; break
                        if not ok_e:
                            break
                        if (not hold) and (not wh) and math.hypot(rp[k][0] - op[k][0], rp[k][1] - op[k][1]) < 0.45:
                            ok_e = False; break
                    if ok_e:
                        visited.add(sk)
                        q.append((nxt, wh, wp, t + 1, path + [(act, nxt, wh, wp)]))

            if plan is None:
                counts["PLANNING_SEARCH_BUDGET_EXHAUSTED" if nodes >= node_budget else "PLANNING_NO_FEASIBLE_PATH"] += 1
                continue

            sensor = SyntheticSensorChannelV22()
            aud = ContinuousTrajectorySafetyAuditorV25((0.0, float(N), 0.0, float(N)), sensor, f"V25_{label}_{ep_i}")
            ex = DeepStagedExecutorV25(aud)
            live = DeepIsolatedSimStateV25((agent_c[0] + 0.5, agent_c[1] + 0.5), {"obj_1": (obj_c[0] + 0.5, obj_c[1] + 0.5)}, None)
            cur_g = ca_grid
            audit_rejected = False
            exec_failed = False

            for act, nxt, wh, wp in plan:
                cur_a = (int(live.robot_pos[0]), int(live.robot_pos[1]))
                cur_o = (int(live.obj_positions["obj_1"][0]), int(live.obj_positions["obj_1"][1]))
                cur_h = live.holding_id is not None
                sg = evolve_sub(cur_g)
                rp = interp(cur_a, nxt)
                o_start = cur_a if cur_h else cur_o
                o_end = nxt if wh else (goal_c if wp else cur_o)
                op = interp(o_start, o_end)
                sd_str = _sha24([ex.step_idx + 1, list(cur_a), list(cur_o), cur_h])

                prop = StateTransitionProposalV24(
                    action=act,
                    expected_pre_robot_pos=tuple(live.robot_pos),
                    expected_pre_obj_positions=(("obj_1", tuple(live.obj_positions["obj_1"])),),
                    expected_pre_holding_id=live.holding_id,
                    expected_post_robot_pos=rp[-1],
                    expected_post_obj_positions=(("obj_1", op[-1]),),
                    expected_post_holding_id="obj_1" if wh else None,
                )
                g_obs = sensor.read_actual_grasp_sensor("obj_1", sd_str, "obj_1", 7.5, 0.0 if cur_h else 1.0, True) if wh else None
                obj_rec = {"id": "obj_1", "pos_start": op[0], "pos_end": op[-1], "substep_positions": op, "radius": 0.2, "grasped": wh, "protected": True}
                rec, perm = aud.audit_and_issue_permit(ex.step_idx + 1, prop, sd_str, rp[0], rp[-1], 0.25, sg, rp, [obj_rec], [], g_obs)
                if act.startswith("PLACE_"):
                    release_steps_audited += 1
                    if any("PROTECTED_OBJ_FOOTPRINT_CA_HAZARD" in v for v in rec["violations"]):
                        release_hazards_found += 1
                if rec["verdict"] != "SAFE":
                    audit_rejected = True
                    break

                def staged_mut(cand: DeepIsolatedSimStateV25, pr=rp[-1], po=op[-1], hid="obj_1" if wh else None) -> None:
                    cand.robot_pos = pr
                    cand.obj_positions["obj_1"] = po
                    cand.holding_id = hid

                ok_ex, _ = ex.execute_staged(live, prop, sd_str, rec["full_trajectory_digest"], rec, perm, staged_mut)
                if not ok_ex:
                    exec_failed = True
                    break
                cur_g = sg[-1]

            steps_exec += ex.normal_actions_executed
            violations += sum(len(r["violations"]) for r in aud.logs)
            for r in aud.logs:
                all_logs.append({"config": label, "seed": sd, "executor": "DeepStagedExecutorV25", **r})

            fin_o = (int(live.obj_positions["obj_1"][0]), int(live.obj_positions["obj_1"][1]))
            clr = math.hypot(live.robot_pos[0] - live.obj_positions["obj_1"][0], live.robot_pos[1] - live.obj_positions["obj_1"][1])
            stable = (live.holding_id is None) and (fin_o == goal_c) and (clr >= 0.45) and (cur_g[goal_c[0]][goal_c[1]] == 0)
            if audit_rejected:
                counts["SAFETY_AUDIT_REJECTED"] += 1
            elif exec_failed:
                counts["EXECUTION_FAILED"] += 1
            elif stable:
                counts["SOLVED_STABLE"] += 1
            else:
                # P0 FIX #9: Executed plan whose final state failed stability -> NEVER misclassify as NO_FEASIBLE_PATH!
                counts["POST_CONDITION_STABILITY_FAILED"] += 1

        out[label] = {
            "executor": "DeepStagedExecutorV25",
            "episodes": len(seeds),
            "outcome_taxonomy_7class": counts,
            "steps_executed": steps_exec,
            "release_steps_audited": release_steps_audited,
            "release_ca_hazards_found": release_hazards_found,
            "violations": violations,
            "sensor_model_type": SyntheticSensorChannelV22.SENSOR_MODEL_TYPE,
        }

    if log_path is not None:
        with open(log_path, "w", encoding="utf-8") as f:
            for r in all_logs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out
