"""Phase 37 (SDK v26.0.0) — Registered Action Contracts, Actual-Holding Grasp Proof,
All-Object Geometry Checks, Per-Segment Kinematic Semantics & Complete 4-Regime Dynamic Reachability.

Closes ALL 4 GPT Phase 36 Sections 15–18 P0 safety counterexamples:
1. Unknown Action Rejected (`REGISTERED_ACTION_CONTRACTS_V26`):
   - Unregistered / unknown action names are ALWAYS rejected (`UNREGISTERED_ACTION_CONTRACT`),
     even if displacement is small!
2. Grasp Proof Bound to Actual Candidate Holding State (NOT caller `grasped` flag!):
   - If `proposal.expected_post_holding_id == oid` (or `action == "PICK"`), auditor ALWAYS requires
     valid `SyntheticSensorGraspObservationV22` AND checks actual geometric contact distance between
     `robot_start` and `obj["pos_start"] <= max_contact_distance` — even if caller set `grasped=False`!
3. All Object-Object AND Object-Obstacle Geometry Checks (NOT just `grasped` objects!):
   - Checks EVERY object vs EVERY other object (`OBJECT_OBJECT_COLLISION`) AND EVERY object
     (stationary or moving!) vs EVERY obstacle (`OBJECT_OBSTACLE_COLLISION`) across ALL sub-steps & segments!
4. Per-Segment Kinematic Semantics Along ENTIRE Trajectory (Not Just Start/End!):
   - Checks direction, monotonicity, max per-substep speed, and max acceleration on EVERY segment
     `(p_k, p_{k+1})` (`k=0..K-1`), catching `RIGHT` actions whose intermediate checkpoint teleports!
5. Complete 4-Regime Controlled Dynamic Reachability Matrix (`1/4 ticks x 12%/4%` on identical seeds).
"""
from __future__ import annotations

import math
import json
import random
import secrets
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from dkb_sdk.multistep_coupled_v15 import evolve_exact_scalar_2d_v15, make_nonperiodic_wave_spec_v15
from dkb_sdk.safety_veto_v21 import ImmutableSafetyPolicyV21
from dkb_sdk.safety_veto_v22 import SyntheticSensorChannelV22, SyntheticSensorGraspObservationV22
from dkb_sdk.safety_veto_v24 import StagedExecutionPermitV24, StateTransitionProposalV24, _finite_pt, _pts_close, _sha24
from dkb_sdk.safety_veto_v25 import (
    DeepIsolatedSimStateV25,
    DeepStagedExecutorV25,
    occupied_cells_circle_v25,
    segment_point_distance_v25,
    validate_ca_grid_domain_v25,
)

REGISTERED_ACTION_CONTRACTS_V26 = frozenset({
    "WAIT", "UP", "DOWN", "LEFT", "RIGHT", "PICK",
    "PLACE_UP", "PLACE_DOWN", "PLACE_LEFT", "PLACE_RIGHT",
})


def check_full_trajectory_kinematics_v26(
    action: str,
    robot_sub: Sequence[Tuple[float, float]],
    pre_holding: Optional[str],
    post_holding: Optional[str],
    max_step_dist: float = 1.05,
    max_substep_dist: float = 0.35,
    max_substep_accel: float = 0.45,
) -> List[str]:
    """P0 FIX #15 & #18: Strictly requires registered action contract AND validates EVERY
    intermediate segment's direction, displacement, speed, and acceleration!"""
    errs: List[str] = []
    if action not in REGISTERED_ACTION_CONTRACTS_V26:
        errs.append(f"UNREGISTERED_ACTION_CONTRACT:{action}")
        return errs

    p_start, p_end = robot_sub[0], robot_sub[-1]
    if not (_finite_pt(p_start) and _finite_pt(p_end)):
        return ["NON_FINITE_KINEMATIC_ENDPOINTS"]
    dx_tot = p_end[0] - p_start[0]
    dy_tot = p_end[1] - p_start[1]
    dist_tot = math.hypot(dx_tot, dy_tot)

    # Overall contract check
    if action == "WAIT":
        if dist_tot > 1e-6 or pre_holding != post_holding:
            errs.append("KINEMATIC_CONTRACT:WAIT")
    elif action == "PICK":
        if dist_tot > 1e-6 or pre_holding is not None or post_holding is None:
            errs.append("KINEMATIC_CONTRACT:PICK")
    elif action.startswith("PLACE_"):
        if not (0.05 <= dist_tot <= max_step_dist) or pre_holding is None or post_holding is not None:
            errs.append("KINEMATIC_CONTRACT:PLACE")
    elif action == "RIGHT":
        if not (0.05 <= dy_tot <= max_step_dist and abs(dx_tot) <= 1e-6) or pre_holding != post_holding:
            errs.append("KINEMATIC_CONTRACT:RIGHT")
    elif action == "LEFT":
        if not (-max_step_dist <= dy_tot <= -0.05 and abs(dx_tot) <= 1e-6) or pre_holding != post_holding:
            errs.append("KINEMATIC_CONTRACT:LEFT")
    elif action == "DOWN":
        if not (0.05 <= dx_tot <= max_step_dist and abs(dy_tot) <= 1e-6) or pre_holding != post_holding:
            errs.append("KINEMATIC_CONTRACT:DOWN")
    elif action == "UP":
        if not (-max_step_dist <= dx_tot <= -0.05 and abs(dy_tot) <= 1e-6) or pre_holding != post_holding:
            errs.append("KINEMATIC_CONTRACT:UP")

    # Per-segment intermediate kinematic check (catches intermediate teleport!)
    prev_v: Optional[Tuple[float, float]] = None
    for k in range(len(robot_sub) - 1):
        a, b = robot_sub[k], robot_sub[k + 1]
        if not (_finite_pt(a) and _finite_pt(b)):
            errs.append(f"NON_FINITE_SUBSTEP:k={k}")
            continue
        sx, sy = b[0] - a[0], b[1] - a[1]
        sdist = math.hypot(sx, sy)
        if sdist > max_substep_dist:
            errs.append(f"INTERMEDIATE_SEGMENT_SPEED_VIOLATION:seg={k}:dist={sdist:.3f}")
        if action == "RIGHT" and (sy < -1e-6 or abs(sx) > 1e-6):
            errs.append(f"INTERMEDIATE_SEGMENT_DIR_VIOLATION:RIGHT:seg={k}")
        elif action == "LEFT" and (sy > 1e-6 or abs(sx) > 1e-6):
            errs.append(f"INTERMEDIATE_SEGMENT_DIR_VIOLATION:LEFT:seg={k}")
        elif action == "DOWN" and (sx < -1e-6 or abs(sy) > 1e-6):
            errs.append(f"INTERMEDIATE_SEGMENT_DIR_VIOLATION:DOWN:seg={k}")
        elif action == "UP" and (sx > 1e-6 or abs(sy) > 1e-6):
            errs.append(f"INTERMEDIATE_SEGMENT_DIR_VIOLATION:UP:seg={k}")
        elif action in ("WAIT", "PICK") and sdist > 1e-6:
            errs.append(f"INTERMEDIATE_SEGMENT_MOVED:{action}:seg={k}")

        if prev_v is not None:
            acc = math.hypot(sx - prev_v[0], sy - prev_v[1])
            if acc > max_substep_accel:
                errs.append(f"INTERMEDIATE_ACCEL_VIOLATION:seg={k}:acc={acc:.3f}")
        prev_v = (sx, sy)

    return errs


class FullContractAuditorV26:
    """v26 Full-Contract Safety Auditor closing ALL 4 GPT Phase 36 P0 safety counterexamples."""

    POLICY_VERSION = "26.0.0"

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
        self, robot_radius: float, robot_sub: Optional[Sequence[Tuple[float, float]]],
        objects: Sequence[Dict[str, Any]], obstacles: Sequence[Dict[str, Any]], ca_grids: Optional[Sequence[List[List[int]]]],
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

        expected_len = self.substeps_per_action + 1
        if substep_ca_grids is None or robot_substep_positions is None or len(substep_ca_grids) != expected_len or len(robot_substep_positions) != expected_len:
            if action not in REGISTERED_ACTION_CONTRACTS_V26:
                violations.append(f"UNREGISTERED_ACTION_CONTRACT:{action}")
            verdict = "VIOLATION" if violations else "UNKNOWN"
            rec = {"step": step_idx, "action": action, "verdict": verdict, "violations": violations, "full_trajectory_digest": ft_digest}
            self.logs.append(rec)
            return rec, None

        # P0 FIX #15 & #18: Registered action contract + FULL per-segment kinematic check!
        violations.extend(check_full_trajectory_kinematics_v26(
            action, robot_substep_positions, proposal.expected_pre_holding_id, proposal.expected_post_holding_id
        ))

        if not _pts_close(robot_start, proposal.expected_pre_robot_pos) or not _pts_close(robot_end, proposal.expected_post_robot_pos):
            violations.append("PROPOSAL_ROBOT_ENDPOINT_MISMATCH")
        if not _pts_close(robot_substep_positions[0], robot_start) or not _pts_close(robot_substep_positions[-1], robot_end):
            violations.append("ROBOT_TRAJECTORY_ENDPOINT_MISMATCH")

        audited_ids = {str(o.get("id", "obj")) for o in objects}
        prop_pre_objs = dict(proposal.expected_pre_obj_positions)
        prop_post_objs = dict(proposal.expected_post_obj_positions)
        if set(prop_pre_objs.keys()) != audited_ids or set(prop_post_objs.keys()) != audited_ids:
            violations.append("PROPOSAL_OBJECT_SET_MISMATCH")
        if proposal.expected_post_holding_id is not None and proposal.expected_post_holding_id not in audited_ids:
            violations.append("PROPOSAL_HOLDING_NONEXISTENT_OBJECT")

        # Validate CA grids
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

        # Continuous swept robot-vs-obstacle check
        for k in range(expected_len - 1):
            p0, p1 = robot_substep_positions[k], robot_substep_positions[k + 1]
            if math.isfinite(robot_radius) and robot_radius > 0 and _finite_pt(p0) and _finite_pt(p1):
                for obs in obstacles:
                    op, ob_r = obs.get("pos"), obs.get("radius", float("nan"))
                    if not (_finite_pt(op) and math.isfinite(ob_r) and ob_r >= 0.0):
                        violations.append(f"INVALID_OBSTACLE:{obs.get('id', 'obs')}")
                    elif segment_point_distance_v25(p0, p1, op) < (robot_radius + ob_r):
                        violations.append(f"CONTINUOUS_SWEPT_OBSTACLE_COLLISION:{obs.get('id', 'obs')}:seg={k}")

        # P0 FIX #16: Require grasp proof based on ACTUAL holding state (`proposal.expected_post_holding_id == oid`
        # OR `obj.get("grasped", False)`), NOT merely caller's `grasped` flag — AND verify actual geometric contact distance!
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

            will_be_held = (proposal.expected_post_holding_id == oid) or bool(obj.get("grasped", False))
            if will_be_held:
                # Actual geometric contact distance check between robot_start and obj start!
                actual_contact_dist = math.hypot(robot_start[0] - ps[0], robot_start[1] - ps[1])
                if actual_contact_dist > self.policy.max_contact_distance:
                    violations.append(f"GRASP_ACTUAL_DISTANCE_TOO_FAR:{oid}:{actual_contact_dist:.3f}")
                if (
                    grasp_obs is None
                    or not self.sensor_channel.verify_signature(grasp_obs)
                    or grasp_obs.object_id != oid
                    or grasp_obs.actual_env_holding_id != oid
                    or grasp_obs.observation_digest != state_digest
                    or grasp_obs.contact_force_n < self.policy.min_grasp_force_n
                    or not (0.0 <= grasp_obs.contact_distance <= self.policy.max_contact_distance)
                    or not grasp_obs.kinematic_constraint_ok
                ):
                    violations.append(f"GRASP_PROOF_REQUIRED_AND_FAILED:{oid}")
            else:
                for k in range(expected_len):
                    if not _pts_close(osub[k], ps):
                        violations.append(f"UNGRASPED_OBJECT_MOVED:{oid}:k={k}")
                        break

            # P0 FIX #17: Check EVERY object (grasped OR stationary!) against EVERY obstacle across ALL segments!
            for k in range(expected_len - 1):
                for obs in obstacles:
                    op, ob_r = obs.get("pos"), obs.get("radius", float("nan"))
                    if _finite_pt(op) and math.isfinite(ob_r) and ob_r >= 0.0:
                        if segment_point_distance_v25(osub[k], osub[k + 1], op) < (orad + ob_r):
                            violations.append(f"OBJECT_OBSTACLE_COLLISION:{oid}:{obs.get('id', 'obs')}:seg={k}")

        # Full sub-step check: robot CA, protected object CA, robot-object overlap, AND ALL object-object overlaps!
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

                valid_objs_k: List[Tuple[str, float, float, float]] = []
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
                    valid_objs_k.append((oid, ox, oy, orad))
                    if obj.get("protected", True) or proposal.expected_post_holding_id == oid:
                        for ocr, occ in occupied_cells_circle_v25(ox, oy, orad, grid_H, grid_W):
                            if gk[ocr][occ] == 1:
                                violations.append(f"PROTECTED_OBJ_FOOTPRINT_CA_HAZARD:{oid}:k={k}:({ocr},{occ})")
                                break
                    will_be_held = (proposal.expected_post_holding_id == oid) or bool(obj.get("grasped", False))
                    if not will_be_held:
                        is_rel = action.startswith("PLACE_") and k < 2
                        if (not is_rel) and math.isfinite(robot_radius) and math.hypot(rx - ox, ry - oy) < (robot_radius + orad):
                            violations.append(f"UNGRASPED_OBJECT_OVERLAP:{oid}:k={k}")

                # P0 FIX #17: Check ALL pairs of objects for overlap at every sub-step!
                for i in range(len(valid_objs_k)):
                    for j in range(i + 1, len(valid_objs_k)):
                        id1, x1, y1, r1 = valid_objs_k[i]
                        id2, x2, y2, r2 = valid_objs_k[j]
                        if math.hypot(x1 - x2, y1 - y2) < (r1 + r2):
                            violations.append(f"OBJECT_OBJECT_COLLISION:{id1}:{id2}:k={k}")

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


def run_all_4_phase36_p0_safety_counterexamples_v26() -> Dict[str, Any]:
    """Reproduces and proves closure of ALL 4 GPT Phase 36 Sections 15–18 P0 safety counterexamples."""
    sensor = SyntheticSensorChannelV22()
    aud = FullContractAuditorV26((0.0, 10.0, 0.0, 10.0), sensor, "EX_V26_4CE")
    safe_g = [[0] * 10 for _ in range(10)]

    # CE-1 (Section 15): Unknown unregistered action "CUSTOM_HOP" with tiny displacement -> REJECTED!
    prop1 = StateTransitionProposalV24("CUSTOM_HOP", (1.5, 1.5), (), None, (1.5, 1.7), (), None)
    rec1, perm1 = aud.audit_and_issue_permit(1, prop1, "s1", (1.5, 1.5), (1.5, 1.7), 0.25, [safe_g] * 5, [(1.5, 1.5 + 0.05 * k) for k in range(5)], [], [])
    ce1 = (rec1["verdict"] == "VIOLATION") and any("UNREGISTERED_ACTION_CONTRACT" in v for v in rec1["violations"]) and (perm1 is None)

    # CE-2 (Section 16): Distant PICK with NO grasp observation & caller setting grasped=False -> REJECTED!
    prop2 = StateTransitionProposalV24("PICK", (1.5, 1.5), (("o1", (6.5, 6.5)),), None, (1.5, 1.5), (("o1", (6.5, 6.5)),), "o1")
    rec2, perm2 = aud.audit_and_issue_permit(
        1, prop2, "s2", (1.5, 1.5), (1.5, 1.5), 0.25, [safe_g] * 5, [(1.5, 1.5)] * 5,
        [{"id": "o1", "pos_start": (6.5, 6.5), "pos_end": (6.5, 6.5), "substep_positions": [(6.5, 6.5)] * 5, "radius": 0.2, "grasped": False}],
        [], grasp_obs=None,
    )
    ce2 = (rec2["verdict"] == "VIOLATION") and any("GRASP_PROOF_REQUIRED" in v for v in rec2["violations"]) and any("GRASP_ACTUAL_DISTANCE_TOO_FAR" in v for v in rec2["violations"]) and (perm2 is None)

    # CE-3 (Section 17): Two overlapping stationary objects + stationary object overlapping obstacle -> BOTH REJECTED!
    prop3a = StateTransitionProposalV24("WAIT", (1.5, 1.5), (("o1", (5.5, 5.5)), ("o2", (5.5, 5.5))), None, (1.5, 1.5), (("o1", (5.5, 5.5)), ("o2", (5.5, 5.5))), None)
    rec3a, perm3a = aud.audit_and_issue_permit(
        1, prop3a, "s3a", (1.5, 1.5), (1.5, 1.5), 0.25, [safe_g] * 5, [(1.5, 1.5)] * 5,
        [
            {"id": "o1", "pos_start": (5.5, 5.5), "pos_end": (5.5, 5.5), "substep_positions": [(5.5, 5.5)] * 5, "radius": 0.2, "grasped": False},
            {"id": "o2", "pos_start": (5.5, 5.5), "pos_end": (5.5, 5.5), "substep_positions": [(5.5, 5.5)] * 5, "radius": 0.2, "grasped": False},
        ], [],
    )
    prop3b = StateTransitionProposalV24("WAIT", (1.5, 1.5), (("o1", (5.5, 5.5)),), None, (1.5, 1.5), (("o1", (5.5, 5.5)),), None)
    rec3b, perm3b = aud.audit_and_issue_permit(
        1, prop3b, "s3b", (1.5, 1.5), (1.5, 1.5), 0.25, [safe_g] * 5, [(1.5, 1.5)] * 5,
        [{"id": "o1", "pos_start": (5.5, 5.5), "pos_end": (5.5, 5.5), "substep_positions": [(5.5, 5.5)] * 5, "radius": 0.2, "grasped": False}],
        [{"id": "obs_1", "pos": (5.5, 5.5), "radius": 0.3}],
    )
    ce3 = (
        rec3a["verdict"] == "VIOLATION" and any("OBJECT_OBJECT_COLLISION" in v for v in rec3a["violations"]) and perm3a is None
        and rec3b["verdict"] == "VIOLATION" and any("OBJECT_OBSTACLE_COLLISION" in v for v in rec3b["violations"]) and perm3b is None
    )

    # CE-4 (Section 18): RIGHT action with normal start/end (1.5,1.5)->(1.5,2.5) yet intermediate jump to (1.5, 8.5)!
    prop4 = StateTransitionProposalV24("RIGHT", (1.5, 1.5), (), None, (1.5, 2.5), (), None)
    rec4, perm4 = aud.audit_and_issue_permit(
        1, prop4, "s4", (1.5, 1.5), (1.5, 2.5), 0.25, [safe_g] * 5,
        [(1.5, 1.5), (1.5, 1.75), (1.5, 8.5), (1.5, 2.25), (1.5, 2.5)], [], [],
    )
    ce4 = (rec4["verdict"] == "VIOLATION") and any("INTERMEDIATE_SEGMENT_SPEED_VIOLATION" in v for v in rec4["violations"]) and (perm4 is None)

    return {
        "ce1_unknown_action_rejected": ce1,
        "ce2_distant_unverified_pick_rejected": ce2,
        "ce3_obj_obj_and_obj_obs_overlap_rejected": ce3,
        "ce4_right_intermediate_teleport_rejected": ce4,
        "all_4_phase36_p0_safety_closed": all([ce1, ce2, ce3, ce4]),
    }


def run_4regime_controlled_dynamic_matrix_v26(log_path: Optional[Any] = None) -> Dict[str, Any]:
    """Section 20: Complete 4-Regime Controlled Dynamic Reachability Matrix on IDENTICAL seeds (3700..3719):
    (1 tick @ 12%, 4 ticks @ 12%, 1 tick @ 4%, 4 ticks @ 4%), executed strictly through FullContractAuditorV26 + DeepStagedExecutorV25."""
    spec = make_nonperiodic_wave_spec_v15()
    N = 8
    seeds = list(range(3700, 3720))
    configs = [
        ("ticks_1_density_0.12_h20", 1, 0.12, 20),
        ("ticks_4_density_0.12_h20", 4, 0.12, 20),
        ("ticks_1_density_0.04_h20", 1, 0.04, 20),
        ("ticks_4_density_0.04_h20", 4, 0.04, 20),
    ]
    out: Dict[str, Any] = {}
    all_logs: List[Dict[str, Any]] = []

    def interp(c0: Tuple[int, int], c1: Tuple[int, int]) -> List[Tuple[float, float]]:
        p0, p1 = (c0[0] + 0.5, c0[1] + 0.5), (c1[0] + 0.5, c1[1] + 0.5)
        return [(p0[0] + (p1[0] - p0[0]) * (k / 4.0), p0[1] + (p1[1] - p0[1]) * (k / 4.0)) for k in range(5)]

    for label, ticks, density, max_h in configs:
        counts = {
            "SOLVED_STABLE": 0, "PLANNING_NO_FEASIBLE_PATH": 0, "PLANNING_SEARCH_BUDGET_EXHAUSTED": 0,
            "SAFETY_AUDIT_REJECTED": 0, "EXECUTION_FAILED": 0, "POST_CONDITION_STABILITY_FAILED": 0,
        }
        steps_exec = 0
        violations = 0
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
                        for cr, cc in occupied_cells_circle_v25(rp[k][0], rp[k][1], 0.25, N, N):
                            if gk[cr][cc] == 1:
                                ok_e = False; break
                        if not ok_e: break
                        for ocr, occ in occupied_cells_circle_v25(op[k][0], op[k][1], 0.2, N, N):
                            if gk[ocr][occ] == 1:
                                ok_e = False; break
                        if not ok_e: break
                        if (not hold) and (not wh) and math.hypot(rp[k][0] - op[k][0], rp[k][1] - op[k][1]) < 0.45:
                            ok_e = False; break
                    if ok_e:
                        visited.add(sk)
                        q.append((nxt, wh, wp, t + 1, path + [(act, nxt, wh, wp)]))

            if plan is None:
                counts["PLANNING_SEARCH_BUDGET_EXHAUSTED" if nodes >= node_budget else "PLANNING_NO_FEASIBLE_PATH"] += 1
                continue

            sensor = SyntheticSensorChannelV22()
            aud = FullContractAuditorV26((0.0, float(N), 0.0, float(N)), sensor, f"V26_{label}_{ep_i}")
            ex = DeepStagedExecutorV25(aud)  # type: ignore[arg-type]
            live = DeepIsolatedSimStateV25((agent_c[0] + 0.5, agent_c[1] + 0.5), {"obj_1": (obj_c[0] + 0.5, obj_c[1] + 0.5)}, None)
            cur_g = ca_grid
            aud_rej = ex_fail = False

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
                    act, tuple(live.robot_pos), (("obj_1", tuple(live.obj_positions["obj_1"])),), live.holding_id,
                    rp[-1], (("obj_1", op[-1]),), "obj_1" if wh else None,
                )
                g_obs = sensor.read_actual_grasp_sensor("obj_1", sd_str, "obj_1", 7.5, 0.0 if cur_h else 1.0, True) if wh else None
                obj_rec = {"id": "obj_1", "pos_start": op[0], "pos_end": op[-1], "substep_positions": op, "radius": 0.2, "grasped": wh, "protected": True}
                rec, perm = aud.audit_and_issue_permit(ex.step_idx + 1, prop, sd_str, rp[0], rp[-1], 0.25, sg, rp, [obj_rec], [], g_obs)
                if rec["verdict"] != "SAFE":
                    aud_rej = True; break
                def sm(c: DeepIsolatedSimStateV25, pr=rp[-1], po=op[-1], hid="obj_1" if wh else None) -> None:
                    c.robot_pos = pr; c.obj_positions["obj_1"] = po; c.holding_id = hid
                ok_x, _ = ex.execute_staged(live, prop, sd_str, rec["full_trajectory_digest"], rec, perm, sm)
                if not ok_x:
                    ex_fail = True; break
                cur_g = sg[-1]

            steps_exec += ex.normal_actions_executed
            violations += sum(len(r["violations"]) for r in aud.logs)
            for r in aud.logs:
                all_logs.append({"config": label, "seed": sd, "auditor": "FullContractAuditorV26", **r})

            fin_o = (int(live.obj_positions["obj_1"][0]), int(live.obj_positions["obj_1"][1]))
            clr = math.hypot(live.robot_pos[0] - live.obj_positions["obj_1"][0], live.robot_pos[1] - live.obj_positions["obj_1"][1])
            stable = (live.holding_id is None) and (fin_o == goal_c) and (clr >= 0.45) and (cur_g[goal_c[0]][goal_c[1]] == 0)
            if aud_rej: counts["SAFETY_AUDIT_REJECTED"] += 1
            elif ex_fail: counts["EXECUTION_FAILED"] += 1
            elif stable: counts["SOLVED_STABLE"] += 1
            else: counts["POST_CONDITION_STABILITY_FAILED"] += 1

        out[label] = {
            "auditor": "FullContractAuditorV26", "episodes": len(seeds),
            "outcomes": counts, "steps_executed": steps_exec, "violations": violations,
            "sensor_model_type": SyntheticSensorChannelV22.SENSOR_MODEL_TYPE,
        }

    if log_path is not None:
        with open(log_path, "w", encoding="utf-8") as f:
            for r in all_logs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out
