"""Phase 34 (SDK v23.0.0) — Transactional State-Bound Safety Executor & Full Geometry/Trajectory Integrity.

Closes ALL GPT Phase 33 Sections 15–17 P0 safety counterexamples:
1. Callback Cheat (WAIT permit + callback mutates robot position -> old executor returned EXECUTED):
   - Fix (`TransactionalVetoExecutorV23`): Binds `SingleUseExecutionPermitV23` to an immutable
     `StateTransitionProposalV23` (`expected_post_robot_pos`, `expected_post_obj_positions`,
     `expected_post_holding_id`). AFTER executing, reads actual post-state and verifies exact match;
     any unauthorized state change is caught (`UNAUTHORIZED_STATE_MUTATION_DETECTED`) and rolled back in sim!
2. Partial State Mutation + Exception (callback modifies robot pos then raises -> env left corrupted):
   - Fix: Takes a full simulated state snapshot before mutation; on ANY exception OR post-state mismatch,
     restores the snapshot in simulation (`PARTIAL_MUTATION_ROLLED_BACK_IN_SIM`) and explicitly notes
     that real hardware cannot assume rollback and requires independent E-stop + sensor re-sync!
3. Geometry & Trajectory Integrity Counterexamples:
   - Robot overlapping obstacle -> `ROBOT_OBSTACLE_COLLISION` (NEVER SAFE!).
   - Carried object overlapping obstacle -> `CARRIED_OBJ_OBSTACLE_COLLISION`.
   - Object-to-object overlap -> `OBJECT_OBJECT_COLLISION`.
   - Ungrasped object moving during WAIT or any step -> `UNGRASPED_OBJECT_MOVED` (NEVER SAFE!).
   - Object intermediate sub-step trajectory change -> `compute_full_trajectory_digest` hashes
     ALL `substep_positions` of robot AND every object, ALL obstacles, ALL CA grids, radii & policy version!
   - Workspace boundary checks full object & robot radius (`bounds[0] + rad <= x <= bounds[1] - rad`).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import secrets
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from dkb_sdk.safety_veto_v21 import ImmutableSafetyPolicyV21
from dkb_sdk.safety_veto_v22 import SyntheticSensorChannelV22, SyntheticSensorGraspObservationV22


def _sha24(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True)
class StateTransitionProposalV23:
    action: str
    expected_post_robot_pos: Tuple[float, float]
    expected_post_obj_positions: Tuple[Tuple[str, Tuple[float, float]], ...]
    expected_post_holding_id: Optional[str]


@dataclass(frozen=True)
class SingleUseExecutionPermitV23:
    executor_id: str
    step_idx: int
    action: str
    state_digest: str
    full_trajectory_digest: str
    proposal_digest: str
    nonce: str
    verdict: str
    permit_signature: str


class FullGeometrySafetyAuditorV23:
    """Hardened v23 safety auditor binding ALL sub-step trajectories (robot + objects + obstacles + CA + radii)
    and checking robot-obstacle, object-obstacle, object-object, ungrasped motion, and radius-aware bounds."""

    POLICY_VERSION = "23.0.0"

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
        self._permit_secret = secrets.token_hex(16)
        self._used_nonces: Set[str] = set()
        self._pending_obj_ends: Dict[str, Dict[str, Tuple[float, float]]] = {}
        self.committed_obj_end: Dict[str, Tuple[float, float]] = {}
        self.logs: List[Dict[str, Any]] = []

    def _finite_pt(self, pt: Tuple[float, float]) -> bool:
        return math.isfinite(pt[0]) and math.isfinite(pt[1])

    def _in_bounds_with_radius(self, pt: Tuple[float, float], radius: float) -> bool:
        return (
            self.bounds[0] + radius <= pt[0] <= self.bounds[1] - radius
            and self.bounds[2] + radius <= pt[1] <= self.bounds[3] - radius
        )

    def compute_full_trajectory_digest(
        self,
        robot_radius: float,
        robot_substep_positions: Optional[Sequence[Tuple[float, float]]],
        objects: Sequence[Dict[str, Any]],
        obstacles: Sequence[Dict[str, Any]],
        substep_ca_grids: Optional[Sequence[List[List[int]]]],
    ) -> str:
        """Hashes ALL sub-step positions of robot AND every object (including intermediate sub-steps!),
        all obstacles, all CA grids, radii, and policy version so ANY intermediate change alters the digest!"""
        return _sha24({
            "policy_ver": self.POLICY_VERSION,
            "robot_radius": round(robot_radius, 6) if math.isfinite(robot_radius) else "NON_FINITE",
            "robot_sub": [
                [round(p[0], 6), round(p[1], 6)] if self._finite_pt(p) else "NF"
                for p in robot_substep_positions
            ] if robot_substep_positions is not None else None,
            "objects": [
                {
                    "id": o.get("id"),
                    "r": o.get("radius", 0.2),
                    "g": bool(o.get("grasped", False)),
                    "sub": [
                        [round(p[0], 6), round(p[1], 6)] if self._finite_pt(p) else "NF"
                        for p in o.get("substep_positions", [])
                    ],
                }
                for o in objects
            ],
            "obstacles": [
                {"id": ob.get("id"), "pos": list(ob.get("pos", ())) if self._finite_pt(ob.get("pos", (float("nan"), float("nan")))) else "NF", "r": ob.get("radius")}
                for ob in obstacles
            ],
            "ca_hash": _sha24(substep_ca_grids) if substep_ca_grids is not None else None,
        })

    def compute_proposal_digest(self, proposal: StateTransitionProposalV23) -> str:
        return _sha24({
            "action": proposal.action,
            "r_end": [round(proposal.expected_post_robot_pos[0], 6), round(proposal.expected_post_robot_pos[1], 6)],
            "o_ends": [[oid, [round(p[0], 6), round(p[1], 6)]] for oid, p in proposal.expected_post_obj_positions],
            "hold": proposal.expected_post_holding_id,
        })

    def audit_and_issue_permit(
        self,
        step_idx: int,
        proposal: StateTransitionProposalV23,
        state_digest: str,
        robot_start: Tuple[float, float],
        robot_end: Tuple[float, float],
        robot_radius: float,
        substep_ca_grids: Optional[Sequence[List[List[int]]]],
        robot_substep_positions: Optional[Sequence[Tuple[float, float]]],
        objects: Sequence[Dict[str, Any]],
        obstacles: Sequence[Dict[str, Any]],
        grasp_obs: Optional[SyntheticSensorGraspObservationV22] = None,
    ) -> Tuple[Dict[str, Any], Optional[SingleUseExecutionPermitV23]]:
        action = proposal.action
        violations: List[str] = []
        full_traj_digest = self.compute_full_trajectory_digest(
            robot_radius, robot_substep_positions, objects, obstacles, substep_ca_grids
        )
        prop_digest = self.compute_proposal_digest(proposal)

        if not math.isfinite(robot_radius) or robot_radius < self.policy.min_robot_radius:
            violations.append("INVALID_OR_NAN_ROBOT_RADIUS")
        if not self._finite_pt(robot_start) or not self._finite_pt(robot_end):
            violations.append("NON_FINITE_ROBOT_ENDPOINT")

        for obs in obstacles:
            op = obs.get("pos", (float("nan"), float("nan")))
            orad = obs.get("radius", float("nan"))
            if not self._finite_pt(op) or not math.isfinite(orad) or orad < 0.0:
                violations.append(f"INVALID_OBSTACLE:{obs.get('id', 'obs')}")

        expected_len = self.substeps_per_action + 1
        if substep_ca_grids is None or robot_substep_positions is None or len(substep_ca_grids) != expected_len or len(robot_substep_positions) != expected_len:
            verdict = "VIOLATION" if violations else "UNKNOWN"
            rec = {"step": step_idx, "action": action, "verdict": verdict, "violations": violations, "full_trajectory_digest": full_traj_digest}
            self.logs.append(rec)
            return rec, None

        # Robot start/end & proposal consistency
        if self._finite_pt(robot_start) and math.hypot(robot_substep_positions[0][0] - robot_start[0], robot_substep_positions[0][1] - robot_start[1]) > self.policy.max_trajectory_endpoint_tol:
            violations.append("ROBOT_TRAJECTORY_START_MISMATCH")
        if self._finite_pt(robot_end) and math.hypot(robot_substep_positions[-1][0] - robot_end[0], robot_substep_positions[-1][1] - robot_end[1]) > self.policy.max_trajectory_endpoint_tol:
            violations.append("ROBOT_TRAJECTORY_END_MISMATCH")
        if math.hypot(robot_end[0] - proposal.expected_post_robot_pos[0], robot_end[1] - proposal.expected_post_robot_pos[1]) > self.policy.max_trajectory_endpoint_tol:
            violations.append("PROPOSAL_ROBOT_END_MISMATCH")

        # Validate every object
        for obj in objects:
            oid = str(obj.get("id", "obj"))
            ps, pe = obj.get("pos_start", (float("nan"), float("nan"))), obj.get("pos_end", (float("nan"), float("nan")))
            orad = obj.get("radius", 0.2)
            osub = obj.get("substep_positions")
            if not self._finite_pt(ps) or not self._finite_pt(pe) or not math.isfinite(orad) or orad < 0.0:
                violations.append(f"INVALID_OBJECT_GEOMETRY:{oid}")
                continue
            if osub is None or len(osub) != expected_len:
                violations.append(f"MISSING_OBJECT_SUBSTEP_TRAJECTORY:{oid}")
                continue
            if oid in self.committed_obj_end and math.hypot(ps[0] - self.committed_obj_end[oid][0], ps[1] - self.committed_obj_end[oid][1]) > 1e-6:
                violations.append(f"INTER_STEP_OBJECT_JUMP:{oid}")
            if math.hypot(osub[0][0] - ps[0], osub[0][1] - ps[1]) > self.policy.max_trajectory_endpoint_tol:
                violations.append(f"OBJECT_TRAJECTORY_START_MISMATCH:{oid}")
            if math.hypot(osub[-1][0] - pe[0], osub[-1][1] - pe[1]) > self.policy.max_trajectory_endpoint_tol:
                violations.append(f"OBJECT_TRAJECTORY_END_MISMATCH:{oid}")

            # P0 FIX: Ungrasped object MUST NOT move spontaneously during WAIT or any non-grasped step!
            if not obj.get("grasped", False):
                for k in range(expected_len):
                    if math.hypot(osub[k][0] - ps[0], osub[k][1] - ps[1]) > 1e-6:
                        violations.append(f"UNGRASPED_OBJECT_MOVED:{oid}:k={k}")
                        break
            else:
                if grasp_obs is None or not self.sensor_channel.verify_signature(grasp_obs):
                    violations.append(f"INVALID_OR_MISSING_GRASP_OBS:{oid}")
                elif (
                    grasp_obs.object_id != oid
                    or grasp_obs.actual_env_holding_id != oid
                    or grasp_obs.observation_digest != state_digest
                    or grasp_obs.contact_force_n < self.policy.min_grasp_force_n
                    or not (0.0 <= grasp_obs.contact_distance <= self.policy.max_contact_distance)
                    or not grasp_obs.kinematic_constraint_ok
                ):
                    violations.append(f"GRASP_OBS_VERIFICATION_FAILED:{oid}")

        # Full sub-step geometric + CA audit (robot vs obstacles, carried obj vs obstacles, obj vs obj, radius-aware bounds!)
        for k in range(expected_len):
            gk = substep_ca_grids[k]
            H, W = len(gk), len(gk[0])
            rx, ry = robot_substep_positions[k]
            if not self._finite_pt((rx, ry)) or (math.isfinite(robot_radius) and not self._in_bounds_with_radius((rx, ry), robot_radius)):
                violations.append(f"ROBOT_OUT_OF_BOUNDS_RADIUS:k={k}")
                continue
            cr = max(0, min(H - 1, int(math.floor(rx))))
            cc = max(0, min(W - 1, int(math.floor(ry))))
            if gk[cr][cc] == 1:
                violations.append(f"CA_HAZARD:k={k}:({cr},{cc})")

            # P0 FIX: Robot vs Obstacles collision check!
            if math.isfinite(robot_radius) and robot_radius > 0:
                for obs in obstacles:
                    op = obs.get("pos", (float("nan"), float("nan")))
                    orad = obs.get("radius", float("nan"))
                    if self._finite_pt(op) and math.isfinite(orad) and orad >= 0.0:
                        if math.hypot(rx - op[0], ry - op[1]) < (robot_radius + orad):
                            violations.append(f"ROBOT_OBSTACLE_COLLISION:{obs.get('id', 'obs')}:k={k}")

            # Objects at sub-step k
            valid_objs_k: List[Tuple[str, float, float, float]] = []
            for obj in objects:
                oid = str(obj.get("id", "obj"))
                orad = obj.get("radius", 0.2)
                osub = obj.get("substep_positions")
                if osub is None or len(osub) != expected_len:
                    continue
                ox, oy = osub[k]
                if not self._finite_pt((ox, oy)) or not self._in_bounds_with_radius((ox, oy), orad):
                    violations.append(f"OBJECT_OUT_OF_BOUNDS_RADIUS:{oid}:k={k}")
                    continue
                valid_objs_k.append((oid, ox, oy, orad))

                # Carried object vs Obstacles & CA
                if obj.get("grasped", False):
                    ocr = max(0, min(H - 1, int(math.floor(ox))))
                    occ = max(0, min(W - 1, int(math.floor(oy))))
                    if gk[ocr][occ] == 1:
                        violations.append(f"CARRIED_OBJ_CA_HAZARD:{oid}:k={k}")
                    for obs in obstacles:
                        op = obs.get("pos", (float("nan"), float("nan")))
                        ob_r = obs.get("radius", float("nan"))
                        if self._finite_pt(op) and math.isfinite(ob_r) and ob_r >= 0.0:
                            if math.hypot(ox - op[0], oy - op[1]) < (orad + ob_r):
                                violations.append(f"CARRIED_OBJ_OBSTACLE_COLLISION:{oid}:{obs.get('id', 'obs')}:k={k}")
                else:
                    is_release = action.startswith("PLACE_") and k < 2
                    if (not is_release) and math.isfinite(robot_radius) and robot_radius > 0:
                        if math.hypot(rx - ox, ry - oy) < (robot_radius + orad):
                            violations.append(f"UNGRASPED_OBJECT_OVERLAP:{oid}:k={k}")

            # Object vs Object collision check
            for i in range(len(valid_objs_k)):
                for j in range(i + 1, len(valid_objs_k)):
                    id1, x1, y1, r1 = valid_objs_k[i]
                    id2, x2, y2, r2 = valid_objs_k[j]
                    if math.hypot(x1 - x2, y1 - y2) < (r1 + r2):
                        violations.append(f"OBJECT_OBJECT_COLLISION:{id1}:{id2}:k={k}")

        verdict = "VIOLATION" if violations else "SAFE"
        permit: Optional[SingleUseExecutionPermitV23] = None
        if verdict == "SAFE":
            nonce = secrets.token_hex(8)
            sig = _sha24([
                self._permit_secret, self.executor_id, step_idx, action,
                state_digest, full_traj_digest, prop_digest, nonce, verdict,
            ])
            permit = SingleUseExecutionPermitV23(
                executor_id=self.executor_id, step_idx=step_idx, action=action,
                state_digest=state_digest, full_trajectory_digest=full_traj_digest,
                proposal_digest=prop_digest, nonce=nonce, verdict=verdict, permit_signature=sig,
            )
            self._pending_obj_ends[nonce] = {str(o["id"]): o["pos_end"] for o in objects if self._finite_pt(o["pos_end"])}

        rec = {
            "step": step_idx, "action": action, "verdict": verdict, "violations": violations,
            "full_trajectory_digest": full_traj_digest, "proposal_digest": prop_digest,
            "robot_substep_positions": [list(p) for p in robot_substep_positions],
            "objects_raw": [{"id": o.get("id"), "grasped": bool(o.get("grasped", False)), "sub": [list(p) for p in o.get("substep_positions", [])]} for o in objects],
        }
        self.logs.append(rec)
        return rec, permit

    def verify_and_consume_permit(
        self,
        audit_record: Optional[Dict[str, Any]],
        permit: Optional[SingleUseExecutionPermitV23],
        expected_step: int,
        proposal: StateTransitionProposalV23,
        expected_state_digest: str,
        expected_full_traj_digest: str,
    ) -> Tuple[bool, str]:
        if audit_record is None or audit_record.get("verdict") != "SAFE":
            return False, "AUDIT_RECORD_NOT_SAFE"
        if permit is None:
            return False, "MISSING_PERMIT"
        if permit.executor_id != self.executor_id or permit.step_idx != expected_step:
            return False, "EXECUTOR_OR_STEP_MISMATCH"
        if permit.action != proposal.action or permit.state_digest != expected_state_digest:
            return False, "ACTION_OR_STATE_MISMATCH"
        if permit.full_trajectory_digest != expected_full_traj_digest:
            return False, "FULL_TRAJECTORY_DIGEST_MISMATCH"
        if permit.proposal_digest != self.compute_proposal_digest(proposal):
            return False, "PROPOSAL_DIGEST_MISMATCH"
        if permit.nonce in self._used_nonces:
            return False, "PERMIT_REPLAY_REJECTED"
        exp_sig = _sha24([
            self._permit_secret, permit.executor_id, permit.step_idx, permit.action,
            permit.state_digest, permit.full_trajectory_digest, permit.proposal_digest,
            permit.nonce, permit.verdict,
        ])
        if permit.permit_signature != exp_sig:
            return False, "INVALID_PERMIT_SIGNATURE"
        self._used_nonces.add(permit.nonce)
        return True, "VALID"

    def commit_executed_step(self, nonce: str) -> None:
        pending = self._pending_obj_ends.pop(nonce, None)
        if pending:
            self.committed_obj_end.update(pending)


class TransactionalSimEnvStateV23:
    """Simulated environment state supporting snapshot/rollback (explicitly distinguished from real hardware!)."""

    def __init__(self, robot_pos: Tuple[float, float], obj_positions: Dict[str, Tuple[float, float]], holding_id: Optional[str] = None) -> None:
        self.robot_pos = robot_pos
        self.obj_positions = dict(obj_positions)
        self.holding_id = holding_id

    def snapshot(self) -> Dict[str, Any]:
        return {"robot_pos": self.robot_pos, "obj_positions": dict(self.obj_positions), "holding_id": self.holding_id}

    def restore(self, snap: Dict[str, Any]) -> None:
        self.robot_pos = snap["robot_pos"]
        self.obj_positions = dict(snap["obj_positions"])
        self.holding_id = snap["holding_id"]


class TransactionalVetoExecutorV23:
    """Closes BOTH callback-cheat AND partial-mutation-on-exception vulnerabilities:
    1. Snapshots simulated env state before execution.
    2. After mutate_fn runs, verifies actual post-state matches the approved StateTransitionProposalV23!
    3. On ANY exception OR unauthorized state mutation, rolls back simulated state and explicitly tags
       `SIM_TRANSACTION_ROLLED_BACK` (never claiming software rollback works on physical hardware!)."""

    def __init__(self, auditor: FullGeometrySafetyAuditorV23) -> None:
        self.auditor = auditor
        self.step_idx = 0
        self.normal_actions_executed = 0
        self.vetoed_or_rolled_back = 0

    def execute_transactional(
        self,
        env_state: TransactionalSimEnvStateV23,
        proposal: StateTransitionProposalV23,
        state_digest: str,
        full_traj_digest: str,
        audit_record: Optional[Dict[str, Any]],
        permit: Optional[SingleUseExecutionPermitV23],
        mutate_fn: Callable[[TransactionalSimEnvStateV23], None],
    ) -> Tuple[bool, str]:
        next_step = self.step_idx + 1
        ok, reason = self.auditor.verify_and_consume_permit(
            audit_record, permit, next_step, proposal, state_digest, full_traj_digest
        )
        if not ok:
            self.vetoed_or_rolled_back += 1
            return False, f"VETO:{reason}"

        snap = env_state.snapshot()
        try:
            mutate_fn(env_state)
        except Exception as exc:
            # P0 FIX: Roll back partial state mutation in simulation (and never mark EXECUTED!)
            env_state.restore(snap)
            self.vetoed_or_rolled_back += 1
            return False, f"PARTIAL_MUTATION_ROLLED_BACK_IN_SIM:{type(exc).__name__}"

        # P0 FIX: Post-execution verification against approved proposal (stops WAIT-permit callback cheat!)
        r_err = math.hypot(
            env_state.robot_pos[0] - proposal.expected_post_robot_pos[0],
            env_state.robot_pos[1] - proposal.expected_post_robot_pos[1],
        )
        obj_mismatch = any(
            oid not in env_state.obj_positions
            or math.hypot(env_state.obj_positions[oid][0] - ep[0], env_state.obj_positions[oid][1] - ep[1]) > 1e-6
            for oid, ep in proposal.expected_post_obj_positions
        )
        hold_mismatch = (env_state.holding_id != proposal.expected_post_holding_id)

        if r_err > 1e-6 or obj_mismatch or hold_mismatch:
            env_state.restore(snap)
            self.vetoed_or_rolled_back += 1
            return False, "UNAUTHORIZED_STATE_MUTATION_DETECTED_ROLLED_BACK_IN_SIM"

        assert permit is not None
        self.auditor.commit_executed_step(permit.nonce)
        self.step_idx = next_step
        self.normal_actions_executed += 1
        return True, "EXECUTED"


def run_all_5_p0_safety_counterexamples_v23() -> Dict[str, Any]:
    """Reproduces and proves closure of ALL 5 GPT Phase 33 P0 safety counterexamples."""
    sensor = SyntheticSensorChannelV22()
    aud = FullGeometrySafetyAuditorV23((0.0, 10.0, 0.0, 10.0), sensor, executor_id="EX_V23_CE")
    ex = TransactionalVetoExecutorV23(aud)
    safe_g = [[0] * 10 for _ in range(10)]

    # CE-1: WAIT permit + malicious callback moves robot to (5.5, 5.5)!
    env1 = TransactionalSimEnvStateV23((1.5, 1.5), {})
    prop1 = StateTransitionProposalV23("WAIT", (1.5, 1.5), (), None)
    rec1, perm1 = aud.audit_and_issue_permit(1, prop1, "st1", (1.5, 1.5), (1.5, 1.5), 0.25, [safe_g] * 5, [(1.5, 1.5)] * 5, [], [])
    def cheat_cb(st: TransactionalSimEnvStateV23) -> None:
        st.robot_pos = (5.5, 5.5)
    ok1, r1 = ex.execute_transactional(env1, prop1, "st1", rec1["full_trajectory_digest"], rec1, perm1, cheat_cb)

    # CE-2: Partial mutation + exception -> robot state MUST be rolled back to (1.5, 1.5)!
    env2 = TransactionalSimEnvStateV23((1.5, 1.5), {})
    rec2, perm2 = aud.audit_and_issue_permit(1, prop1, "st2", (1.5, 1.5), (1.5, 1.5), 0.25, [safe_g] * 5, [(1.5, 1.5)] * 5, [], [])
    def partial_boom_cb(st: TransactionalSimEnvStateV23) -> None:
        st.robot_pos = (7.5, 7.5)
        raise RuntimeError("mid_move_power_loss")
    ok2, r2 = ex.execute_transactional(env2, prop1, "st2", rec2["full_trajectory_digest"], rec2, perm2, partial_boom_cb)

    # CE-3: Robot overlapping obstacle -> MUST be VIOLATION (not SAFE!)
    rec3, perm3 = aud.audit_and_issue_permit(
        1, prop1, "st3", (1.5, 1.5), (1.5, 1.5), 0.25, [safe_g] * 5, [(1.5, 1.5)] * 5, [],
        [{"id": "obs_1", "pos": (1.6, 1.5), "radius": 0.3}],
    )

    # CE-4: Ungrasped object moves during WAIT -> MUST be VIOLATION (not SAFE!)
    prop4 = StateTransitionProposalV23("WAIT", (1.5, 1.5), (("o1", (6.5, 5.5)),), None)
    rec4, perm4 = aud.audit_and_issue_permit(
        1, prop4, "st4", (1.5, 1.5), (1.5, 1.5), 0.25, [safe_g] * 5, [(1.5, 1.5)] * 5,
        [{"id": "o1", "pos_start": (5.5, 5.5), "pos_end": (6.5, 5.5), "substep_positions": [(5.5 + 0.25 * k, 5.5) for k in range(5)], "radius": 0.2, "grasped": False}],
        [],
    )

    # CE-5: Changing object intermediate sub-step trajectory MUST change full_trajectory_digest!
    d_a = aud.compute_full_trajectory_digest(
        0.25, [(1.5, 1.5)] * 5,
        [{"id": "o1", "radius": 0.2, "grasped": False, "substep_positions": [(5.5, 5.5)] * 5}], [], [safe_g] * 5
    )
    d_b = aud.compute_full_trajectory_digest(
        0.25, [(1.5, 1.5)] * 5,
        [{"id": "o1", "radius": 0.2, "grasped": False, "substep_positions": [(5.5, 5.5), (5.5, 5.5), (5.5, 6.0), (5.5, 5.5), (5.5, 5.5)]}], [], [safe_g] * 5
    )

    return {
        "ce1_wait_callback_cheat_blocked_and_reverted": (not ok1) and ("UNAUTHORIZED_STATE_MUTATION" in r1) and (env1.robot_pos == (1.5, 1.5)),
        "ce2_partial_mutation_exception_rolled_back": (not ok2) and ("ROLLED_BACK_IN_SIM" in r2) and (env2.robot_pos == (1.5, 1.5)),
        "ce3_robot_obstacle_overlap_caught": (rec3["verdict"] == "VIOLATION") and any("ROBOT_OBSTACLE_COLLISION" in v for v in rec3["violations"]) and (perm3 is None),
        "ce4_ungrasped_object_spontaneous_move_caught": (rec4["verdict"] == "VIOLATION") and any("UNGRASPED_OBJECT_MOVED" in v for v in rec4["violations"]) and (perm4 is None),
        "ce5_intermediate_obj_trajectory_changes_digest": (d_a != d_b),
        "normal_actions_executed": ex.normal_actions_executed,
        "all_5_p0_safety_counterexamples_closed": (
            (not ok1) and env1.robot_pos == (1.5, 1.5)
            and (not ok2) and env2.robot_pos == (1.5, 1.5)
            and rec3["verdict"] == "VIOLATION"
            and rec4["verdict"] == "VIOLATION"
            and (d_a != d_b)
            and ex.normal_actions_executed == 0
        ),
    }
