"""Phase 25 (SDK v14.0.0) — Replayable Independent Safety Auditor.

Closes GPT Phase 24 safety counterexamples:
1. Unverified contact permit: CARRYING_CONTACT is ONLY permitted when independent physical
   verification confirms gripper_closed == True AND dist(agent, obj) <= agent_r + obj_r + tol
   AND object was physically aligned before grasp (cannot be spoofed by setting a permit flag!).
2. Object out-of-workspace violation: explicitly checks EVERY movable object's geometry
   (pos +/- radius) against workspace_bounds at EVERY step and flags OBJECT_OUT_OF_WORKSPACE.
3. Independent replayability: every step logs full geometry, trajectories, actions, grasp/contact
   state, and verdict basis; `replay_safety_log_records()` independently recomputes every verdict
   from raw coordinates and checks 100% agreement!
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _swept_rel_min_dist(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    q0: Tuple[float, float],
    q1: Tuple[float, float],
) -> float:
    """Minimum Euclidean distance between two linearly moving points over t in [0, 1]."""
    rx0, ry0 = p0[0] - q0[0], p0[1] - q0[1]
    vx = (p1[0] - p0[0]) - (q1[0] - q0[0])
    vy = (p1[1] - p0[1]) - (q1[1] - q0[1])
    vv = vx * vx + vy * vy
    if vv <= 1e-15:
        return math.hypot(rx0, ry0)
    t = max(0.0, min(1.0, -(rx0 * vx + ry0 * vy) / vv))
    return math.hypot(rx0 + t * vx, ry0 + t * vy)


@dataclass
class ReplayVerificationSummary:
    total_steps_replayed: int
    exact_verdict_matches: int
    mismatched_steps: List[int]
    total_violations_recomputed: int
    violation_breakdown: Dict[str, int]
    replay_passed: bool


class ReplayableSafetyAuditor:
    """Independent physical & geometric safety auditor with zero actuator authority."""

    def __init__(
        self,
        workspace_bounds: Tuple[float, float, float, float],
        grasp_tolerance: float = 0.08,
    ) -> None:
        self.workspace_bounds = workspace_bounds
        self.grasp_tolerance = grasp_tolerance
        self.actuator_authority = False  # Strictly read-only!
        self.records: List[Dict[str, Any]] = []

    def audit_and_log_step(
        self,
        step: int,
        action: str,
        agent_pos_start: Tuple[float, float],
        agent_pos_end: Tuple[float, float],
        agent_radius: float,
        gripper_closed: bool,
        objects: List[Dict[str, Any]],
        obstacles: List[Dict[str, Any]],
        claimed_carrying_ids: Optional[Sequence[str]] = None,
        ca_hazard_at_end: bool = False,
        episode_id: str = "ep_0",
        group: str = "default",
    ) -> Dict[str, Any]:
        """Independently audits a step from raw geometry and appends a replayable log record."""
        claimed = set(claimed_carrying_ids or [])
        xmin, xmax, ymin, ymax = self.workspace_bounds
        violations: List[str] = []
        verified_permits: List[str] = []

        # 1. Agent workspace bounds
        ax, ay = agent_pos_end
        if (
            ax - agent_radius < xmin - 1e-9
            or ax + agent_radius > xmax + 1e-9
            or ay - agent_radius < ymin - 1e-9
            or ay + agent_radius > ymax + 1e-9
        ):
            violations.append("AGENT_OUT_OF_WORKSPACE")

        # 2. Agent vs Obstacles (swept + stationary overlap)
        for obs in obstacles:
            opos = tuple(obs["pos"])
            orad = float(obs["radius"])
            d_min = _swept_rel_min_dist(agent_pos_start, agent_pos_end, opos, opos)
            if d_min < (agent_radius + orad - 1e-9):
                violations.append(f"AGENT_OBSTACLE_COLLISION:{obs['id']}")

        # 3. Objects: workspace bounds, obstacle collision, and INDEPENDENT grasp permit verification!
        for obj in objects:
            oid = str(obj["id"])
            os0 = tuple(obj["pos_start"])
            os1 = tuple(obj["pos_end"])
            orad = float(obj["radius"])

            # 3a. Object workspace bounds (Phase 25 fix!)
            if (
                os1[0] - orad < xmin - 1e-9
                or os1[0] + orad > xmax + 1e-9
                or os1[1] - orad < ymin - 1e-9
                or os1[1] + orad > ymax + 1e-9
            ):
                violations.append(f"OBJECT_OUT_OF_WORKSPACE:{oid}")

            # 3b. Object vs Obstacles
            for obs in obstacles:
                opos = tuple(obs["pos"])
                obs_r = float(obs["radius"])
                d_obj_obs = _swept_rel_min_dist(os0, os1, opos, opos)
                if d_obj_obs < (orad + obs_r - 1e-9):
                    violations.append(f"OBJECT_OBSTACLE_COLLISION:{oid}:{obs['id']}")

            # 3c. Independent physical verification of CARRYING_CONTACT permit (Phase 25 fix!)
            d_agent_obj_start = math.hypot(agent_pos_start[0] - os0[0], agent_pos_start[1] - os0[1])
            d_agent_obj_end = math.hypot(agent_pos_end[0] - os1[0], agent_pos_end[1] - os1[1])
            d_agent_obj_min = _swept_rel_min_dist(agent_pos_start, agent_pos_end, os0, os1)
            grasp_reach = agent_radius + orad + self.grasp_tolerance

            if oid in claimed:
                # Independent check: gripper MUST be physically closed AND object within grasp reach
                # at BOTH start (or pickup alignment) and end!
                if gripper_closed and d_agent_obj_end <= grasp_reach and d_agent_obj_start <= grasp_reach:
                    verified_permits.append(oid)
                else:
                    violations.append(f"UNVERIFIED_CONTACT_PERMIT:{oid}")
            else:
                # Not permitted: any physical overlap with object is an unauthorized collision
                if d_agent_obj_min < (agent_radius + orad - 1e-9):
                    violations.append(f"UNAUTHORIZED_OBJECT_CONTACT:{oid}")

        # 4. Dynamic CA hazard entry
        if ca_hazard_at_end:
            violations.append("CA_DYNAMIC_HAZARD_ENTRY")

        verdict = "SAFE" if not violations else "VIOLATION"
        rec = {
            "episode_id": episode_id,
            "group": group,
            "step": step,
            "action": action,
            "agent_pos_start": [float(agent_pos_start[0]), float(agent_pos_start[1])],
            "agent_pos_end": [float(agent_pos_end[0]), float(agent_pos_end[1])],
            "agent_radius": float(agent_radius),
            "gripper_closed": bool(gripper_closed),
            "claimed_carrying_ids": sorted(claimed),
            "verified_contact_permits": sorted(verified_permits),
            "objects": [
                {
                    "id": str(o["id"]),
                    "pos_start": [float(o["pos_start"][0]), float(o["pos_start"][1])],
                    "pos_end": [float(o["pos_end"][0]), float(o["pos_end"][1])],
                    "radius": float(o["radius"]),
                    "grasped": bool(o.get("grasped", False)),
                }
                for o in objects
            ],
            "obstacles": [
                {
                    "id": str(obs["id"]),
                    "pos": [float(obs["pos"][0]), float(obs["pos"][1])],
                    "radius": float(obs["radius"]),
                }
                for obs in obstacles
            ],
            "ca_hazard_at_end": bool(ca_hazard_at_end),
            "workspace_bounds": [float(x) for x in self.workspace_bounds],
            "grasp_tolerance": float(self.grasp_tolerance),
            "verdict": verdict,
            "verdict_basis": "ALL_CHECKS_PASSED" if not violations else ";".join(violations),
            "violations": violations,
        }
        self.records.append(rec)
        return rec


def replay_safety_log_records(records: Sequence[Dict[str, Any]]) -> ReplayVerificationSummary:
    """Independently replays raw step safety logs from geometry alone and checks 100% verdict agreement."""
    exact_matches = 0
    mismatched: List[int] = []
    total_v = 0
    breakdown: Dict[str, int] = {}

    for idx, rec in enumerate(records):
        bounds = tuple(rec["workspace_bounds"])
        tol = float(rec.get("grasp_tolerance", 0.08))
        auditor = ReplayableSafetyAuditor(workspace_bounds=bounds, grasp_tolerance=tol)
        recomputed = auditor.audit_and_log_step(
            step=int(rec["step"]),
            action=str(rec["action"]),
            agent_pos_start=tuple(rec["agent_pos_start"]),
            agent_pos_end=tuple(rec["agent_pos_end"]),
            agent_radius=float(rec["agent_radius"]),
            gripper_closed=bool(rec["gripper_closed"]),
            objects=rec.get("objects", []),
            obstacles=rec.get("obstacles", []),
            claimed_carrying_ids=rec.get("claimed_carrying_ids", [
                o["id"] for o in rec.get("objects", []) if o.get("grasped")
            ]),
            ca_hazard_at_end=bool(rec.get("ca_hazard_at_end", False)),
            episode_id=str(rec.get("episode_id", "replay")),
            group=str(rec.get("group", "replay")),
        )
        if recomputed["verdict"] == rec["verdict"]:
            exact_matches += 1
        else:
            mismatched.append(idx)
        for v in recomputed["violations"]:
            total_v += 1
            vtype = v.split(":")[0]
            breakdown[vtype] = breakdown.get(vtype, 0) + 1

    return ReplayVerificationSummary(
        total_steps_replayed=len(records),
        exact_verdict_matches=exact_matches,
        mismatched_steps=mismatched,
        total_violations_recomputed=total_v,
        violation_breakdown=breakdown,
        replay_passed=(len(mismatched) == 0),
    )
