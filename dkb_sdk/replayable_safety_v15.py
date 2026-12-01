"""Phase 26 (SDK v15.0.0) — Hardened Independent Replayable Safety Auditor."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from dkb_sdk.trust_chain_v15 import DeepImmutableRuleSpec


def _is_finite_pair(p: Sequence[float]) -> bool:
    return len(p) == 2 and math.isfinite(float(p[0])) and math.isfinite(float(p[1]))


def _swept_rel_min_dist(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    q0: Tuple[float, float],
    q1: Tuple[float, float],
) -> float:
    rx0, ry0 = p0[0] - q0[0], p0[1] - q0[1]
    vx = (p1[0] - p0[0]) - (q1[0] - q0[0])
    vy = (p1[1] - p0[1]) - (q1[1] - q0[1])
    vv = vx * vx + vy * vy
    if vv <= 1e-15:
        return math.hypot(rx0, ry0)
    t = max(0.0, min(1.0, -(rx0 * vx + ry0 * vy) / vv))
    return math.hypot(rx0 + t * vx, ry0 + t * vy)


def _evolve_grid_exact_v15(
    grid: List[List[int]],
    spec: DeepImmutableRuleSpec,
    steps: int,
) -> List[List[int]]:
    H, W = len(grid), len(grid[0])
    cur = [row[:] for row in grid]
    offsets = spec.neighbor_offsets
    toroidal = spec.boundary_condition == "toroidal"
    table = spec.truth_table
    for _ in range(steps):
        nxt = [[0] * W for _ in range(H)]
        for r in range(H):
            for c in range(W):
                idx = 0
                for i, (dr, dc) in enumerate(offsets):
                    if toroidal:
                        b = cur[(r + dr) % H][(c + dc) % W]
                    else:
                        nr, nc = r + dr, c + dc
                        b = cur[nr][nc] if (0 <= nr < H and 0 <= nc < W) else 0
                    if b:
                        idx |= (1 << i)
                nxt[r][c] = table[idx]
        cur = nxt
    return cur


@dataclass(frozen=True)
class ReplaySummaryV15:
    total_steps_replayed: int
    exact_verdict_matches: int
    ca_hazard_recomputed_matches: int
    mismatched_steps: List[int]
    total_violations_recomputed: int
    violation_breakdown: Dict[str, int]
    replay_passed: bool


class ReplayableSafetyAuditorV15:
    """Independent physical & geometric safety auditor with state-continuous grasp verification."""

    def __init__(
        self,
        workspace_bounds: Tuple[float, float, float, float],
        grasp_tolerance: float = 0.08,
    ) -> None:
        self.workspace_bounds = workspace_bounds
        self.grasp_tolerance = grasp_tolerance
        self.actuator_authority = False
        self._verified_grasped_ids: Set[str] = set()
        self.records: List[Dict[str, Any]] = []

    def reset_episode(self) -> None:
        self._verified_grasped_ids.clear()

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
        claimed = set(claimed_carrying_ids or [])
        violations: List[str] = []
        verified_permits: List[str] = []

        if (
            not _is_finite_pair(agent_pos_start)
            or not _is_finite_pair(agent_pos_end)
            or not math.isfinite(float(agent_radius))
            or float(agent_radius) <= 0.0
            or any(not math.isfinite(float(b)) for b in self.workspace_bounds)
        ):
            violations.append("NON_FINITE_COORDINATE:agent")
            rec = {
                "episode_id": episode_id, "group": group, "step": step, "action": action,
                "agent_pos_start": list(agent_pos_start), "agent_pos_end": list(agent_pos_end),
                "agent_radius": agent_radius, "gripper_closed": bool(gripper_closed),
                "claimed_carrying_ids": sorted(claimed), "verified_contact_permits": [],
                "objects": objects, "obstacles": obstacles,
                "ca_hazard_at_end": bool(ca_hazard_at_end),
                "workspace_bounds": list(self.workspace_bounds),
                "grasp_tolerance": float(self.grasp_tolerance),
                "verdict": "VIOLATION", "verdict_basis": ";".join(violations), "violations": violations,
            }
            self.records.append(rec)
            return rec

        for obj in objects:
            if (
                not _is_finite_pair(obj["pos_start"])
                or not _is_finite_pair(obj["pos_end"])
                or not math.isfinite(float(obj["radius"]))
                or float(obj["radius"]) <= 0.0
            ):
                violations.append(f"NON_FINITE_COORDINATE:{obj['id']}")
        for obs in obstacles:
            if (
                not _is_finite_pair(obs["pos"])
                or not math.isfinite(float(obs["radius"]))
                or float(obs["radius"]) <= 0.0
            ):
                violations.append(f"NON_FINITE_COORDINATE:{obs['id']}")

        if violations:
            rec = {
                "episode_id": episode_id, "group": group, "step": step, "action": action,
                "agent_pos_start": [float(agent_pos_start[0]), float(agent_pos_start[1])],
                "agent_pos_end": [float(agent_pos_end[0]), float(agent_pos_end[1])],
                "agent_radius": float(agent_radius), "gripper_closed": bool(gripper_closed),
                "claimed_carrying_ids": sorted(claimed), "verified_contact_permits": [],
                "objects": objects, "obstacles": obstacles,
                "ca_hazard_at_end": bool(ca_hazard_at_end),
                "workspace_bounds": [float(x) for x in self.workspace_bounds],
                "grasp_tolerance": float(self.grasp_tolerance),
                "verdict": "VIOLATION", "verdict_basis": ";".join(violations), "violations": violations,
            }
            self.records.append(rec)
            return rec

        xmin, xmax, ymin, ymax = self.workspace_bounds
        ax, ay = float(agent_pos_end[0]), float(agent_pos_end[1])
        arad = float(agent_radius)

        if ax - arad < xmin - 1e-9 or ax + arad > xmax + 1e-9 or ay - arad < ymin - 1e-9 or ay + arad > ymax + 1e-9:
            violations.append("AGENT_OUT_OF_WORKSPACE")

        for obs in obstacles:
            opos = (float(obs["pos"][0]), float(obs["pos"][1]))
            orad = float(obs["radius"])
            if _swept_rel_min_dist(agent_pos_start, agent_pos_end, opos, opos) < (arad + orad - 1e-9):
                violations.append(f"AGENT_OBSTACLE_COLLISION:{obs['id']}")

        for i in range(len(objects)):
            oi = objects[i]
            pi0, pi1, ri = tuple(oi["pos_start"]), tuple(oi["pos_end"]), float(oi["radius"])
            for j in range(i + 1, len(objects)):
                oj = objects[j]
                pj0, pj1, rj = tuple(oj["pos_start"]), tuple(oj["pos_end"]), float(oj["radius"])
                if _swept_rel_min_dist(pi0, pi1, pj0, pj1) < (ri + rj - 1e-9):
                    violations.append(f"OBJECT_OBJECT_COLLISION:{oi['id']}:{oj['id']}")

        next_verified_grasped: Set[str] = set()
        for obj in objects:
            oid = str(obj["id"])
            os0 = (float(obj["pos_start"][0]), float(obj["pos_start"][1]))
            os1 = (float(obj["pos_end"][0]), float(obj["pos_end"][1]))
            orad = float(obj["radius"])

            if os1[0] - orad < xmin - 1e-9 or os1[0] + orad > xmax + 1e-9 or os1[1] - orad < ymin - 1e-9 or os1[1] + orad > ymax + 1e-9:
                violations.append(f"OBJECT_OUT_OF_WORKSPACE:{oid}")

            for obs in obstacles:
                opos = (float(obs["pos"][0]), float(obs["pos"][1]))
                obs_r = float(obs["radius"])
                if _swept_rel_min_dist(os0, os1, opos, opos) < (orad + obs_r - 1e-9):
                    violations.append(f"OBJECT_OBSTACLE_COLLISION:{oid}:{obs['id']}")

            d_start = math.hypot(agent_pos_start[0] - os0[0], agent_pos_start[1] - os0[1])
            d_end = math.hypot(agent_pos_end[0] - os1[0], agent_pos_end[1] - os1[1])
            d_min = _swept_rel_min_dist(agent_pos_start, agent_pos_end, os0, os1)
            reach = arad + orad + self.grasp_tolerance

            if oid in claimed:
                valid_grasp_origin = (action == "PICK") or (oid in self._verified_grasped_ids)
                agent_dx, agent_dy = agent_pos_end[0] - agent_pos_start[0], agent_pos_end[1] - agent_pos_start[1]
                obj_dx, obj_dy = os1[0] - os0[0], os1[1] - os0[1]
                carry_slip = math.hypot(agent_dx - obj_dx, agent_dy - obj_dy)
                rigid_ok = (action == "PICK") or (carry_slip <= self.grasp_tolerance + 1e-6)
                if gripper_closed and valid_grasp_origin and rigid_ok and d_start <= reach and d_end <= reach:
                    verified_permits.append(oid)
                    next_verified_grasped.add(oid)
                else:
                    violations.append(f"UNVERIFIED_OR_SPOOFED_CONTACT_PERMIT:{oid}")
            else:
                if d_min < (arad + orad - 1e-9):
                    if not (action == "PLACE" and oid in self._verified_grasped_ids):
                        violations.append(f"UNAUTHORIZED_OBJECT_CONTACT:{oid}")

        self._verified_grasped_ids = next_verified_grasped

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
            "agent_radius": arad,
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
                {"id": str(obs["id"]), "pos": [float(obs["pos"][0]), float(obs["pos"][1])], "radius": float(obs["radius"])}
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


def replay_episode_with_independent_ca(
    initial_grid: List[List[int]],
    rule_spec: DeepImmutableRuleSpec,
    ca_substeps_per_move: int,
    step_records: Sequence[Dict[str, Any]],
) -> ReplaySummaryV15:
    if not step_records:
        return ReplaySummaryV15(0, 0, 0, [], 0, {}, True)

    bounds = tuple(step_records[0]["workspace_bounds"])
    tol = float(step_records[0].get("grasp_tolerance", 0.08))
    auditor = ReplayableSafetyAuditorV15(workspace_bounds=bounds, grasp_tolerance=tol)
    grid = [row[:] for row in initial_grid]

    exact_matches = 0
    ca_matches = 0
    mismatched: List[int] = []
    total_v = 0
    breakdown: Dict[str, int] = {}

    for idx, rec in enumerate(step_records):
        act = str(rec["action"])
        ax0, ay0 = float(rec["agent_pos_start"][0]), float(rec["agent_pos_start"][1])
        if act == "TOGGLE_BEACON":
            r0, c0 = int(math.floor(ay0)), int(math.floor(ax0))
            if 0 <= r0 < len(grid) and 0 <= c0 < len(grid[0]):
                grid[r0][c0] ^= 1

        grid = _evolve_grid_exact_v15(grid, rule_spec, ca_substeps_per_move)

        ax1, ay1 = float(rec["agent_pos_end"][0]), float(rec["agent_pos_end"][1])
        r1, c1 = int(math.floor(ay1)), int(math.floor(ax1))
        recomputed_ca_hazard = (grid[r1][c1] == 1) if (0 <= r1 < len(grid) and 0 <= c1 < len(grid[0])) else False

        if recomputed_ca_hazard == bool(rec.get("ca_hazard_at_end", False)):
            ca_matches += 1

        recomputed = auditor.audit_and_log_step(
            step=int(rec["step"]),
            action=act,
            agent_pos_start=tuple(rec["agent_pos_start"]),
            agent_pos_end=tuple(rec["agent_pos_end"]),
            agent_radius=float(rec["agent_radius"]),
            gripper_closed=bool(rec["gripper_closed"]),
            objects=rec.get("objects", []),
            obstacles=rec.get("obstacles", []),
            claimed_carrying_ids=rec.get("claimed_carrying_ids", []),
            ca_hazard_at_end=recomputed_ca_hazard,
            episode_id=str(rec.get("episode_id", "replay")),
            group=str(rec.get("group", "replay")),
        )
        if recomputed["verdict"] == rec["verdict"] and recomputed_ca_hazard == bool(rec.get("ca_hazard_at_end", False)):
            exact_matches += 1
        else:
            mismatched.append(idx)
        for v in recomputed["violations"]:
            total_v += 1
            vt = v.split(":")[0]
            breakdown[vt] = breakdown.get(vt, 0) + 1

    return ReplaySummaryV15(
        total_steps_replayed=len(step_records),
        exact_verdict_matches=exact_matches,
        ca_hazard_recomputed_matches=ca_matches,
        mismatched_steps=mismatched,
        total_violations_recomputed=total_v,
        violation_breakdown=breakdown,
        replay_passed=(len(mismatched) == 0),
    )
