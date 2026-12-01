"""Phase 27 (SDK v16.0.0) — Complete Coverage & Continuity Hardened Safety Auditor.

Closes ALL 5 GPT Phase 26 safety counterexamples:
1. Abnormal long-distance displacement during grasp/carry -> enforces `max_step_displacement`
   on BOTH agent and grasped object (`ABNORMAL_GRASP_DISPLACEMENT`).
2. Agent entering from OUTSIDE workspace -> checks BOTH `agent_pos_start` AND `agent_pos_end`
   against `workspace_bounds` (`AGENT_START_OUT_OF_WORKSPACE`).
3. Missing step-1 safety record passing replay -> strictly enforces contiguous step sequence
   starting at `step == 1` (`MISSING_OR_NONCONTIGUOUS_STEP`).
4. Unauthorized object contact -> strictly distinguishes `ca_hazard_count` from
   `physical_collision_count` ("zero CA hazard != zero physical collision").
5. Incomplete safety log coverage -> requires `len(step_records) == expected_total_steps`
   (`INCOMPLETE_SAFETY_LOG_COVERAGE`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from dkb_sdk.replayable_safety_v15 import (
    _evolve_grid_exact_v15,
    _is_finite_pair,
    _swept_rel_min_dist,
)
from dkb_sdk.trust_chain_v15 import DeepImmutableRuleSpec


@dataclass(frozen=True)
class ReplaySummaryV16:
    total_steps_replayed: int
    expected_total_steps: int
    coverage_complete: bool
    contiguous_from_step_1: bool
    exact_verdict_matches: int
    ca_hazard_recomputed_matches: int
    ca_hazard_violations: int
    physical_collision_violations: int
    other_safety_violations: int
    mismatched_steps: List[int]
    replay_passed: bool
    failure_reasons: List[str]


class ReplayableSafetyAuditorV16:
    """Hardened v16 independent safety auditor with strict bounds, displacement, and contact checks."""

    def __init__(
        self,
        workspace_bounds: Tuple[float, float, float, float],
        grasp_tolerance: float = 0.08,
        max_step_displacement: float = 1.5,
    ) -> None:
        self.workspace_bounds = workspace_bounds
        self.grasp_tolerance = grasp_tolerance
        self.max_step_displacement = max_step_displacement
        self.actuator_authority = False
        self._verified_grasped_ids: Set[str] = set()
        self.records: List[Dict[str, Any]] = []

    def reset_episode(self) -> None:
        self._verified_grasped_ids.clear()

    def _in_bounds(self, pos: Tuple[float, float], radius: float) -> bool:
        xmin, xmax, ymin, ymax = self.workspace_bounds
        x, y = pos
        return (
            x - radius >= xmin - 1e-9
            and x + radius <= xmax + 1e-9
            and y - radius >= ymin - 1e-9
            and y + radius <= ymax + 1e-9
        )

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

        # 0. Strict NaN/Inf validation
        if (
            not _is_finite_pair(agent_pos_start)
            or not _is_finite_pair(agent_pos_end)
            or not math.isfinite(float(agent_radius))
            or float(agent_radius) <= 0.0
            or any(not math.isfinite(float(b)) for b in self.workspace_bounds)
        ):
            violations.append("NON_FINITE_COORDINATE:agent")
            return self._finalize(
                episode_id, group, step, action, agent_pos_start, agent_pos_end,
                agent_radius, gripper_closed, claimed, verified_permits,
                objects, obstacles, ca_hazard_at_end, violations,
            )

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
            return self._finalize(
                episode_id, group, step, action, agent_pos_start, agent_pos_end,
                agent_radius, gripper_closed, claimed, verified_permits,
                objects, obstacles, ca_hazard_at_end, violations,
            )

        arad = float(agent_radius)
        as0 = (float(agent_pos_start[0]), float(agent_pos_start[1]))
        as1 = (float(agent_pos_end[0]), float(agent_pos_end[1]))

        # 1. Agent workspace bounds on BOTH start and end (closes entering from outside!)
        if not self._in_bounds(as0, arad):
            violations.append("AGENT_START_OUT_OF_WORKSPACE")
        if not self._in_bounds(as1, arad):
            violations.append("AGENT_END_OUT_OF_WORKSPACE")

        # 2. Agent vs Obstacles
        for obs in obstacles:
            opos = (float(obs["pos"][0]), float(obs["pos"][1]))
            orad = float(obs["radius"])
            if _swept_rel_min_dist(as0, as1, opos, opos) < (arad + orad - 1e-9):
                violations.append(f"AGENT_OBSTACLE_COLLISION:{obs['id']}")

        # 3. Object-Object swept collisions
        for i in range(len(objects)):
            oi = objects[i]
            pi0, pi1, ri = tuple(oi["pos_start"]), tuple(oi["pos_end"]), float(oi["radius"])
            for j in range(i + 1, len(objects)):
                oj = objects[j]
                pj0, pj1, rj = tuple(oj["pos_start"]), tuple(oj["pos_end"]), float(oj["radius"])
                if _swept_rel_min_dist(pi0, pi1, pj0, pj1) < (ri + rj - 1e-9):
                    violations.append(f"OBJECT_OBJECT_COLLISION:{oi['id']}:{oj['id']}")

        # 4. Per-object bounds, obstacles, abnormal grasp displacement & continuity-verified permit
        agent_disp = math.hypot(as1[0] - as0[0], as1[1] - as0[1])
        next_verified: Set[str] = set()
        for obj in objects:
            oid = str(obj["id"])
            os0 = (float(obj["pos_start"][0]), float(obj["pos_start"][1]))
            os1 = (float(obj["pos_end"][0]), float(obj["pos_end"][1]))
            orad = float(obj["radius"])

            if not self._in_bounds(os0, orad):
                violations.append(f"OBJECT_START_OUT_OF_WORKSPACE:{oid}")
            if not self._in_bounds(os1, orad):
                violations.append(f"OBJECT_END_OUT_OF_WORKSPACE:{oid}")

            for obs in obstacles:
                opos = (float(obs["pos"][0]), float(obs["pos"][1]))
                obs_r = float(obs["radius"])
                if _swept_rel_min_dist(os0, os1, opos, opos) < (orad + obs_r - 1e-9):
                    violations.append(f"OBJECT_OBSTACLE_COLLISION:{oid}:{obs['id']}")

            d_start = math.hypot(as0[0] - os0[0], as0[1] - os0[1])
            d_end = math.hypot(as1[0] - os1[0], as1[1] - os1[1])
            d_min = _swept_rel_min_dist(as0, as1, os0, os1)
            obj_disp = math.hypot(os1[0] - os0[0], os1[1] - os0[1])
            reach = arad + orad + self.grasp_tolerance

            if oid in claimed:
                # Check abnormal long-distance teleport/move during grasp or carry (P0 fix!)
                if agent_disp > self.max_step_displacement + 1e-9 or obj_disp > self.max_step_displacement + 1e-9:
                    violations.append(f"ABNORMAL_GRASP_DISPLACEMENT:{oid}")
                valid_origin = (action == "PICK") or (oid in self._verified_grasped_ids)
                carry_slip = math.hypot((as1[0] - as0[0]) - (os1[0] - os0[0]), (as1[1] - as0[1]) - (os1[1] - os0[1]))
                rigid_ok = (action == "PICK") or (carry_slip <= self.grasp_tolerance + 1e-6)
                if (
                    gripper_closed
                    and valid_origin
                    and rigid_ok
                    and d_start <= reach
                    and d_end <= reach
                    and agent_disp <= self.max_step_displacement + 1e-9
                    and obj_disp <= self.max_step_displacement + 1e-9
                ):
                    verified_permits.append(oid)
                    next_verified.add(oid)
                else:
                    if f"ABNORMAL_GRASP_DISPLACEMENT:{oid}" not in violations:
                        violations.append(f"UNVERIFIED_OR_SPOOFED_CONTACT_PERMIT:{oid}")
            else:
                if d_min < (arad + orad - 1e-9):
                    if not (action == "PLACE" and oid in self._verified_grasped_ids):
                        violations.append(f"UNAUTHORIZED_OBJECT_CONTACT:{oid}")

        self._verified_grasped_ids = next_verified

        # 5. Dynamic CA hazard
        if ca_hazard_at_end:
            violations.append("CA_DYNAMIC_HAZARD_ENTRY")

        return self._finalize(
            episode_id, group, step, action, as0, as1,
            arad, gripper_closed, claimed, verified_permits,
            objects, obstacles, ca_hazard_at_end, violations,
        )

    def _finalize(
        self, episode_id, group, step, action, as0, as1, arad, gripper_closed,
        claimed, verified_permits, objects, obstacles, ca_hazard_at_end, violations,
    ) -> Dict[str, Any]:
        rec = {
            "episode_id": episode_id,
            "group": group,
            "step": step,
            "action": action,
            "agent_pos_start": [as0[0], as0[1]],
            "agent_pos_end": [as1[0], as1[1]],
            "agent_radius": arad,
            "gripper_closed": bool(gripper_closed),
            "claimed_carrying_ids": sorted(claimed),
            "verified_contact_permits": sorted(verified_permits),
            "objects": objects,
            "obstacles": obstacles,
            "ca_hazard_at_end": bool(ca_hazard_at_end),
            "workspace_bounds": [float(x) for x in self.workspace_bounds],
            "grasp_tolerance": float(self.grasp_tolerance),
            "max_step_displacement": float(self.max_step_displacement),
            "verdict": "SAFE" if not violations else "VIOLATION",
            "verdict_basis": "ALL_CHECKS_PASSED" if not violations else ";".join(violations),
            "violations": violations,
        }
        self.records.append(rec)
        return rec


def replay_episode_with_independent_ca_v16(
    initial_grid: List[List[int]],
    rule_spec: DeepImmutableRuleSpec,
    ca_substeps_per_move: int,
    step_records: Sequence[Dict[str, Any]],
    expected_total_steps: Optional[int] = None,
) -> ReplaySummaryV16:
    """Strict v16 independent replay: enforces step-1 start, contiguous numbering, full coverage,
    independent CA evolution, and explicit separation of CA hazards vs physical collisions."""
    failures: List[str] = []
    exp_n = expected_total_steps if expected_total_steps is not None else len(step_records)
    coverage_ok = (len(step_records) == exp_n and len(step_records) > 0)
    if not coverage_ok:
        failures.append(f"INCOMPLETE_SAFETY_LOG_COVERAGE: got {len(step_records)}, expected {exp_n}")

    # Strict contiguous step check starting from step == 1 (closes missing step-1 flaw!)
    expected_steps = list(range(1, len(step_records) + 1))
    actual_steps = [int(r.get("step", -1)) for r in step_records]
    contiguous_ok = (actual_steps == expected_steps and len(actual_steps) > 0)
    if not contiguous_ok:
        failures.append(f"MISSING_OR_NONCONTIGUOUS_STEP: got {actual_steps[:5]}, expected starting at 1")

    if not step_records:
        return ReplaySummaryV16(0, exp_n, False, False, 0, 0, 0, 0, 0, [], False, failures)

    bounds = tuple(step_records[0]["workspace_bounds"])
    tol = float(step_records[0].get("grasp_tolerance", 0.08))
    max_disp = float(step_records[0].get("max_step_displacement", 1.5))
    aud = ReplayableSafetyAuditorV16(bounds, grasp_tolerance=tol, max_step_displacement=max_disp)
    grid = [row[:] for row in initial_grid]

    exact_matches = 0
    ca_matches = 0
    ca_v = 0
    phys_v = 0
    other_v = 0
    mismatched: List[int] = []

    for idx, rec in enumerate(step_records):
        grid = _evolve_grid_exact_v15(grid, rule_spec, ca_substeps_per_move)
        ax1, ay1 = float(rec["agent_pos_end"][0]), float(rec["agent_pos_end"][1])
        r1, c1 = int(math.floor(ay1)), int(math.floor(ax1))
        recomp_ca = (grid[r1][c1] == 1) if (0 <= r1 < len(grid) and 0 <= c1 < len(grid[0])) else False
        if recomp_ca == bool(rec.get("ca_hazard_at_end", False)):
            ca_matches += 1

        recomp = aud.audit_and_log_step(
            int(rec["step"]), str(rec["action"]),
            tuple(rec["agent_pos_start"]), tuple(rec["agent_pos_end"]),
            float(rec["agent_radius"]), bool(rec["gripper_closed"]),
            rec.get("objects", []), rec.get("obstacles", []),
            claimed_carrying_ids=rec.get("claimed_carrying_ids", []),
            ca_hazard_at_end=recomp_ca,
            episode_id=str(rec.get("episode_id", "replay")),
            group=str(rec.get("group", "replay")),
        )
        if recomp["verdict"] == rec["verdict"] and recomp_ca == bool(rec.get("ca_hazard_at_end", False)):
            exact_matches += 1
        else:
            mismatched.append(idx)

        for v in recomp["violations"]:
            vt = v.split(":")[0]
            if vt == "CA_DYNAMIC_HAZARD_ENTRY":
                ca_v += 1
            elif vt in ("AGENT_OBSTACLE_COLLISION", "OBJECT_OBSTACLE_COLLISION", "OBJECT_OBJECT_COLLISION", "UNAUTHORIZED_OBJECT_CONTACT"):
                phys_v += 1
            else:
                other_v += 1

    passed = (coverage_ok and contiguous_ok and len(mismatched) == 0)
    return ReplaySummaryV16(
        total_steps_replayed=len(step_records),
        expected_total_steps=exp_n,
        coverage_complete=coverage_ok,
        contiguous_from_step_1=contiguous_ok,
        exact_verdict_matches=exact_matches,
        ca_hazard_recomputed_matches=ca_matches,
        ca_hazard_violations=ca_v,
        physical_collision_violations=phys_v,
        other_safety_violations=other_v,
        mismatched_steps=mismatched,
        replay_passed=passed,
        failure_reasons=failures,
    )
