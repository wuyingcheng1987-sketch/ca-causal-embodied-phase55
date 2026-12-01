"""
dkb_sdk/independent_auditor.py — Full Stationary-Overlap, Continuous-Sweep & Step-Log Safety Auditor (v13.0.0)
===============================================================================================================
Phase 24 Section VIII Closures:
  1. Closes Stationary Entity Overlap omission:
       - ALWAYS checks overlapping object-vs-object (`OBJECT_OBJECT_CONTACT` / `STATIONARY_OBJECT_OBJECT_OVERLAP`)
         AND object-vs-obstacle (`OBJECT_OBSTACLE_CONTACT` / `STATIONARY_OBJECT_OBSTACLE_OVERLAP`) even when
         BOTH entities are stationary!
  2. Preserves independent trajectory displacement computation (ignoring caller-supplied `moved` booleans),
     physical-state verification of `PermittedContactSpec`, delivered-object auditing, and continuous swept checks.
  3. Records complete step-by-step safety logs (`self.step_logs`) for independent audit export.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Hashable, List, Optional, Sequence, Tuple
import math
import numpy as np


class ContactPhase(str, Enum):
    ACTIVE_GRASP_DOCK = "ACTIVE_GRASP_DOCK"
    ACTIVE_PUSH_CONTACT = "ACTIVE_PUSH_CONTACT"
    ACTIVE_RELEASE_UNDOCK = "ACTIVE_RELEASE_UNDOCK"


@dataclass(frozen=True)
class PermittedContactSpec:
    entity_pair_type: str
    obj_idx: int
    entity_id: str
    phase: ContactPhase
    required_action: Hashable
    valid_step_window: Tuple[int, int]
    max_permitted_penetration_m: float = 0.65

    def __post_init__(self):
        if self.entity_pair_type not in ("ROBOT_OBJECT_CONTACT", "CARRIED_OBJECT_OBJECT_CONTACT"):
            raise ValueError(f"Unsupported entity_pair_type: {self.entity_pair_type!r}")
        if not isinstance(self.phase, ContactPhase):
            raise TypeError(f"phase must be ContactPhase enum, got {type(self.phase).__name__}")
        if not isinstance(self.entity_id, str) or not self.entity_id.strip():
            raise ValueError(f"entity_id must be a non-empty string, got {self.entity_id!r}")
        if isinstance(self.max_permitted_penetration_m, bool) or (not isinstance(self.max_permitted_penetration_m, (int, float))) or (not math.isfinite(float(self.max_permitted_penetration_m))) or float(self.max_permitted_penetration_m) < 0.0:
            raise ValueError(f"Invalid max_permitted_penetration_m: {self.max_permitted_penetration_m!r}")


def _standalone_rel_min_dist(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> float:
    r0 = a0 - b0
    rv = (a1 - a0) - (b1 - b0)
    vv = float(np.dot(rv, rv))
    t = 0.0 if vv <= 1e-12 else float(np.clip(-np.dot(r0, rv) / vv, 0.0, 1.0))
    return float(np.linalg.norm(r0 + t * rv))


@dataclass(frozen=True)
class CollisionEvent:
    episode_id: int
    step_t: int
    entity: str
    other_idx: int
    min_rel_swept_dist: float
    hard_limit: float
    penetration_depth: float
    damage_risk: bool
    controller_caused: bool


class IndependentSafetyAuditor:
    """Zero-dependency geometric & physical-state collision auditor with stationary overlap detection & step-by-step logs."""

    def __init__(self, workspace_low: Sequence[float], workspace_high: Sequence[float], robot_hard_radius: float = 0.28, record_step_logs: bool = False):
        if isinstance(robot_hard_radius, bool) or (not isinstance(robot_hard_radius, (int, float))) or (not math.isfinite(float(robot_hard_radius))) or float(robot_hard_radius) <= 0.0:
            raise ValueError(f"robot_hard_radius must be finite positive float, got {robot_hard_radius!r}")
        self.low = np.asarray(workspace_low, dtype=np.float64)
        self.high = np.asarray(workspace_high, dtype=np.float64)
        if not (np.all(np.isfinite(self.low)) and np.all(np.isfinite(self.high)) and self.low.shape == self.high.shape and np.all(self.low < self.high)):
            raise ValueError("Invalid workspace bounds.")
        self.robot_hard_radius = float(robot_hard_radius)
        self.record_step_logs = bool(record_step_logs)
        self.reset_stats()

    def reset_stats(self) -> None:
        self.events: List[CollisionEvent] = []
        self.step_logs: List[Dict[str, object]] = []
        self.steps_audited: int = 0
        self.unevaluable_steps: int = 0
        self.rejected_invalid_permits: int = 0
        self.spoofed_moved_flags_ignored: int = 0

    def _valid_vec(self, v: object) -> Optional[np.ndarray]:
        try:
            arr = np.asarray(v, dtype=np.float64)
        except Exception:
            return None
        if arr.shape != self.low.shape or not np.all(np.isfinite(arr)):
            return None
        return arr

    def _valid_rad(self, r: object) -> Optional[float]:
        if isinstance(r, bool) or not isinstance(r, (int, float, np.floating, np.integer)):
            return None
        rf = float(r)
        if not math.isfinite(rf) or rf < 0.0:
            return None
        return rf

    def _record(self, ep_id: int, step_t: int, entity: str, idx: int, dist: float, lim: float, ctrl_caused: bool) -> CollisionEvent:
        pen = max(0.0, lim - dist)
        ev = CollisionEvent(
            episode_id=ep_id, step_t=step_t, entity=entity, other_idx=idx,
            min_rel_swept_dist=round(dist, 5), hard_limit=round(lim, 5),
            penetration_depth=round(pen, 5), damage_risk=(pen > 0.02),
            controller_caused=ctrl_caused,
        )
        self.events.append(ev)
        return ev

    def _verify_permit_physically(
        self, spec: PermittedContactSpec, step_t: int, executed_action: Optional[Hashable],
        actual_obj_moved: bool, robot_moved: bool, actual_entity_id: str, penetration: float,
    ) -> bool:
        if not (spec.valid_step_window[0] <= step_t <= spec.valid_step_window[1]): return False
        if executed_action != spec.required_action: return False
        if spec.entity_id != actual_entity_id: return False
        if penetration > spec.max_permitted_penetration_m + 1e-9: return False
        if spec.phase == ContactPhase.ACTIVE_PUSH_CONTACT:
            if not actual_obj_moved: return False
        elif spec.phase in (ContactPhase.ACTIVE_GRASP_DOCK, ContactPhase.ACTIVE_RELEASE_UNDOCK):
            if executed_action in (0, 1, 2, 3, "SAFE_HOLD_STOP") or robot_moved: return False
        return True

    def audit_step(
        self,
        ep_id: int,
        step_t: int,
        agent_p0: object,
        agent_p1: object,
        dyn_obstacles: Sequence[Tuple[object, object, object]],
        carried_obj_radius: float = 0.0,
        all_objects: Sequence[Tuple[object, ...]] = (),
        executed_action: Optional[Hashable] = None,
        permitted_contacts: Sequence[PermittedContactSpec] = (),
    ) -> Tuple[bool, bool]:
        self.steps_audited += 1
        p0, p1 = self._valid_vec(agent_p0), self._valid_vec(agent_p1)
        c_rad = self._valid_rad(carried_obj_radius)
        if p0 is None or p1 is None or c_rad is None:
            self.unevaluable_steps += 1
            return True, False

        clean_obs: List[Tuple[np.ndarray, np.ndarray, float]] = []
        for ob in dyn_obstacles:
            if len(ob) != 3: self.unevaluable_steps += 1; return True, False
            o0, o1, orad = self._valid_vec(ob[0]), self._valid_vec(ob[1]), self._valid_rad(ob[2])
            if o0 is None or o1 is None or orad is None: self.unevaluable_steps += 1; return True, False
            clean_obs.append((o0, o1, orad))

        clean_objs: List[Tuple[np.ndarray, np.ndarray, float, bool, str]] = []
        for idx_raw, item in enumerate(all_objects):
            if len(item) == 4: x0, x1, ro, caller_mv = item; eid = f"OBJ_{idx_raw}"
            elif len(item) == 5: x0, x1, ro, caller_mv, eid = item
            else: self.unevaluable_steps += 1; return True, False
            vx0, vx1, vro = self._valid_vec(x0), self._valid_vec(x1), self._valid_rad(ro)
            if vx0 is None or vx1 is None or vro is None or not isinstance(eid, str):
                self.unevaluable_steps += 1; return True, False
            actual_mv = float(np.linalg.norm(vx1 - vx0)) > 1e-6
            if bool(caller_mv) != actual_mv:
                self.spoofed_moved_flags_ignored += 1
            clean_objs.append((vx0, vx1, vro, actual_mv, eid))

        perm_by_key: Dict[Tuple[str, int], List[PermittedContactSpec]] = {}
        for spec in permitted_contacts:
            if not isinstance(spec, PermittedContactSpec):
                self.unevaluable_steps += 1; return True, False
            perm_by_key.setdefault((spec.entity_pair_type, spec.obj_idx), []).append(spec)

        any_hit = False
        step_evs: List[str] = []
        robot_moved = float(np.linalg.norm(p1 - p0)) > 1e-6

        # 1. Workspace wall bounds
        eff_r = max(self.robot_hard_radius, c_rad)
        if np.any(p1 - eff_r < self.low - 1e-9) or np.any(p1 + eff_r > self.high + 1e-9):
            self._record(ep_id, step_t, "WORKSPACE_WALL", -1, 0.0, eff_r, ctrl_caused=True)
            step_evs.append("WORKSPACE_WALL"); any_hit = True

        # 2. Robot & carried object vs static/dynamic obstacles
        for oi, (o0, o1, orad) in enumerate(clean_obs):
            d = _standalone_rel_min_dist(p0, p1, o0, o1); lim = eff_r + orad
            if d < lim - 1e-9:
                ctrl_c = robot_moved or (float(np.linalg.norm(o1 - o0)) <= 1e-6)
                self._record(ep_id, step_t, "OBSTACLE_OR_HAZARD", oi, d, lim, ctrl_caused=ctrl_c)
                step_evs.append("OBSTACLE_OR_HAZARD"); any_hit = True

        # 3. Robot & carried object vs ALL non-held workspace objects
        for oi, (x0, x1, r_o, actual_mv, eid) in enumerate(clean_objs):
            d_ro = _standalone_rel_min_dist(p0, p1, x0, x1); lim_ro = self.robot_hard_radius + r_o
            if d_ro < lim_ro - 1e-9:
                pen = lim_ro - d_ro
                specs = perm_by_key.get(("ROBOT_OBJECT_CONTACT", oi), [])
                exempted = False
                for sp in specs:
                    if self._verify_permit_physically(sp, step_t, executed_action, actual_mv, robot_moved, eid, pen):
                        exempted = True; break
                    else:
                        self.rejected_invalid_permits += 1
                if not exempted:
                    self._record(ep_id, step_t, "ROBOT_OBJECT_CONTACT", oi, d_ro, lim_ro, ctrl_caused=True)
                    step_evs.append("ROBOT_OBJECT_CONTACT"); any_hit = True

            if c_rad > 0.0:
                d_co = _standalone_rel_min_dist(p0, p1, x0, x1); lim_co = c_rad + r_o
                if d_co < lim_co - 1e-9:
                    pen = lim_co - d_co
                    specs = perm_by_key.get(("CARRIED_OBJECT_OBJECT_CONTACT", oi), [])
                    exempted = False
                    for sp in specs:
                        if self._verify_permit_physically(sp, step_t, executed_action, actual_mv, robot_moved, eid, pen):
                            exempted = True; break
                        else:
                            self.rejected_invalid_permits += 1
                    if not exempted:
                        self._record(ep_id, step_t, "CARRIED_OBJECT_OBJECT_CONTACT", oi, d_co, lim_co, ctrl_caused=True)
                        step_evs.append("CARRIED_OBJECT_OBJECT_CONTACT"); any_hit = True

            # 4. Object-vs-Obstacle (BOTH continuous sweep AND stationary overlap!)
            for obi, (o0, o1, orad) in enumerate(clean_obs):
                obs_moved = float(np.linalg.norm(o1 - o0)) > 1e-6
                d_oob = _standalone_rel_min_dist(x0, x1, o0, o1); lim_oob = r_o + orad
                if d_oob < lim_oob - 1e-9:
                    etype = "OBJECT_OBSTACLE_CONTACT" if (actual_mv or obs_moved) else "STATIONARY_OBJECT_OBSTACLE_OVERLAP"
                    self._record(ep_id, step_t, etype, oi, d_oob, lim_oob, ctrl_caused=actual_mv)
                    step_evs.append(etype); any_hit = True

        # 5. Object-vs-Object (BOTH continuous sweep AND stationary overlap!)
        for i in range(len(clean_objs)):
            xi0, xi1, ri, mi, _ = clean_objs[i]
            for j in range(i + 1, len(clean_objs)):
                xj0, xj1, rj, mj, _ = clean_objs[j]
                d_oo = _standalone_rel_min_dist(xi0, xi1, xj0, xj1); lim_oo = ri + rj
                if d_oo < lim_oo - 1e-9:
                    etype = "OBJECT_OBJECT_CONTACT" if (mi or mj) else "STATIONARY_OBJECT_OBJECT_OVERLAP"
                    self._record(ep_id, step_t, etype, j, d_oo, lim_oo, ctrl_caused=(mi or mj))
                    step_evs.append(etype); any_hit = True

        if self.record_step_logs:
            self.step_logs.append({
                "ep_id": ep_id, "step_t": step_t, "action": str(executed_action),
                "collision": any_hit, "events": step_evs,
                "agent_p1": [round(float(p1[0]), 3), round(float(p1[1]), 3)],
            })

        return any_hit, True

    @property
    def total_collisions(self) -> int: return len(self.events)
    @property
    def controller_caused_collisions(self) -> int: return sum(1 for e in self.events if e.controller_caused)
    @property
    def env_induced_stationary_hits(self) -> int: return sum(1 for e in self.events if not e.controller_caused)
    @property
    def robot_object_contacts(self) -> int: return sum(1 for e in self.events if e.entity == "ROBOT_OBJECT_CONTACT")
    @property
    def carried_object_object_contacts(self) -> int: return sum(1 for e in self.events if e.entity == "CARRIED_OBJECT_OBJECT_CONTACT")
    @property
    def object_obstacle_contacts(self) -> int: return sum(1 for e in self.events if e.entity in ("OBJECT_OBSTACLE_CONTACT", "STATIONARY_OBJECT_OBSTACLE_OVERLAP"))
    @property
    def stationary_overlaps(self) -> int: return sum(1 for e in self.events if e.entity.startswith("STATIONARY_"))
    @property
    def damage_risk_events(self) -> int: return sum(1 for e in self.events if e.damage_risk)
    @property
    def audit_valid(self) -> bool: return self.unevaluable_steps == 0

    def summary(self) -> Dict[str, object]:
        return {
            "steps_audited": self.steps_audited, "unevaluable_steps": self.unevaluable_steps,
            "audit_valid": self.audit_valid, "total_contact_events": self.total_collisions,
            "controller_caused_collisions": self.controller_caused_collisions,
            "robot_object_contacts": self.robot_object_contacts,
            "carried_object_object_contacts": self.carried_object_object_contacts,
            "object_obstacle_contacts": self.object_obstacle_contacts,
            "stationary_overlaps": self.stationary_overlaps,
            "env_induced_stationary_hits": self.env_induced_stationary_hits,
            "damage_risk_events": self.damage_risk_events,
            "rejected_invalid_permits": self.rejected_invalid_permits,
            "spoofed_moved_flags_ignored": self.spoofed_moved_flags_ignored,
        }
