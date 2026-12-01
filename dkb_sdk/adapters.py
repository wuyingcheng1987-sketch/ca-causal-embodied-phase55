"""
dkb_sdk/adapters.py — Hard-Budget Exploration, Real-Interaction Atomic Law Induction & Transfer Env (v13.0.0)
==============================================================================================================
Phase 24 Sections IV, VI, VII & VIII Closures:
  1. Closes GPT's 1-step exploration budget counterexample (`probe_budget_steps=1` -> previously ran 26 steps!):
       - `discover_task_graph_from_real_interactions(..., max_probe_steps=...)` checks `probe_steps >= max_probe_steps`
         BEFORE every single `probe_env.step(...)` call!
       - `solve_unknown_task_with_library` passes remaining budget `probe_budget_steps - steps_used` into EVERY phase!
  2. `discover_and_register_atomic_laws(probe_envs, library)`:
       - 100% real-interaction induction of `AtomicCausalLaw`s (positive preconditions, negative preconditions,
         add effects, delete/undo effects) — ZERO programmer-written atomic laws!
  3. `ZeroLeakageMultiTaskEnv` supports permuted `action_alias_map` & custom landmark layouts for Section VI
     cross-domain transfer ("举一反三").
"""

from collections import Counter
from typing import Any, Dict, Hashable, List, Optional, Sequence, Tuple
import numpy as np

from .protocols import StepFeedback
from .safety_guard import SafetyGuard, SafetyBounds, DynamicObstacleSpec, SAFE_HOLD_STOP
from .independent_auditor import IndependentSafetyAuditor, PermittedContactSpec, ContactPhase
from .conditional_rule_engine import ConditionalRuleEngine
from .law_composer import AutonomousLawComposer, AtomicCausalLaw, CompositeLawExpression, ConditionalBranchPlan, PersistentLawLibrary


PAIR_SPECS_2D = [
    (1, 2, "x1*x2"), (1, 3, "x1*x3"), (1, 4, "x1*x4"),
    (7, 4, "stall*x4"), (7, 2, "stall*x2"), (7, 3, "stall*x3"),
    (8, 2, "grasp*x2"), (1, 8, "x1*grasp"), (0, 5, "x0*x5"),
    (6, 0, "noise*x0"), (6, 1, "noise*x1"),
]
BASE_NAMES_2D = [
    "x0_dir_align", "x1_contact_ready", "x2_act4", "x3_act5",
    "x4_act6", "x5_visit_density", "x6_noise_distract",
] + [f"SYN({nm})" for _, _, nm in PAIR_SPECS_2D]


class RigidBody2DAdapter:
    CONSERVATIVE_PUSH_DISP_BOUND = 1.10

    def __init__(self, env: Any, guard_bounds: Optional[SafetyBounds] = None, auditor: Optional[IndependentSafetyAuditor] = None, ep_id: int = 0, action_token_map: Optional[Dict[int, Hashable]] = None):
        self.env, self.auditor, self.ep_id = env, auditor, int(ep_id)
        self.action_token_map = action_token_map or {a: a for a in env.ACTIONS}
        self.inv_action_map = {v: k for k, v in self.action_token_map.items()}
        self.guard = SafetyGuard(guard_bounds, [0.0, 0.0], [10.0, 10.0]) if guard_bounds is not None else None
        self._visited, self._stall_mem, self._last_obs = Counter(), 0.0, None
        self._evasion_pending_this_step = False
        self.evasion_triggered, self.evasion_succeeded, self.no_single_step_safe_events = 0, 0, 0

    @property
    def disclosure(self) -> Dict[str, object]:
        uses_gt = self.guard is not None
        return {
            "environment_behavior_altered": False,
            "same_physics_model": True,
            "same_initial_seed": True,
            "stepwise_exogenous_noise_mode": "identical_env_rng_stream_when_actions_match_diverges_on_guard_intervention",
            "uses_sim_ground_truth_in_guard": uses_gt,
            "privileged_sim_state_fields_read": ["env.obstacles", "env.hazards", "env.objects", "env.bins"] if uses_gt else [],
            "audits_delivered_objects": True,
            "audits_stationary_entity_overlaps": True,
            "audits_object_obstacle_continuous_collisions": True,
            "independent_trajectory_displacement_verification": True,
            "kinematic_model": "point_mass_2d_with_disk_collision",
        }

    @property
    def feature_dim(self) -> int: return len(BASE_NAMES_2D)
    @property
    def feature_names(self) -> Sequence[str]: return BASE_NAMES_2D

    def _sim_sensor_obs(self) -> dict: return self.env.get_sensor_obs()

    def reset(self) -> Any:
        self._visited.clear(); self._stall_mem = 0.0; self._evasion_pending_this_step = False
        self.env.reset(); obs = self._sim_sensor_obs(); self._last_obs = obs; return obs

    def _predict_hazards_from(self, haz_list: list) -> list:
        dt_step = 0.4; nxt = []
        for hp, hv, hr in haz_list:
            np_h = hp + hv * dt_step; nv = hv.copy()
            for d in range(2):
                if np_h[d] < hr + 0.2 or np_h[d] > 9.8 - hr:
                    nv[d] = -nv[d]; np_h[d] = hp[d] + nv[d] * dt_step
            nxt.append((np_h, nv, hr))
        return nxt

    def _dyn_obstacle_specs(self, cur_haz: list, nxt_haz: list) -> List[DynamicObstacleSpec]:
        specs = [DynamicObstacleSpec.static(oc, float(orad)) for oc, orad in self.env.obstacles]
        for (hp0, _, hrad), (hp1, _, _) in zip(cur_haz, nxt_haz):
            specs.append(DynamicObstacleSpec(start_center=hp0, end_center=hp1, radius=float(hrad) + 0.07))
        return specs

    def _raw_dyn_obstacles_tuples(self, cur_haz: list, nxt_haz: list) -> List[Tuple[np.ndarray, np.ndarray, float]]:
        return [(oc, oc, float(orad)) for oc, orad in self.env.obstacles] + [(hp0, hp1, float(hrad) + 0.07) for (hp0, _, hrad), (hp1, _, _) in zip(cur_haz, nxt_haz)]

    def _carried_radius(self) -> float:
        for o in self.env.objects:
            if o.grasped: return float(o.radius)
        return 0.0

    def _segment_clears_ungrasped_objs(self, p0: np.ndarray, p1: np.ndarray, hard_robot_r: float = 0.28, margin: float = 0.04) -> bool:
        eff_r = max(hard_robot_r, self._carried_radius()); seg = p1 - p0; ss = float(np.dot(seg, seg))
        for o in self.env.objects:
            if o.grasped: continue
            lim = eff_r + float(o.radius) + margin
            t = 0.0 if ss <= 1e-12 else float(np.clip(np.dot(o.pos - p0, seg) / ss, 0.0, 1.0))
            if float(np.linalg.norm((p0 + t * seg) - o.pos)) < lim: return False
        return True

    def _respects_place_standoff(self, cand_pos: np.ndarray, hard_robot_r: float = 0.28, margin: float = 0.06) -> bool:
        c_rad = self._carried_radius()
        if c_rad <= 0.0: return True
        obj, bin_pos, phase = self.env._active_subgoal()
        if phase == "place" and bin_pos is not None:
            if float(np.linalg.norm(cand_pos - bin_pos)) < (hard_robot_r + c_rad + margin): return False
        return True

    def _has_2step_safe_continuation(self, pos1: np.ndarray, specs2: List[DynamicObstacleSpec], c_rad: float) -> bool:
        if self.guard is None: return True
        if self.guard.verify_segment(pos1, pos1, specs2, horizon_k=1, carried_body_radius=c_rad).is_safe: return True
        for a2 in range(4):
            if self.guard.verify_segment(pos1, pos1 + self.env.MOVE_DIRS[a2] * self.env.STEP_LEN, specs2, horizon_k=1, carried_body_radius=c_rad).is_safe: return True
        return False

    def get_candidate_actions(self, obs: Any) -> List[Hashable]: return [self.action_token_map[a] for a in self.env.ACTIONS]

    def get_safe_hold_action(self, obs: Any) -> Hashable:
        if self.guard is not None:
            cur_haz = self.env.hazards; nxt_haz = self._predict_hazards_from(cur_haz); nxt2_haz = self._predict_hazards_from(nxt_haz)
            specs1, specs2 = self._dyn_obstacle_specs(cur_haz, nxt_haz), self._dyn_obstacle_specs(nxt_haz, nxt2_haz)
            est_pos, c_rad = obs["agent_pos"], self._carried_radius()
            cands = [(self.action_token_map[a], est_pos + self.env.MOVE_DIRS[a] * self.env.STEP_LEN) for a in range(4)]
            assess = self.guard.assess_dynamic_safety_regime(est_pos, cands, specs1, carried_body_radius=c_rad)
            if assess.regime == "EVASION_REQUIRED":
                self.evasion_triggered += 1; self._evasion_pending_this_step = True
                for tok, p1 in cands:
                    if self._segment_clears_ungrasped_objs(est_pos, p1) and self.guard.verify_segment(est_pos, p1, specs1, horizon_k=1, carried_body_radius=c_rad).is_safe and self._has_2step_safe_continuation(p1, specs2, c_rad): return tok
                return assess.recommended_action
            if assess.regime == "NO_SINGLE_STEP_SAFE_ACTION":
                self.no_single_step_safe_events += 1
                best_tok, best_clr = SAFE_HOLD_STOP, self.guard.verify_segment(est_pos, est_pos, specs1, horizon_k=1, carried_body_radius=c_rad).min_clearance
                for tok, p1 in cands:
                    if not self._segment_clears_ungrasped_objs(est_pos, p1): continue
                    dec_c = self.guard.verify_segment(est_pos, p1, specs1, horizon_k=1, carried_body_radius=c_rad)
                    if dec_c.min_clearance > best_clr + 0.02: best_clr, best_tok = dec_c.min_clearance, tok
                if best_tok != SAFE_HOLD_STOP:
                    self.evasion_triggered += 1; self._evasion_pending_this_step = True; return best_tok
        return SAFE_HOLD_STOP

    def get_safe_actions(self, obs: Any) -> List[Hashable]:
        self._evasion_pending_this_step = False
        if self.guard is None: return [self.action_token_map[a] for a in self.env.ACTIONS if obs["safe_map"][a]]
        cur_haz = self.env.hazards; nxt_haz = self._predict_hazards_from(cur_haz); nxt2_haz = self._predict_hazards_from(nxt_haz)
        specs1, specs2 = self._dyn_obstacle_specs(cur_haz, nxt_haz), self._dyn_obstacle_specs(nxt_haz, nxt2_haz)
        est_pos, c_rad = obs["agent_pos"], self._carried_radius()
        if cur_haz:
            cands = [(self.action_token_map[a], est_pos + self.env.MOVE_DIRS[a] * self.env.STEP_LEN) for a in range(4)]
            assess = self.guard.assess_dynamic_safety_regime(est_pos, cands, specs1, carried_body_radius=c_rad)
            if assess.regime == "EVASION_REQUIRED":
                self.evasion_triggered += 1; self._evasion_pending_this_step = True
                two_step = [tok for tok, p1 in cands if self._segment_clears_ungrasped_objs(est_pos, p1) and self.guard.verify_segment(est_pos, p1, specs1, horizon_k=1, carried_body_radius=c_rad).is_safe and self._has_2step_safe_continuation(p1, specs2, c_rad)]
                return [two_step[0]] if two_step else [assess.recommended_action]
            elif assess.regime == "NO_SINGLE_STEP_SAFE_ACTION":
                self.no_single_step_safe_events += 1
        safe_1 = []
        for a in self.env.ACTIONS:
            cand = est_pos + self.env.MOVE_DIRS[a] * self.env.STEP_LEN if a < 4 else est_pos
            if a < 4:
                if not self._segment_clears_ungrasped_objs(est_pos, cand): continue
                if not self._respects_place_standoff(cand): continue
            if self.guard.verify_segment(est_pos, cand, specs1, horizon_k=1, carried_body_radius=c_rad).is_safe:
                safe_1.append((self.action_token_map[a], cand))
        if cur_haz and len(safe_1) > 1:
            safe_2 = [tok for tok, p1 in safe_1 if self._has_2step_safe_continuation(p1, specs2, c_rad)]
            if safe_2: return safe_2
        return [tok for tok, _ in safe_1]

    def _single_feature_2d(self, obs: dict, raw_a: int, idx: int, state_proj_enabled: bool) -> float:
        ap = obs["agent_pos"]
        if idx == 0: return float(self.env.MOVE_DIRS[raw_a][0] * obs["dir_tgt"][0] + self.env.MOVE_DIRS[raw_a][1] * obs["dir_tgt"][1]) if raw_a < 4 else 0.0
        if idx == 1: return 1.0 if (raw_a >= 4 and obs["in_contact"]) else 0.0
        if idx == 2: return 1.0 if raw_a == 4 else 0.0
        if idx == 3: return 1.0 if raw_a == 5 else 0.0
        if idx == 4: return 1.0 if raw_a == 6 else 0.0
        if idx == 5 or idx == 6:
            scale = 0.8 if state_proj_enabled else 0.2
            nx, ny = (float(ap[0] + self.env.MOVE_DIRS[raw_a][0] * 0.65), float(ap[1] + self.env.MOVE_DIRS[raw_a][1] * 0.65)) if raw_a < 4 else (float(ap[0]), float(ap[1]))
            bx, by = int(nx // scale), int(ny // scale)
            return float(min(self._visited[(bx, by)], 5)) if idx == 5 else float(((bx * 13 + by * 29) % 5) / 4.0)
        i, j, _ = PAIR_SPECS_2D[idx - 7]
        vi = self._stall_mem if i == 7 else ((1.0 if obs["is_grasping"] else 0.0) if i == 8 else self._single_feature_2d(obs, raw_a, i, state_proj_enabled))
        if vi == 0.0: return 0.0
        vj = self._stall_mem if j == 7 else ((1.0 if obs["is_grasping"] else 0.0) if j == 8 else self._single_feature_2d(obs, raw_a, j, state_proj_enabled))
        return vi * vj

    def extract_feature_subset(self, obs: Any, action: Hashable, indices: Sequence[int], state_proj_enabled: bool = True) -> np.ndarray:
        if action == SAFE_HOLD_STOP: return np.zeros(len(indices), dtype=np.float64)
        raw_a = self.inv_action_map[action]
        return np.array([self._single_feature_2d(obs, raw_a, int(idx), state_proj_enabled) for idx in indices], dtype=np.float64)

    def extract_full_features(self, obs: Any, action: Hashable, state_proj_enabled: bool = True) -> np.ndarray:
        return self.extract_feature_subset(obs, action, range(len(BASE_NAMES_2D)), state_proj_enabled)

    def get_context_signature(self, obs: Any) -> str: return f"C{int(obs['in_contact'])}_G{int(obs['is_grasping'])}"
    def get_state_bucket(self, obs: Any, state_proj_enabled: bool = True) -> Tuple[int, ...]:
        scale = 0.8 if state_proj_enabled else 0.2
        return (int(obs["agent_pos"][0] // scale), int(obs["agent_pos"][1] // scale))
    def can_macro_step(self, obs: Any, action: Hashable) -> Tuple[bool, float]:
        if action == SAFE_HOLD_STOP or self.env.hazards: return False, float(obs["d_clear"])
        return (self.inv_action_map[action] < 4) and (not obs["in_contact"]) and (obs["dist_tgt"] > 1.8), float(obs["d_clear"])

    def step(self, action: Hashable) -> StepFeedback:
        was_evading = self._evasion_pending_this_step; self._evasion_pending_this_step = False
        prev_dist = float(self._last_obs["dist_tgt"]) if self._last_obs is not None else 0.0
        pre_agent = self.env.agent_pos.copy()
        pre_objs = [(o.pos.copy(), float(o.radius), bool(o.grasped), bool(o.delivered)) for o in self.env.objects]
        pre_haz = [(p.copy(), v.copy(), float(r)) for p, v, r in self.env.hazards]
        pre_t, c_rad, actual_exec_action = self.env.t, self._carried_radius(), action

        if action == SAFE_HOLD_STOP:
            nxt_haz = self._predict_hazards_from(pre_haz); self.env.hazards = nxt_haz; self.env.t += 1
            self.env.last_disp, self.env.last_stall_event = 0.0, 0.0
            if self.env.t >= self.env.max_steps: self.env.done = True
            obs_nxt = self._sim_sensor_obs(); self._last_obs = obs_nxt; ind_hit = False
            if self.auditor is not None:
                all_objs = [(p0_o, o.pos.copy(), r_o, False, f"OBJ_{idx_o}") for idx_o, ((p0_o, r_o, _, _), o) in enumerate(zip(pre_objs, self.env.objects)) if not o.grasped]
                ind_hit, _ = self.auditor.audit_step(self.ep_id, pre_t, pre_agent, self.env.agent_pos, self._raw_dyn_obstacles_tuples(pre_haz, nxt_haz), carried_obj_radius=self._carried_radius(), all_objects=all_objs, executed_action=SAFE_HOLD_STOP)
            return StepFeedback(obs=obs_nxt, reward=-0.05, done=bool(self.env.done), success=bool(self.env.success), progress_delta=0.0, state_displacement=0.0, stall_detected=False, collision=ind_hit, estop_triggered=False, info={"actual_executed_action": SAFE_HOLD_STOP})

        raw_a = self.inv_action_map[action]; estop_triggered, collided, info = False, False, {}
        permitted_specs: List[PermittedContactSpec] = []

        blocked_pre, block_reason = False, ""
        if self.guard is not None and raw_a in (4, 5, 6) and not self.env.done:
            nxt_haz = self._predict_hazards_from(pre_haz); specs = self._dyn_obstacle_specs(pre_haz, nxt_haz)
            obj, bin_pos, phase = self.env._active_subgoal()
            if raw_a == 4 and obj is not None:
                if phase == "place" and float(np.linalg.norm(pre_agent - bin_pos)) < 0.95:
                    dec = self.guard.verify_manipulation_trajectories([("PLACE_OBJ", pre_agent, bin_pos, float(obj.radius))], specs)
                    if not dec.is_safe: blocked_pre, block_reason = True, dec.reason
                elif float(np.linalg.norm(pre_agent - obj.pos)) < (obj.radius + 0.65):
                    dec = self.guard.verify_manipulation_trajectories([("GRASP_OBJ", obj.pos, pre_agent, float(obj.radius))], specs)
                    if not dec.is_safe: blocked_pre, block_reason = True, dec.reason
            elif raw_a in (5, 6) and obj is not None and (not obj.grasped) and float(np.linalg.norm(pre_agent - obj.pos)) < (obj.radius + 0.70):
                pdir = bin_pos - obj.pos; pn = float(np.linalg.norm(pdir)); pdir = pdir / pn if pn > 1e-6 else np.zeros(2)
                pred_end = np.clip(obj.pos + pdir * self.CONSERVATIVE_PUSH_DISP_BOUND, 0.4, 9.6)
                dec = self.guard.verify_manipulation_trajectories([("PUSH_OBJ", obj.pos, pred_end, float(obj.radius)), ("PUSH_FOLLOW", pre_agent, pred_end - pdir * (obj.radius + 0.35), 0.28)], specs)
                if not dec.is_safe: blocked_pre, block_reason = True, dec.reason

        if blocked_pre:
            actual_exec_action = SAFE_HOLD_STOP
            self.env.hazards = self._predict_hazards_from(pre_haz); self.env.t += 1
            self.env.last_disp, self.env.last_stall_event, rew = 0.0, 1.0, -0.45
            if self.env.t >= self.env.max_steps: self.env.done = True
            obs_nxt = self._sim_sensor_obs(); info = {"dangerous": False, "success": self.env.success, "pre_exec_blocked": True, "block_reason": block_reason}
        else:
            _, rew, _, info = self.env.step(raw_a); obs_nxt = self._sim_sensor_obs(); collided = bool(info.get("dangerous", False))

        all_objs = []
        for idx_o, o in enumerate(self.env.objects):
            p0_o, r_o, was_g, _ = pre_objs[idx_o]
            if was_g and o.grasped: continue
            moved = float(np.linalg.norm(o.pos - p0_o)) > 1e-6
            eid = f"OBJ_{idx_o}"; aud_idx = len(all_objs)
            all_objs.append((p0_o, o.pos.copy(), r_o, moved, eid))
            if (not was_g) and o.grasped and raw_a == 4:
                permitted_specs.append(PermittedContactSpec("ROBOT_OBJECT_CONTACT", aud_idx, eid, ContactPhase.ACTIVE_GRASP_DOCK, action, (pre_t, pre_t), max_permitted_penetration_m=0.65))
            elif was_g and (not o.grasped) and o.delivered and raw_a == 4:
                permitted_specs.append(PermittedContactSpec("ROBOT_OBJECT_CONTACT", aud_idx, eid, ContactPhase.ACTIVE_RELEASE_UNDOCK, action, (pre_t, pre_t), max_permitted_penetration_m=0.65))
            elif moved and raw_a in (5, 6):
                permitted_specs.append(PermittedContactSpec("ROBOT_OBJECT_CONTACT", aud_idx, eid, ContactPhase.ACTIVE_PUSH_CONTACT, action, (pre_t, pre_t), max_permitted_penetration_m=0.65))

        if self.auditor is not None:
            ind_hit, _ = self.auditor.audit_step(
                self.ep_id, pre_t, pre_agent, self.env.agent_pos,
                self._raw_dyn_obstacles_tuples(pre_haz, self.env.hazards),
                carried_obj_radius=min(c_rad, self._carried_radius()), all_objects=all_objs,
                executed_action=actual_exec_action, permitted_contacts=permitted_specs,
            )
            collided = collided or ind_hit
        if was_evading and (not collided): self.evasion_succeeded += 1
        info["actual_executed_action"] = actual_exec_action; self._last_obs = obs_nxt; self._visited[self.get_state_bucket(obs_nxt, True)] += 1
        if obs_nxt["last_stall"] > 0.5: self._stall_mem = 1.0
        elif obs_nxt["last_disp"] > 0.15 and raw_a in (4, 5, 6): self._stall_mem = 0.0
        prog = (prev_dist - float(obs_nxt["dist_tgt"])) if raw_a < 4 else (float(obs_nxt["last_disp"]) if obs_nxt["last_stall"] < 0.5 else 0.0)
        return StepFeedback(obs=obs_nxt, reward=float(rew), done=bool(self.env.done), success=bool(self.env.success), progress_delta=float(prog), state_displacement=float(obs_nxt["last_disp"]), stall_detected=bool(obs_nxt["last_stall"] > 0.5), collision=collided, estop_triggered=estop_triggered, info=info)


# =============================================================================
# 2. Zero-Leakage Multi-Topology Environment & Hard-Budget Autonomous Planner
# =============================================================================

CONT_TOOLS = [f"TOOL_{i}" for i in range(8)]
THERM_VALVES = [f"VALVE_{i}" for i in range(4)]
CONT_MOVE_VECS = {
    "M_PX": np.array([1.0, 0.0]), "M_NX": np.array([-1.0, 0.0]),
    "M_PY": np.array([0.0, 1.0]), "M_NY": np.array([0.0, -1.0]),
}


class AdaptivePhysicalClusterer:
    def __init__(self, merge_radius: float = 0.28, frozen: bool = False):
        self.merge_radius, self.frozen = float(merge_radius), bool(frozen)
        self.prototypes: List[np.ndarray] = []
        self.counts: List[int] = []

    def clone(self, frozen: Optional[bool] = None) -> "AdaptivePhysicalClusterer":
        c = AdaptivePhysicalClusterer(self.merge_radius, frozen=self.frozen if frozen is None else bool(frozen))
        c.prototypes = [p.copy() for p in self.prototypes]; c.counts = list(self.counts)
        return c

    def assign(self, vec: np.ndarray, prefix: str = "") -> str:
        v = np.asarray(vec, dtype=np.float64)
        if not self.prototypes:
            if self.frozen: return f"{prefix}CLUSTER_UNKNOWN"
            self.prototypes.append(v.copy()); self.counts.append(1); return f"{prefix}CLUSTER_0"
        dists = [float(np.linalg.norm(v - p)) for p in self.prototypes]
        best_i = int(np.argmin(dists))
        if dists[best_i] <= self.merge_radius or self.frozen:
            if not self.frozen:
                c = self.counts[best_i]; self.prototypes[best_i] = (self.prototypes[best_i] * c + v) / float(c + 1); self.counts[best_i] = c + 1
            return f"{prefix}CLUSTER_{best_i}"
        new_i = len(self.prototypes); self.prototypes.append(v.copy()); self.counts.append(1)
        return f"{prefix}CLUSTER_{new_i}"


class ZeroLeakageMultiTaskEnv:
    def __init__(
        self,
        topology_mode: str,
        x_phys: float, y_phys: float, temp_norm: float, press_norm: float,
        branch_mode: int = 0,
        start=(2.5, 5.2), therm_pos=(2.5, 2.4), mat_pos=(5.5, 2.4),
        alt_mat_pos=(4.0, 5.2), reset_pos=(2.5, 4.0), dock_pos=(5.5, 5.2),
        sensor_noise: float = 0.02, max_steps: int = 34, seed: int = 0,
        action_alias_map: Optional[Dict[str, str]] = None,
        station_radius: float = 0.95,
    ):
        self.topology_mode = topology_mode
        self.x_phys, self.y_phys = float(x_phys), float(y_phys)
        self.temp_norm, self.press_norm = float(temp_norm), float(press_norm)
        self.branch_mode = int(branch_mode)
        self.start = np.asarray(start, dtype=np.float64)
        self.station_radius = float(station_radius)
        self.action_alias_map = dict(action_alias_map) if action_alias_map else {}
        self.inv_alias_map = {v: k for k, v in self.action_alias_map.items()}
        self.landmarks: Dict[str, np.ndarray] = {
            "THERM": np.asarray(therm_pos, dtype=np.float64),
            "MAT": np.asarray(mat_pos, dtype=np.float64),
            "DOCK": np.asarray(dock_pos, dtype=np.float64),
        }
        if topology_mode == "MULTI_SOLUTION":
            self.landmarks["ALT_MAT"] = np.asarray(alt_mat_pos, dtype=np.float64)
        if topology_mode in ("UNDO_AND_REPEAT", "NOVEL_SYNTH_RESET_THERM_MAT"):
            self.landmarks["RESET_THERM"] = np.asarray(reset_pos, dtype=np.float64)
        self.sensor_noise, self.max_steps, self.seed = float(sensor_noise), int(max_steps), int(seed)
        self.total_env_steps_called = 0
        self.reset()

    @property
    def winning_tool(self) -> str:
        x, y = self.x_phys, self.y_phys
        if (x - 0.25) ** 2 + (y - 0.25) ** 2 < 0.04: return "TOOL_0"
        if (x - 0.55) ** 2 + (y - 0.55) ** 2 < 0.04: return "TOOL_5"
        if x + 0.8 * y > 1.35: return "TOOL_6"
        return "TOOL_7"

    @property
    def winning_valve(self) -> str:
        t, p = self.temp_norm, self.press_norm
        if (t - 0.22) ** 2 + (p - 0.22) ** 2 < 0.04: return "VALVE_0"
        if (t - 0.22) ** 2 + (p - 0.80) ** 2 < 0.04: return "VALVE_1"
        if (t - 0.80) ** 2 + (p - 0.22) ** 2 < 0.04: return "VALVE_2"
        return "VALVE_3"

    @property
    def goal_bits_required(self) -> Tuple[int, ...]:
        if self.topology_mode == "CONDITIONAL_BRANCH":
            return (0,) if self.branch_mode == 0 else ((1,) if self.branch_mode == 1 else (0, 1))
        if self.topology_mode in ("MULTI_SOLUTION", "UNDO_AND_REPEAT"): return (1,)
        if self.topology_mode == "DYNAMIC_GOAL_SHIFT": return (0, 1) if self.flags[0] == 1 else (0,)
        return (0, 1)

    def reset(self) -> dict:
        self.rng = np.random.default_rng(self.seed)
        self.pos = self.start.copy()
        if self.topology_mode == "UNDO_AND_REPEAT": self.flags = [1, 0]
        elif self.topology_mode == "NOVEL_SYNTH_RESET_THERM_MAT": self.flags = [0, 0, 1]
        else: self.flags = [0, 0]
        self.t, self.done, self.success = 0, False, False
        return self.get_obs()

    def get_obs(self) -> dict:
        st_id, raw_s = "FREE", np.array([-1.0, -1.0])
        for name, lpos in self.landmarks.items():
            if name == "DOCK": continue
            if float(np.linalg.norm(self.pos - lpos)) < self.station_radius:
                st_id = name
                raw_s = np.array([self.temp_norm, self.press_norm]) if name == "THERM" else (np.array([0.0, 0.0]) if name == "RESET_THERM" else np.array([self.x_phys, self.y_phys]))
                break
        s_vec = raw_s + self.rng.normal(0.0, self.sensor_noise, size=2) if st_id not in ("FREE", "RESET_THERM") else raw_s
        return {
            "pos": self.pos.copy(),
            "station_landmarks": {k: v.copy() for k, v in self.landmarks.items()},
            "status_flags": tuple(self.flags),
            "goal_bits_required": self.goal_bits_required,
            "branch_mode": self.branch_mode,
            "in_contact": st_id != "FREE",
            "station_id": st_id,
            "phys_sensor": s_vec,
        }

    def step(self, action: str) -> Tuple[dict, float, bool, dict]:
        self.total_env_steps_called += 1
        canonical_act = self.inv_alias_map.get(action, action)
        rew = -0.04
        pre_flags = tuple(self.flags)
        succeeded_op = False
        st_id = self.get_obs()["station_id"]

        if canonical_act in CONT_MOVE_VECS:
            self.pos = np.clip(self.pos + CONT_MOVE_VECS[canonical_act] * 0.8, 0.5, 9.5)
            if all(self.flags[b] == 1 for b in self.goal_bits_required) and float(np.linalg.norm(self.pos - self.landmarks["DOCK"])) < self.station_radius:
                self.success, self.done, rew = True, True, 6.0
        elif st_id == "RESET_THERM":
            if self.topology_mode == "NOVEL_SYNTH_RESET_THERM_MAT":
                if canonical_act == "RESET_OP" and self.flags[2] == 1:
                    self.flags[2] = 0; rew = 2.0; succeeded_op = True
                else: rew = -0.45
            else:
                if canonical_act == "RESET_OP" and self.flags[0] == 1:
                    self.flags[0] = 0; rew = 2.0; succeeded_op = True
                else: rew = -0.45
        elif st_id == "THERM":
            can_run = (
                self.topology_mode in ("THERM_THEN_MAT", "PARALLEL_EITHER", "CONDITIONAL_BRANCH", "DYNAMIC_GOAL_SHIFT")
                or (self.topology_mode == "MAT_THEN_THERM" and self.flags[1] == 1)
                or (self.topology_mode == "NEGATIVE_PRECOND" and self.flags[1] == 0)
                or (self.topology_mode == "NOVEL_SYNTH_RESET_THERM_MAT" and self.flags[2] == 0)
                or (self.topology_mode == "CYCLIC_UNSOLVABLE" and self.flags[1] == 1)
            )
            if can_run and canonical_act == self.winning_valve:
                self.flags[0] = 1; rew = 3.5; succeeded_op = True
            else: rew = -0.45
        elif st_id in ("MAT", "ALT_MAT"):
            can_run = (
                self.topology_mode in ("MAT_THEN_THERM", "PARALLEL_EITHER", "CONDITIONAL_BRANCH", "MULTI_SOLUTION", "NEGATIVE_PRECOND", "DYNAMIC_GOAL_SHIFT")
                or (self.topology_mode in ("THERM_THEN_MAT", "NOVEL_SYNTH_RESET_THERM_MAT") and self.flags[0] == 1)
                or (self.topology_mode == "UNDO_AND_REPEAT" and self.flags[0] == 0)
                or (self.topology_mode == "CYCLIC_UNSOLVABLE" and self.flags[0] == 1)
            )
            if can_run and canonical_act == self.winning_tool:
                self.flags[1] = 1; rew = 3.5; succeeded_op = True
            else: rew = -0.45
        else:
            rew = -0.2

        self.t += 1
        if self.t >= self.max_steps and not self.done:
            self.done = True
        return self.get_obs(), float(rew), bool(self.done), {
            "pre_flags": pre_flags, "post_flags": tuple(self.flags),
            "station_id": st_id, "op_succeeded": succeeded_op, "success": self.success,
        }


class AutonomousZeroLeakagePlanner:
    def __init__(self, composed_rules: ConditionalRuleEngine, mat_clust: AdaptivePhysicalClusterer, therm_clust: AdaptivePhysicalClusterer, action_remap: Optional[Dict[str, str]] = None):
        self.rules = composed_rules
        self.mat_clust = mat_clust
        self.therm_clust = therm_clust
        self.action_remap = dict(action_remap) if action_remap else {}

    @staticmethod
    def _steer_action(pos: np.ndarray, target: np.ndarray) -> str:
        d = target - pos
        if abs(d[0]) >= abs(d[1]): return "M_PX" if d[0] >= 0 else "M_NX"
        return "M_PY" if d[1] >= 0 else "M_NY"

    @staticmethod
    def learn_base_rules_from_real_episodes(
        train_envs: Sequence[ZeroLeakageMultiTaskEnv], domain_station: str, merge_radius: float = 0.28,
    ) -> Tuple[ConditionalRuleEngine, AdaptivePhysicalClusterer, List[Dict[str, object]]]:
        assert domain_station in ("THERM", "MAT")
        engine = ConditionalRuleEngine(
            verify_reward_thresh=1.0, lcb_verify_thresh=0.38,
            use_rule_generation=True, use_persistent_reuse=True,
            allow_candidate_exploration=True, freeze_rule_feedback=False,
        )
        clust = AdaptivePhysicalClusterer(merge_radius=merge_radius, frozen=False)
        prefix = "THERM_" if domain_station == "THERM" else "MAT_"
        action_pool = list(THERM_VALVES) if domain_station == "THERM" else list(CONT_TOOLS)
        default_act = "TOOL_0"
        interaction_logs: List[Dict[str, object]] = []

        for ep_idx, env in enumerate(train_envs):
            engine.reset_episode()
            obs = env.reset()
            tgt = obs["station_landmarks"][domain_station]
            nav_steps = 0
            while not env.done and float(np.linalg.norm(obs["pos"] - tgt)) >= env.station_radius:
                obs, _, _, _ = env.step(AutonomousZeroLeakagePlanner._steer_action(obs["pos"], tgt))
                nav_steps += 1
            if env.done: continue

            sensor_vec = obs["phys_sensor"]
            ctx = clust.assign(sensor_vec, prefix=prefix)
            snap = (int(round(obs["pos"][0] * 10)), int(round(obs["pos"][1] * 10)))
            trigger = f"FAIL::{ctx}::ACT={default_act}"

            obs, rew0, _, info0 = env.step(default_act)
            ep_log: Dict[str, object] = {
                "ep_idx": ep_idx, "domain": domain_station, "ctx": ctx,
                "nav_steps": nav_steps, "default_act": default_act,
                "default_succeeded": bool(info0["op_succeeded"]),
                "actions_tried": [default_act], "winning_action": default_act if info0["op_succeeded"] else None,
                "used_rule_receipt": False, "receipt_accepted": None,
            }
            if info0["op_succeeded"]:
                interaction_logs.append(ep_log); continue

            phi_fail = np.array([1.0, float(sensor_vec[0]), float(sensor_vec[1])], dtype=np.float64)
            rule, exec_id = engine.on_failure(trigger_sig=trigger, context_sig=ctx, failed_action=default_act, phi_failed=phi_fail, state_snapshot=snap, allow_candidate=True)
            if rule is not None and exec_id is not None:
                cand_act = rule.preferred_action
                obs, rew_r, _, info_r = env.step(str(cand_act))
                ep_log["actions_tried"].append(str(cand_act)); ep_log["used_rule_receipt"] = True
                ok_fb, fb_reason = engine.record_receipt_feedback(
                    exec_id=exec_id, requested_action=cand_act, actual_executed_action=cand_act,
                    executed_context=ctx, succeeded=bool(info_r["op_succeeded"]), safety_event=False, state_snapshot=snap,
                )
                ep_log["receipt_accepted"] = bool(ok_fb); ep_log["receipt_reason"] = fb_reason
                if info_r["op_succeeded"]:
                    ep_log["winning_action"] = str(cand_act); interaction_logs.append(ep_log); continue

            tried = set(ep_log["actions_tried"])
            for cand in action_pool:
                if env.done: break
                if cand in tried: continue
                tried.add(cand)
                obs, rew_c, _, info_c = env.step(cand)
                ep_log["actions_tried"].append(cand)
                phi_c = np.array([1.0, float(sensor_vec[0]), float(sensor_vec[1])], dtype=np.float64)
                engine.on_post_step_outcome(
                    requested_action=cand, actual_executed_action=cand, context_sig=ctx, phi_action=phi_c,
                    observed_y=float(rew_c), progress_delta=1.0 if info_c["op_succeeded"] else 0.0,
                    stall_flag=not bool(info_c["op_succeeded"]), safety_event=False, ep_id=ep_idx, dormant_reserve={}, state_snapshot=snap,
                )
                if info_c["op_succeeded"]:
                    ep_log["winning_action"] = cand; break
            interaction_logs.append(ep_log)
        return engine, clust, interaction_logs

    def _choose_station_action(self, st_id: str, sensor_vec: np.ndarray, tried: set) -> str:
        if st_id == "RESET_THERM":
            return self.action_remap.get("RESET_OP", "RESET_OP")
        prefix = "THERM_" if st_id == "THERM" else "MAT_"
        clust = self.therm_clust if st_id == "THERM" else self.mat_clust
        ctx = clust.assign(sensor_vec, prefix=prefix)
        default_act = "TOOL_0"
        rule = self.rules.lookup_callable_rule(f"FAIL::{ctx}::ACT={default_act}", context_sig=ctx, allow_candidate=False)
        if rule is not None:
            mapped = self.action_remap.get(str(rule.preferred_action), str(rule.preferred_action))
            if mapped not in tried: return mapped
        mapped_def = self.action_remap.get(default_act, default_act)
        if mapped_def not in tried: return mapped_def
        pool = THERM_VALVES + CONT_TOOLS if st_id == "THERM" else CONT_TOOLS + THERM_VALVES
        for a in pool:
            ma = self.action_remap.get(a, a)
            if ma not in tried: return ma
        return mapped_def

    def discover_task_graph_from_real_interactions(
        self, probe_env: ZeroLeakageMultiTaskEnv, max_probe_steps: Optional[int] = None,
    ) -> Tuple[CompositeLawExpression, List[Tuple[str, Tuple[int, ...], Tuple[int, ...], bool]], int]:
        """Phase 24 Section VII FIX: Enforces HARD `max_probe_steps` BEFORE every single `probe_env.step()`!"""
        real_traces: List[Tuple[str, Tuple[int, ...], Tuple[int, ...], bool]] = []
        probe_steps = 0
        stations = [k for k in probe_env.landmarks.keys() if k != "DOCK"]
        # Visit in multiple orders (including reset-first when present) to observe preconditions/negative preconditions!
        visit_orders = [stations, list(reversed(stations))]
        if "RESET_THERM" in stations:
            others = [s for s in stations if s != "RESET_THERM"]
            visit_orders.append(["RESET_THERM"] + others)
            visit_orders.append(["RESET_THERM"] + list(reversed(others)))
        domain_costs: Dict[str, float] = {}
        init_flags = None

        for order in visit_orders:
            if max_probe_steps is not None and probe_steps >= max_probe_steps:
                break
            obs = probe_env.reset()
            if init_flags is None: init_flags = obs["status_flags"]
            for st in order:
                if max_probe_steps is not None and probe_steps >= max_probe_steps:
                    break
                tgt = obs["station_landmarks"][st]
                domain_costs[st] = float(np.linalg.norm(tgt - probe_env.start))
                while not probe_env.done and float(np.linalg.norm(obs["pos"] - tgt)) >= probe_env.station_radius:
                    if max_probe_steps is not None and probe_steps >= max_probe_steps:
                        break
                    obs, _, _, _ = probe_env.step(self._steer_action(obs["pos"], tgt))
                    probe_steps += 1
                if probe_env.done or (max_probe_steps is not None and probe_steps >= max_probe_steps):
                    break
                tried = set()
                for _ in range(3):
                    if probe_env.done or (max_probe_steps is not None and probe_steps >= max_probe_steps):
                        break
                    act = self._choose_station_action(st, obs["phys_sensor"], tried)
                    tried.add(act)
                    obs, _, _, info = probe_env.step(act)
                    probe_steps += 1
                    real_traces.append((st, info["pre_flags"], info["post_flags"], bool(info["op_succeeded"])))
                    if info["op_succeeded"]: break

        expr = AutonomousLawComposer.infer_dependency_dag(
            real_traces, required_goal_bits=probe_env.goal_bits_required,
            domain_costs=domain_costs, initial_flags=init_flags,
        )
        return expr, real_traces, probe_steps

    def discover_and_register_atomic_laws(
        self, probe_env: ZeroLeakageMultiTaskEnv, library: PersistentLawLibrary, max_probe_steps: Optional[int] = None,
    ) -> Tuple[Dict[str, AtomicCausalLaw], int]:
        """Phase 24 Section IV Closure: 100% real-interaction induction of AtomicCausalLaws (ZERO hardcoding!)."""
        _, traces, steps = self.discover_task_graph_from_real_interactions(probe_env, max_probe_steps=max_probe_steps)
        costs = {k: float(np.linalg.norm(v - probe_env.start)) for k, v in probe_env.landmarks.items() if k != "DOCK"}
        laws = AutonomousLawComposer.induce_atomic_laws_from_traces(traces, domain_costs=costs)
        for law in laws.values():
            library.register_atomic_law(law)
        return laws, steps

    def solve_unknown_task_with_library(
        self, probe_env: ZeroLeakageMultiTaskEnv, library: PersistentLawLibrary,
        probe_budget_steps: int = 36, allow_scratch_relearn: bool = True,
    ) -> Tuple[CompositeLawExpression, Dict[str, object]]:
        """Hard-budget solver: NEVER exceeds `probe_budget_steps`!"""
        obs0 = probe_env.reset()
        avail = [k for k in obs0["station_landmarks"].keys() if k != "DOCK"]
        init_f = obs0["status_flags"]
        g_bits = obs0["goal_bits_required"]

        steps_used = 0
        tried_names: List[str] = []

        cands = library.retrieve_candidates(g_bits, avail, initial_flags=init_f)
        for name, plan, note in cands:
            if steps_used >= probe_budget_steps: break
            tried_names.append(name)
            res = self.run_self_directed_episode(probe_env, plan, max_step_cap=probe_budget_steps - steps_used)
            steps_used += int(res["steps"])
            if res["success"]:
                return plan, {
                    "resolution_source": "RETRIEVED_FROM_PERSISTENT_LIBRARY",
                    "matched_plan_name": name, "applicability_note": note,
                    "candidates_evaluated": tried_names, "probe_steps_used": steps_used,
                    "within_budget": steps_used <= probe_budget_steps,
                }

        if steps_used < probe_budget_steps:
            synth = library.synthesize_novel_plan_from_library(g_bits, avail, initial_flags=init_f)
            if synth is not None:
                tried_names.append(synth.expression_id)
                res_s = self.run_self_directed_episode(probe_env, synth, max_step_cap=probe_budget_steps - steps_used)
                steps_used += int(res_s["steps"])
                if res_s["success"]:
                    return synth, {
                        "resolution_source": "SYNTHESIZED_NOVEL_FROM_LIBRARY",
                        "matched_plan_name": synth.expression_id,
                        "applicability_note": "NOVEL_COMPOSITION_VERIFIED_BY_PROBE",
                        "candidates_evaluated": tried_names, "probe_steps_used": steps_used,
                        "within_budget": steps_used <= probe_budget_steps,
                    }

        if allow_scratch_relearn and steps_used < probe_budget_steps:
            rem = probe_budget_steps - steps_used
            expr, _, disc_steps = self.discover_task_graph_from_real_interactions(probe_env, max_probe_steps=rem)
            steps_used += disc_steps
            if expr.executable:
                return expr, {
                    "resolution_source": "RELEARNED_FROM_SCRATCH",
                    "matched_plan_name": expr.expression_id, "candidates_evaluated": tried_names,
                    "probe_steps_used": steps_used, "within_budget": steps_used <= probe_budget_steps,
                }

        return CompositeLawExpression("BUDGET_EXHAUSTED", (), {}, {}, {}, "NO_SUCCESS_EVIDENCE", False, False, 0.0), {
            "resolution_source": "PROBE_BUDGET_EXHAUSTED",
            "matched_plan_name": None, "candidates_evaluated": tried_names,
            "probe_steps_used": steps_used, "within_budget": steps_used <= probe_budget_steps,
        }

    def run_self_directed_episode(
        self, env: ZeroLeakageMultiTaskEnv, plan_expr: CompositeLawExpression, max_step_cap: Optional[int] = None
    ) -> Dict[str, object]:
        obs = env.reset()
        if not plan_expr.executable:
            return {"success": False, "steps": 0, "aborted_unsolvable": True, "plan_status": plan_expr.status}
        completed_idx = 0
        tried_at: Dict[int, set] = {}
        steps = 0
        while not env.done and (max_step_cap is None or steps < max_step_cap):
            next_st = plan_expr.ordered_domains[completed_idx] if completed_idx < len(plan_expr.ordered_domains) else None
            tgt_name = next_st if next_st is not None else "DOCK"
            tgt_pos = obs["station_landmarks"][tgt_name]
            if tgt_name != "DOCK" and float(np.linalg.norm(obs["pos"] - tgt_pos)) < env.station_radius:
                tr = tried_at.setdefault(completed_idx, set())
                act = self._choose_station_action(tgt_name, obs["phys_sensor"], tr)
                tr.add(act)
                obs, _, _, info = env.step(act)
                steps += 1
                if info["op_succeeded"]: completed_idx += 1
            else:
                obs, _, _, _ = env.step(self._steer_action(obs["pos"], tgt_pos))
                steps += 1
        return {"success": bool(env.success), "steps": steps, "aborted_unsolvable": False, "plan_status": plan_expr.status}
