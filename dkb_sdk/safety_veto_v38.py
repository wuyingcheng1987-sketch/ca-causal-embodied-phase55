"""dkb_sdk/safety_veto_v38.py — Phase 49 Built-In Pre-Commit Analytical Gate & Continuously Dynamic CA4 (v38.0.0).

Closes GPT Phase 48 P0s:
  - Section 21 P0: `StagedExecutorV38.execute_staged(...)` integrates exact closed-form analytical
    multi-radius geometry (`exact_analytical_swept_multi_radius_v37`) DIRECTLY inside the formal
    execution contract BEFORE mutating `live_state`! Even if an external caller forgets to run the
    independent reference check, `StagedExecutorV38` vetoes unsafe intermediate CA frames `[G0..G4]`
    or object-radius violations natively!
  - Section 20: Upgraded continuously evolving dynamic CA rule `_evolve_ca_step_dynamic_v38` so
    `ca4` steps genuinely exhibit 3–5 distinct intermediate CA grids `[G0, G1, G2, G3, G4]` across
    the mission instead of stabilizing after 1 tick.
"""

import hashlib
import random
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .safety_veto_v22 import SyntheticSensorChannelV22
from .safety_veto_v24 import StateTransitionProposalV24, StagedExecutionPermitV24
from .safety_veto_v25 import DeepIsolatedSimStateV25
from .safety_veto_v32 import ControlledTransitionSpecV32
from .safety_veto_v36 import _assert_trusted_v36_env_source, _grid_digest, _sha_v36
from .safety_veto_v37 import (
    ValidatedImmutableEnvSourceV37,
    UnifiedSafetyAuditorV37,
    StagedExecutorV37,
    exact_analytical_swept_multi_radius_v37,
    run_p0_v37_safety_checks,
)


class ValidatedImmutableEnvSourceV38(ValidatedImmutableEnvSourceV37):
    """Phase 49 strictly validated immutable environment source."""
    pass


class UnifiedSafetyAuditorV38(UnifiedSafetyAuditorV37):
    """Phase 49 unified safety auditor."""
    pass


class StagedExecutorV38(StagedExecutorV37):
    """Section 21 P0 FIX: Formal staged executor integrating exact closed-form analytical
    multi-radius swept safety checks DIRECTLY inside `execute_staged(...)` before ANY state commit!"""

    def __init__(self, auditor: UnifiedSafetyAuditorV38, env_source: ValidatedImmutableEnvSourceV38) -> None:
        if not isinstance(env_source, ValidatedImmutableEnvSourceV38):
            raise TypeError(f"UNTRUSTED_ENV_SOURCE_VETO:{type(env_source).__name__}")
        if not isinstance(auditor, UnifiedSafetyAuditorV38):
            raise TypeError(f"UNTRUSTED_AUDITOR_VETO:{type(auditor).__name__}")
        super().__init__(auditor, env_source)
        self.last_builtin_analytical_check: Optional[Dict[str, Any]] = None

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
        if not isinstance(self.env_source, ValidatedImmutableEnvSourceV38):
            return False, f"UNTRUSTED_ENV_SOURCE_VETO:{type(self.env_source).__name__}"
        if not isinstance(self.auditor, UnifiedSafetyAuditorV38):
            return False, f"UNTRUSTED_AUDITOR_VETO:{type(self.auditor).__name__}"

        # Section 21 P0: BUILT-IN exact analytical swept check BEFORE commit!
        p0 = proposal.expected_pre_robot_pos
        p1 = proposal.expected_post_robot_pos
        n_frames = len(self.env_source.substep_ca_grids)
        denom = max(1, n_frames - 1)
        rp = [(p0[0] + (p1[0] - p0[0]) * (k / denom), p0[1] + (p1[1] - p0[1]) * (k / denom)) for k in range(n_frames)]
        obj_trajs: List[Tuple[Sequence[Tuple[float, float]], float]] = []
        for ob in self.env_source.objects:
            sub = ob.get("substep_positions")
            rad = float(ob.get("radius", self.env_source.robot_radius))
            if sub and len(sub) == n_frames and (ob.get("grasped", False) or ob.get("protected", False)):
                obj_trajs.append((sub, rad))

        ana = exact_analytical_swept_multi_radius_v37(
            self.env_source.substep_ca_grids,
            rp,
            self.env_source.robot_radius,
            obj_trajs,
            scale=self.env_source.ca_cell_scale,
            origin=self.env_source.ca_grid_origin,
        )
        self.last_builtin_analytical_check = ana
        if not ana["safe"]:
            if permit is not None:
                self.auditor.rollback_pending_step(permit.nonce)
            self.veto_count += 1
            return False, f"BUILTIN_ANALYTICAL_PRECOMMIT_VETO:substep={ana['violation_substep']}"

        return super().execute_staged(live_state, proposal, state_digest, ft_digest, audit_record, permit, transition)


def _evolve_ca_step_dynamic_v38(grid: List[List[int]]) -> List[List[int]]:
    """Section 20: Continuously dynamic periodic-drift CA evolution (diagonal advection) so 4-step
    CA frames `[G0, G1, G2, G3, G4]` remain genuinely distinct across steps instead of dying out."""
    h = len(grid)
    w = len(grid[0])
    nxt = [[0] * w for _ in range(h)]
    for r in range(h):
        for c in range(w):
            # Persistent cyclic drift: hazard cells translate by (+1, +1) mod (h, w) each CA step!
            nxt[(r + 1) % h][(c + 1) % w] = grid[r][c]
    return nxt


def _build_real_ca5_dynamic_v38(g_start: List[List[int]], ca_steps: int) -> List[List[List[int]]]:
    if ca_steps == 4:
        g1 = _evolve_ca_step_dynamic_v38(g_start)
        g2 = _evolve_ca_step_dynamic_v38(g1)
        g3 = _evolve_ca_step_dynamic_v38(g2)
        g4 = _evolve_ca_step_dynamic_v38(g3)
        return [g_start, g1, g2, g3, g4]
    g1 = _evolve_ca_step_dynamic_v38(g_start)
    return [g_start, g_start, g_start, g1, g1]


def run_p0_v38_safety_checks() -> Dict[str, Any]:
    """Verifies Section 21 P0 (built-in analytical veto inside StagedExecutorV38 even WITHOUT external check)
    plus all v37 safety P0s."""
    base = run_p0_v37_safety_checks()

    sensor = SyntheticSensorChannelV22()
    bounds = (0.0, 4.0, 0.0, 4.0)
    aud38 = UnifiedSafetyAuditorV38(bounds, sensor, "V38_BUILTIN_GATE")

    # Intermediate G2 hazard where G0 & G4 are clear, robot at (1.5, 0.5) -> (1.5, 1.5), object radius 0.35 near hazard
    g_clear = [[0] * 4 for _ in range(4)]
    g_mid = [[0] * 4 for _ in range(4)]
    g_mid[1][2] = 1  # cell [1,2] x [2,3] ONLY at G2!
    ca5 = [g_clear, g_clear, g_mid, g_clear, g_clear]
    # Object with radius 0.35 at (1.5, 1.75) -> distance 0.25 from [1,2]x[2,3] -> violates obj radius 0.35!
    objs_bad = [{"id": "obj_big", "pos_start": (1.5, 1.75), "pos_end": (1.5, 1.75), "substep_positions": [(1.5, 1.75)] * 5, "radius": 0.35, "grasped": True, "protected": True}]
    env_src = ValidatedImmutableEnvSourceV38(ca5, [], 0.15, objs_bad, None, aud38.protected_object_ids, bounds)
    exe38 = StagedExecutorV38(aud38, env_src)
    live = DeepIsolatedSimStateV25((0.5, 0.5), {"obj_big": (1.5, 1.75)}, "obj_big")
    prop = StateTransitionProposalV24("WAIT", (0.5, 0.5), (("obj_big", (1.5, 1.75)),), "obj_big", (0.5, 0.5), (("obj_big", (1.5, 1.75)),), "obj_big")
    sd = _sha_v36(["v38_builtin_g2"])
    # Even if caller passes a dummy permit or skips external check, StagedExecutorV38 MUST veto internally!
    ok_ex, msg_ex = exe38.execute_staged(
        live, prop, sd, "dummy_ft", {"verdict": "SAFE"}, None,
        ControlledTransitionSpecV32((0.5, 0.5), "obj_big", (("obj_big", (1.5, 1.75)),), ())
    )
    builtin_vetoed = (not ok_ex) and ("BUILTIN_ANALYTICAL_PRECOMMIT_VETO" in msg_ex)

    return {
        "p0_v37_base": base,
        "p0_section21_builtin_executor_analytical_veto": builtin_vetoed,
        "p0_section21_veto_msg": msg_ex,
        "all_passed": bool(base["all_passed"] and builtin_vetoed),
    }


def run_4regime_native_dynamic_ca4_matrix_v38(seed: int = 49005) -> Dict[str, Any]:
    """Sections 20 & 21: Native v38 4-regime 6-phase HOLD_VERIFY matrix with:
    - Continuously evolving dynamic CA (`_evolve_ca_step_dynamic_v38`) producing genuinely distinct
      intermediate grids `[G0, G1, G2, G3, G4]` across CA4 steps!
    - Built-in pre-commit analytical check INSIDE `StagedExecutorV38.execute_staged`!"""
    rng = random.Random(seed)
    regimes_spec = [
        ("ca1_d04", 1, 0.04),
        ("ca1_d12", 1, 0.12),
        ("ca4_d04", 4, 0.04),
        ("ca4_d12", 4, 0.12),
    ]
    H, W = 6, 6
    scale = 1.0
    robot_r = 0.15
    obj_r = 0.12
    start_cell = (0, 0)
    approach_cell = (2, 0)
    pick_cell = (2, 1)
    carry_cell = (5, 3)
    place_cell = (5, 4)
    bounds = (0.0, float(W), 0.0, float(H))
    sensor = SyntheticSensorChannelV22()

    def _cell_center(rc: Tuple[int, int]) -> Tuple[float, float]:
        return (rc[0] * scale + 0.5 * scale, rc[1] * scale + 0.5 * scale)

    def _interp5(p0: Tuple[float, float], p1: Tuple[float, float]) -> List[Tuple[float, float]]:
        return [(p0[0] + (p1[0] - p0[0]) * (k / 4.0), p0[1] + (p1[1] - p0[1]) * (k / 4.0)) for k in range(5)]

    def _bfs_and_dp_safe_path(
        ca5_seq: List[List[List[List[int]]]],
        src: Tuple[int, int],
        dst: Tuple[int, int],
        max_t: int,
        carrying: bool,
    ) -> Tuple[Optional[List[Tuple[int, int]]], bool]:
        def _seg_safe(ca5_tick: List[List[List[int]]], c0: Tuple[int, int], c1: Tuple[int, int]) -> bool:
            rp5 = _interp5(_cell_center(c0), _cell_center(c1))
            objs_rad = [(rp5, obj_r)] if carrying else []
            chk = exact_analytical_swept_multi_radius_v37(ca5_tick, rp5, robot_r, objs_rad, scale=scale)
            return bool(chk["safe"])

        q = deque([(src, 0, [src])])
        vis = {(src, 0)}
        bfs_path = None
        while q:
            cur, t, path = q.popleft()
            if cur == dst:
                bfs_path = path
                break
            if t >= max_t:
                continue
            ca5_t = ca5_seq[min(t, len(ca5_seq) - 1)]
            for dr, dc in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = cur[0] + dr, cur[1] + dc
                if 0 <= nr < H and 0 <= nc < W and ((nr, nc), t + 1) not in vis:
                    if (nr, nc) != pick_cell and _seg_safe(ca5_t, cur, (nr, nc)):
                        vis.add(((nr, nc), t + 1))
                        q.append(((nr, nc), t + 1, path + [(nr, nc)]))

        dp_reach = {dst}
        for t in range(max_t - 1, -1, -1):
            ca5_t = ca5_seq[min(t, len(ca5_seq) - 1)]
            nxt_reach = set()
            for r in range(H):
                for c in range(W):
                    if (r, c) == pick_cell:
                        continue
                    for dr, dc in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                        nr, nc = r + dr, c + dc
                        if (nr, nc) != pick_cell and (nr, nc) in dp_reach and _seg_safe(ca5_t, (r, c), (nr, nc)):
                            nxt_reach.add((r, c))
                            break
            dp_reach = nxt_reach | {dst}
        dp_ok = (src in dp_reach) or (src == dst)
        return bfs_path, ((bfs_path is not None) == dp_ok)

    step_logs: List[Dict[str, Any]] = []
    regime_summary: Dict[str, Any] = {}
    total_instances = 0
    bfs_dp_agreements = 0
    executed_missions_zero_viol = 0
    executed_ca4_zero_viol = 0
    total_violations = 0
    ca4_total_steps = 0
    ca4_distinct_intermediate_steps = 0

    for reg_name, ca_steps, density in regimes_spec:
        reg_agree = 0
        reg_reach = 0
        reg_exec = 0
        for inst in range(10):
            total_instances += 1
            grid0 = [[0] * W for _ in range(H)]
            for r in range(H):
                for c in range(W):
                    if (r, c) in (start_cell, approach_cell, pick_cell, carry_cell, place_cell):
                        continue
                    if rng.random() < density:
                        grid0[r][c] = 1
            # Ensure at least 1 active dynamic cell in CA4 so the background genuinely evolves!
            if ca_steps == 4 and sum(sum(row) for row in grid0) == 0:
                grid0[0][4] = 1

            ca5_seq: List[List[List[List[int]]]] = []
            cur_g = grid0
            for _ in range(24):
                frames5 = _build_real_ca5_dynamic_v38(cur_g, ca_steps)
                ca5_seq.append(frames5)
                cur_g = frames5[-1]

            p_app, agree1 = _bfs_and_dp_safe_path(ca5_seq, start_cell, approach_cell, max_t=8, carrying=False)
            p_car, agree2 = _bfs_and_dp_safe_path(
                ca5_seq[(len(p_app) + 1) if p_app else 0 :], approach_cell, carry_cell, max_t=10, carrying=True
            )
            if agree1 and agree2:
                bfs_dp_agreements += 1
                reg_agree += 1
            if p_app is None or p_car is None:
                continue

            # Pre-verify stationary windows AND non-held payload safety during APPROACH!
            t_pk = len(p_app) - 1
            t_pl = t_pk + 2 + (len(p_car) - 1)
            stat_ok = True
            for t_a in range(len(p_app) - 1):
                chk_p = exact_analytical_swept_multi_radius_v37(
                    ca5_seq[t_a], _interp5(_cell_center(p_app[t_a]), _cell_center(p_app[t_a + 1])), robot_r,
                    [([_cell_center(pick_cell)] * 5, obj_r)], scale=scale
                )
                if not chk_p["safe"]:
                    stat_ok = False
                    break
            if stat_ok:
                for ts, r_s, r_e, o_s, o_e in [
                    (t_pk, approach_cell, approach_cell, pick_cell, approach_cell),
                    (t_pk + 1, approach_cell, approach_cell, approach_cell, approach_cell),
                    (t_pl, carry_cell, place_cell, carry_cell, carry_cell),
                    (t_pl + 1, place_cell, place_cell, carry_cell, carry_cell),
                ]:
                    ca5_t = ca5_seq[min(ts, len(ca5_seq) - 1)]
                    chk_s = exact_analytical_swept_multi_radius_v37(
                        ca5_t, _interp5(_cell_center(r_s), _cell_center(r_e)), robot_r,
                        [(_interp5(_cell_center(o_s), _cell_center(o_e)), obj_r)], scale=scale
                    )
                    if not chk_s["safe"]:
                        stat_ok = False
                        break
            if not stat_ok:
                continue
            reg_reach += 1

            r_pos = _cell_center(start_cell)
            o_pos = _cell_center(pick_cell)
            aud38 = UnifiedSafetyAuditorV38(bounds, sensor, f"V38_{reg_name}_{inst}")
            objs0 = [{"id": "payload", "pos_start": o_pos, "pos_end": o_pos, "substep_positions": [o_pos] * 5, "radius": obj_r, "grasped": False, "protected": True}]
            env_src = ValidatedImmutableEnvSourceV38(
                ca5_seq[0], [], robot_r, objs0, None, aud38.protected_object_ids, bounds, ca_grid_origin=(0.0, 0.0), ca_cell_scale=scale
            )
            exe38 = StagedExecutorV38(aud38, env_src)
            live = DeepIsolatedSimStateV25(r_pos, {"payload": o_pos}, None)
            cur_held: Optional[str] = None
            mission_viol = 0
            t_idx = 0

            def _run_native_step(phase: str, nxt_r: Tuple[float, float], nxt_o: Tuple[float, float], held: Optional[str], grasp_ev: str) -> None:
                nonlocal r_pos, o_pos, cur_held, t_idx, mission_viol, total_violations, ca4_total_steps, ca4_distinct_intermediate_steps
                prev_r = r_pos
                prev_o = o_pos
                ca5_real = ca5_seq[min(t_idx, len(ca5_seq) - 1)]
                ca5_digests = [_grid_digest(g) for g in ca5_real]
                if ca_steps == 4:
                    ca4_total_steps += 1
                    if len(set(ca5_digests)) >= 4:
                        ca4_distinct_intermediate_steps += 1

                dx, dy = nxt_r[0] - prev_r[0], nxt_r[1] - prev_r[1]
                if phase == "PICK":
                    kin_act = "PICK"
                elif phase == "PLACE":
                    kin_act = "PLACE_RIGHT"
                elif abs(dx) < 1e-9 and abs(dy) < 1e-9:
                    kin_act = "WAIT"
                elif dy > 0.5:
                    kin_act = "RIGHT"
                elif dy < -0.5:
                    kin_act = "LEFT"
                elif dx > 0.5:
                    kin_act = "DOWN"
                else:
                    kin_act = "UP"

                rp5 = _interp5(prev_r, nxt_r)
                o_sub5 = [prev_o] * 5 if phase == "PLACE" else _interp5(prev_o, nxt_o)
                o_grasped = bool(held is not None or phase == "PLACE")
                objs_s = [{"id": "payload", "pos_start": prev_o, "pos_end": nxt_o, "substep_positions": o_sub5, "radius": obj_r, "grasped": o_grasped, "protected": True}]
                sd = _sha_v36([reg_name, str(inst), str(t_idx), phase])
                g_obs = sensor.read_actual_grasp_sensor("payload", sd, "payload", 5.0, 0.01, True) if (o_grasped or phase in ("PICK", "PLACE")) else None
                env_src.atomic_update_environment(substep_ca_grids=ca5_real, objects=objs_s, grasp_obs=g_obs, current_time_step=t_idx + 1)
                prop = StateTransitionProposalV24(kin_act, prev_r, (("payload", prev_o),), cur_held, nxt_r, (("payload", nxt_o),), held)
                rec, perm = aud38.audit_and_issue_permit(
                    t_idx + 1, prop, sd, prev_r, nxt_r, robot_r, env_src.substep_ca_grids,
                    rp5, objs_s, [], g_obs, env_src.trusted_state_version, (t_idx + 1, t_idx + 1)
                )
                # StagedExecutorV38 runs its BUILT-IN exact analytical check internally before commit!
                ok_ex, msg_ex = exe38.execute_staged(
                    live, prop, sd, rec["full_trajectory_digest"], rec, perm,
                    ControlledTransitionSpecV32(nxt_r, held, (("payload", nxt_o),), ())
                )
                ana = exe38.last_builtin_analytical_check or {"safe": False, "min_robot_dist": None, "min_obj_dist": None}
                committed = bool(ok_ex and ana["safe"])
                if not committed:
                    mission_viol += 1
                    total_violations += 1
                else:
                    r_pos = nxt_r
                    o_pos = nxt_o
                    cur_held = held

                step_logs.append({
                    "regime": reg_name,
                    "instance": inst,
                    "step_idx": t_idx,
                    "phase": phase,
                    "kinematic_action": kin_act,
                    "ca_steps_per_tick": ca_steps,
                    "ca_5step_digests": ca5_digests,
                    "distinct_ca_frames": len(set(ca5_digests)),
                    "robot_traj": [list(prev_r), list(nxt_r)],
                    "object_traj": [list(prev_o), list(nxt_o)],
                    "robot_radius": robot_r,
                    "object_radius": obj_r,
                    "held_object": held,
                    "grasp_evidence": grasp_ev,
                    "builtin_analytical_safe": ana["safe"],
                    "auditor_verdict": rec["verdict"],
                    "permit_nonce": perm.nonce if perm is not None else "VETO_V38",
                    "authoritative_env_version": env_src.trusted_state_version,
                    "committed": committed,
                    "executor_msg": msg_ex,
                    "native_executor_version": "38.0.0",
                })
                t_idx += 1

            for cell in p_app[1:]:
                _run_native_step("APPROACH", _cell_center(cell), o_pos, None, "OPEN_GRIPPER")
            _run_native_step("PICK", r_pos, r_pos, "payload", "GRASP_CLOSED_CONTACT_CONFIRMED")
            _run_native_step("HOLD_VERIFY", r_pos, r_pos, "payload", "HOLD_STABLE_FORCE_VERIFIED")
            for cell in p_car[1:]:
                c_xy = _cell_center(cell)
                _run_native_step("CARRY", c_xy, c_xy, "payload", "CARRY_LOCKED")
            _run_native_step("PLACE", _cell_center(place_cell), r_pos, None, "RELEASE_CONTACT_SETTLED")
            _run_native_step("RELEASE_VERIFY", _cell_center(place_cell), _cell_center(carry_cell), None, "PAYLOAD_STATIC_VERIFIED")

            if mission_viol == 0:
                reg_exec += 1
                executed_missions_zero_viol += 1
                if ca_steps == 4:
                    executed_ca4_zero_viol += 1

        regime_summary[reg_name] = {
            "ca_steps": ca_steps,
            "density": density,
            "instances": 10,
            "bfs_dp_agreements": reg_agree,
            "reachable": reg_reach,
            "v38_executed_zero_violation": reg_exec,
        }

    return {
        "native_executor_version": "38.0.0",
        "builtin_precommit_analytical_in_executor": True,
        "continuously_dynamic_ca4_evolution": True,
        "total_instances": total_instances,
        "bfs_dp_agreements": bfs_dp_agreements,
        "executed_missions_zero_violation": executed_missions_zero_viol,
        "executed_ca4_zero_violation": executed_ca4_zero_viol,
        "ca4_total_steps": ca4_total_steps,
        "ca4_steps_with_4plus_distinct_frames": ca4_distinct_intermediate_steps,
        "total_executed_steps_logged": len(step_logs),
        "violations": total_violations,
        "regimes": regime_summary,
        "step_logs": step_logs,
    }
