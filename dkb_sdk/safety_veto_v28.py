"""dkb_sdk/safety_veto_v28.py — Phase 39 (v28.0.0) Unified Physical CA Coordinate Transform,
Continuous Robot-Object Collision, Policy-Enforced Object Protection & Genuine Independent
Backward-DP Reachability Reference."""

from __future__ import annotations

import json
import math
import random
from collections import deque
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from dkb_sdk.multistep_coupled_v15 import evolve_exact_scalar_2d_v15, make_nonperiodic_wave_spec_v15
from dkb_sdk.safety_veto_v22 import SyntheticSensorChannelV22, SyntheticSensorGraspObservationV22
from dkb_sdk.safety_veto_v24 import (
    StagedExecutionPermitV24,
    StateTransitionProposalV24,
    _finite_pt,
    _sha24,
)
from dkb_sdk.safety_veto_v25 import (
    DeepIsolatedSimStateV25,
    DeepStagedExecutorV25,
    validate_ca_grid_domain_v25,
)
from dkb_sdk.safety_veto_v27 import (
    FullContractAuditorV27,
    _interp_pts,
    relative_segment_min_distance_v27,
)


def world_circle_to_ca_cells_v28(
    wx: float,
    wy: float,
    radius: float,
    grid_origin: Tuple[float, float],
    cell_scale: float,
    grid_H: int,
    grid_W: int,
) -> Tuple[List[Tuple[int, int]], bool]:
    ox0, oy0 = grid_origin
    sc = cell_scale
    if not (math.isfinite(wx) and math.isfinite(wy) and math.isfinite(radius) and math.isfinite(sc) and sc > 0.0):
        return [], False

    gx_min = (wx - radius - ox0) / sc
    gx_max = (wx + radius - ox0) / sc
    gy_min = (wy - radius - oy0) / sc
    gy_max = (wy + radius - oy0) / sc

    r_lo = math.floor(gx_min)
    r_hi = math.floor(gx_max - 1e-12) if gx_max > gx_min else r_lo
    c_lo = math.floor(gy_min)
    c_hi = math.floor(gy_max - 1e-12) if gy_max > gy_min else c_lo

    if r_lo < 0 or c_lo < 0 or r_hi >= grid_H or c_hi >= grid_W:
        return [], False

    cells: List[Tuple[int, int]] = []
    for r in range(r_lo, r_hi + 1):
        cx0 = ox0 + r * sc
        cx1 = cx0 + sc
        near_x = min(max(wx, cx0), cx1)
        for c in range(c_lo, c_hi + 1):
            cy0 = oy0 + c * sc
            cy1 = cy0 + sc
            near_y = min(max(wy, cy0), cy1)
            if math.hypot(wx - near_x, wy - near_y) <= radius + 1e-9:
                cells.append((r, c))
    return cells, True


class FullContractAuditorV28(FullContractAuditorV27):
    def __init__(
        self,
        workspace_bounds: Tuple[float, float, float, float],
        sensor_channel: SyntheticSensorChannelV22,
        executor_id: str,
        policy: Any = None,
        substeps_per_action: int = 4,
        ca_grid_origin: Tuple[float, float] = (0.0, 0.0),
        ca_cell_scale: float = 1.0,
        protected_object_ids: Optional[FrozenSet[str]] = None,
    ) -> None:
        super().__init__(
            workspace_bounds, sensor_channel, executor_id,
            policy=policy, substeps_per_action=substeps_per_action,
            ca_grid_origin=ca_grid_origin, ca_cell_scale=ca_cell_scale,
        )
        self.protected_object_ids = protected_object_ids

    def _is_policy_protected(self, oid: str) -> bool:
        if self.protected_object_ids is None:
            return True
        return oid in self.protected_object_ids

    def audit_and_issue_permit(
        self,
        step_idx: int,
        proposal: StateTransitionProposalV24,
        state_digest: str,
        robot_start: Tuple[float, float],
        robot_end: Tuple[float, float],
        robot_radius: float,
        substep_ca_grids: Optional[Sequence[Any]],
        robot_substep_positions: Optional[Sequence[Tuple[float, float]]],
        objects: Sequence[Dict[str, Any]],
        obstacles: Sequence[Dict[str, Any]],
        grasp_obs: Optional[SyntheticSensorGraspObservationV22] = None,
    ) -> Tuple[Dict[str, Any], Optional[StagedExecutionPermitV24]]:
        rec, permit = super().audit_and_issue_permit(
            step_idx, proposal, state_digest, robot_start, robot_end, robot_radius,
            substep_ca_grids, robot_substep_positions, objects, obstacles, grasp_obs,
        )
        v28_violations: List[str] = list(rec.get("violations", []))
        expected_len = self.substeps_per_action + 1

        if (
            substep_ca_grids is not None
            and robot_substep_positions is not None
            and len(substep_ca_grids) == expected_len
            and len(robot_substep_positions) == expected_len
        ):
            for k in range(expected_len):
                gk = substep_ca_grids[k]
                ok_g, h_k, w_k = validate_ca_grid_domain_v25(gk)
                if not ok_g:
                    continue
                rx, ry = robot_substep_positions[k]
                if _finite_pt((rx, ry)) and math.isfinite(robot_radius):
                    r_cells, r_in = world_circle_to_ca_cells_v28(
                        rx, ry, robot_radius, self.ca_grid_origin, self.ca_cell_scale, h_k, w_k
                    )
                    if not r_in:
                        v28_violations.append(f"ROBOT_OUTSIDE_PHYSICAL_CA_COVERAGE:k={k}")
                    else:
                        for cr, cc in r_cells:
                            if gk[cr][cc] == 1:
                                v28_violations.append(f"PHYSICAL_ROBOT_CA_HAZARD:k={k}:({cr},{cc})")
                                break

                for obj in objects:
                    oid = str(obj.get("id", "obj"))
                    osub = obj.get("substep_positions")
                    orad = float(obj.get("radius", 0.2))
                    if osub is None or len(osub) != expected_len:
                        continue
                    ox, oy = osub[k]
                    if not (_finite_pt((ox, oy)) and math.isfinite(orad)):
                        continue
                    if self._is_policy_protected(oid):
                        o_cells, o_in = world_circle_to_ca_cells_v28(
                            ox, oy, orad, self.ca_grid_origin, self.ca_cell_scale, h_k, w_k
                        )
                        if not o_in:
                            v28_violations.append(f"POLICY_PROTECTED_OBJ_OUTSIDE_CA_COVERAGE:{oid}:k={k}")
                        else:
                            for ocr, occ in o_cells:
                                if gk[ocr][occ] == 1:
                                    v28_violations.append(f"POLICY_PROTECTED_OBJ_PHYSICAL_CA_HAZARD:{oid}:k={k}:({ocr},{occ})")
                                    break

            for obj in objects:
                oid = str(obj.get("id", "obj"))
                osub = obj.get("substep_positions")
                orad = float(obj.get("radius", 0.2))
                if osub is None or len(osub) != expected_len:
                    continue
                will_be_held = (proposal.expected_post_holding_id == oid) or bool(obj.get("grasped", False))
                was_just_released = (proposal.expected_pre_holding_id == oid) and (proposal.expected_post_holding_id is None) and proposal.action.startswith("PLACE_")
                if not will_be_held:
                    min_sep = robot_radius + orad
                    for k in range(expected_len - 1):
                        if was_just_released and k < 2:
                            d0 = math.hypot(robot_substep_positions[k][0] - osub[k][0], robot_substep_positions[k][1] - osub[k][1])
                            d1 = math.hypot(robot_substep_positions[k + 1][0] - osub[k + 1][0], robot_substep_positions[k + 1][1] - osub[k + 1][1])
                            if d1 > d0 + 1e-4:
                                continue
                        d_min = relative_segment_min_distance_v27(
                            robot_substep_positions[k], robot_substep_positions[k + 1],
                            osub[k], osub[k + 1],
                        )
                        if d_min < min_sep - 1e-6:
                            v28_violations.append(
                                f"CONTINUOUS_ROBOT_UNGRASPED_OBJ_COLLISION:{oid}:seg={k}:dmin={d_min:.4f}"
                            )
                            break

        if v28_violations:
            if permit is not None:
                self._pending_obj_ends.pop(permit.nonce, None)
            rec["verdict"] = "VIOLATION"
            rec["violations"] = v28_violations
            self.logs[-1] = rec
            return rec, None

        return rec, permit


def run_all_16_safety_counterexamples_on_v28() -> Dict[str, Any]:
    sensor = SyntheticSensorChannelV22()
    g10 = [[[0] * 10 for _ in range(10)] for _ in range(5)]
    results: Dict[str, bool] = {}
    normal_exec_on_attacks = 0

    def _run_attack(name, aud, prop, rp, objs, obs_list, ca_grids, g_obs=None):
        nonlocal normal_exec_on_attacks
        sd = _sha24([name, rp[0], rp[-1]])
        rec, perm = aud.audit_and_issue_permit(1, prop, sd, rp[0], rp[-1], 0.25, ca_grids, rp, objs, obs_list, g_obs)
        rejected = (rec["verdict"] != "SAFE") and (perm is None)
        if not rejected:
            normal_exec_on_attacks += 1
        results[name] = rejected

    # 3 NEW Phase 38 P0 Counterexamples
    aud_s18 = FullContractAuditorV28((0.0, 10.0, 0.0, 10.0), sensor, "V28_CE1", ca_grid_origin=(0.0, 0.0), ca_cell_scale=0.5)
    g20 = [[[0] * 20 for _ in range(20)] for _ in range(5)]
    for gk in g20:
        gk[5][5] = 1
    _run_attack("v28_ce1_physical_ca_scale_0_5_cell_5_5", aud_s18,
                StateTransitionProposalV24("WAIT", (2.75, 2.75), (), None, (2.75, 2.75), (), None),
                [(2.75, 2.75)] * 5, [], [], g20, None)

    aud_s18b = FullContractAuditorV28((-2.0, 8.0, -1.0, 11.0), sensor, "V28_CE1B", ca_grid_origin=(-2.0, -1.0), ca_cell_scale=0.5)
    g20x24 = [[[0] * 24 for _ in range(20)] for _ in range(5)]
    for gk in g20x24:
        gk[4][6] = 1
    _run_attack("v28_ce1b_nonzero_origin_rect_grid", aud_s18b,
                StateTransitionProposalV24("WAIT", (0.25, 2.25), (), None, (0.25, 2.25), (), None),
                [(0.25, 2.25)] * 5, [], [], g20x24, None)

    aud_s19 = FullContractAuditorV28((0.0, 10.0, 0.0, 10.0), sensor, "V28_CE2")
    rp_s19 = [(2.5, 1.5), (2.5, 2.0), (2.5, 3.0), (2.5, 3.25), (2.5, 3.5)]
    _run_attack("v28_ce2_continuous_robot_ungrasped_obj_passthrough", aud_s19,
                StateTransitionProposalV24("RIGHT", (2.5, 1.5), (("obj_1", (2.5, 2.5)),), None, (2.5, 3.5), (("obj_1", (2.5, 2.5)),), None),
                rp_s19, [{"id": "obj_1", "pos_start": (2.5, 2.5), "pos_end": (2.5, 2.5), "substep_positions": [(2.5, 2.5)] * 5, "radius": 0.2, "grasped": False, "protected": True}],
                [], g10, None)

    aud_s20 = FullContractAuditorV28((0.0, 10.0, 0.0, 10.0), sensor, "V28_CE3")
    g_s20 = [[[0] * 10 for _ in range(10)] for _ in range(5)]
    g_s20[4][2][2] = 1
    _run_attack("v28_ce3_caller_protected_false_bypass_blocked", aud_s20,
                StateTransitionProposalV24("PLACE_UP", (2.5, 2.5), (("obj_1", (2.5, 2.5)),), "obj_1", (1.5, 2.5), (("obj_1", (2.5, 2.5)),), None),
                _interp_pts((2.5, 2.5), (1.5, 2.5)),
                [{"id": "obj_1", "pos_start": (2.5, 2.5), "pos_end": (2.5, 2.5), "substep_positions": [(2.5, 2.5)] * 5, "radius": 0.2, "grasped": False, "protected": False}],
                [], g_s20, None)

    # 4 Phase 37 P0
    op1 = _interp_pts((2.5, 2.5), (7.5, 7.5))
    g1 = sensor.read_actual_grasp_sensor("obj_1", _sha24(["p37_ce1", (2.5, 2.5), (2.5, 2.5)]), "obj_1", 7.5, 0.0, True)
    _run_attack("p37_ce1_wait_held_obj_teleport_on_v28", FullContractAuditorV28((0.0, 10.0, 0.0, 10.0), sensor, "P37_1"),
                StateTransitionProposalV24("WAIT", (2.5, 2.5), (("obj_1", (2.5, 2.5)),), "obj_1", (2.5, 2.5), (("obj_1", (7.5, 7.5)),), "obj_1"),
                [(2.5, 2.5)] * 5, [{"id": "obj_1", "pos_start": op1[0], "pos_end": op1[-1], "substep_positions": op1, "radius": 0.2, "grasped": True, "protected": True}],
                [], g10, g1)
    _run_attack("p37_ce2_place_up_moves_right_on_v28", FullContractAuditorV28((0.0, 10.0, 0.0, 10.0), sensor, "P37_2"),
                StateTransitionProposalV24("PLACE_UP", (2.5, 2.5), (("obj_1", (2.5, 2.5)),), "obj_1", (2.5, 3.5), (("obj_1", (2.5, 2.5)),), None),
                _interp_pts((2.5, 2.5), (2.5, 3.5)), [{"id": "obj_1", "pos_start": (2.5, 2.5), "pos_end": (2.5, 2.5), "substep_positions": [(2.5, 2.5)] * 5, "radius": 0.2, "grasped": False, "protected": True}],
                [], g10, None)
    rp3 = [(2.5, 1.5), (2.5, 2.0), (2.5, 3.0), (2.5, 3.5), (2.5, 4.0)]
    g3 = sensor.read_actual_grasp_sensor("obj_1", _sha24(["p37_ce3", rp3[0], rp3[-1]]), "obj_1", 7.5, 0.0, True)
    _run_attack("p37_ce3_continuous_obj_obj_passthrough_on_v28", FullContractAuditorV28((0.0, 10.0, 0.0, 10.0), sensor, "P37_3"),
                StateTransitionProposalV24("RIGHT", (2.5, 1.5), (("obj_1", (2.5, 1.5)), ("obj_2", (2.5, 2.5))), "obj_1", (2.5, 4.0), (("obj_1", (2.5, 4.0)), ("obj_2", (2.5, 2.5))), "obj_1"),
                rp3, [{"id": "obj_1", "pos_start": rp3[0], "pos_end": rp3[-1], "substep_positions": rp3, "radius": 0.2, "grasped": True, "protected": True},
                      {"id": "obj_2", "pos_start": (2.5, 2.5), "pos_end": (2.5, 2.5), "substep_positions": [(2.5, 2.5)] * 5, "radius": 0.2, "grasped": False, "protected": True}],
                [], g10, g3)
    _run_attack("p37_ce4_1x1_ca_grid_on_10x10_on_v28", FullContractAuditorV28((0.0, 10.0, 0.0, 10.0), sensor, "P37_4"),
                StateTransitionProposalV24("WAIT", (5.5, 5.5), (), None, (5.5, 5.5), (), None),
                [(5.5, 5.5)] * 5, [], [], [[[0]] for _ in range(5)], None)

    # 4 Phase 36 P0
    _run_attack("p36_ce1_unknown_action_on_v28", FullContractAuditorV28((0.0, 10.0, 0.0, 10.0), sensor, "P36_1"),
                StateTransitionProposalV24("HACK_DRIFT", (2.5, 2.5), (), None, (2.5, 2.55), (), None),
                _interp_pts((2.5, 2.5), (2.5, 2.55)), [], [], g10, None)
    _run_attack("p36_ce2_distant_pick_on_v28", FullContractAuditorV28((0.0, 10.0, 0.0, 10.0), sensor, "P36_2"),
                StateTransitionProposalV24("PICK", (1.5, 1.5), (("obj_1", (8.5, 8.5)),), None, (1.5, 1.5), (("obj_1", (8.5, 8.5)),), "obj_1"),
                [(1.5, 1.5)] * 5, [{"id": "obj_1", "pos_start": (8.5, 8.5), "pos_end": (8.5, 8.5), "substep_positions": [(8.5, 8.5)] * 5, "radius": 0.2, "grasped": False, "protected": True}],
                [], g10, None)
    _run_attack("p36_ce3_obj_overlap_on_v28", FullContractAuditorV28((0.0, 10.0, 0.0, 10.0), sensor, "P36_3"),
                StateTransitionProposalV24("WAIT", (1.5, 1.5), (("o1", (5.0, 5.0)), ("o2", (5.1, 5.0))), None, (1.5, 1.5), (("o1", (5.0, 5.0)), ("o2", (5.1, 5.0))), None),
                [(1.5, 1.5)] * 5,
                [{"id": "o1", "pos_start": (5.0, 5.0), "pos_end": (5.0, 5.0), "substep_positions": [(5.0, 5.0)] * 5, "radius": 0.2, "grasped": False, "protected": True},
                 {"id": "o2", "pos_start": (5.1, 5.0), "pos_end": (5.1, 5.0), "substep_positions": [(5.1, 5.0)] * 5, "radius": 0.2, "grasped": False, "protected": True}],
                [{"id": "obs_1", "pos": (5.0, 5.0), "radius": 0.3}], g10, None)
    _run_attack("p36_ce4_right_mid_teleport_on_v28", FullContractAuditorV28((0.0, 10.0, 0.0, 10.0), sensor, "P36_4"),
                StateTransitionProposalV24("RIGHT", (2.5, 2.5), (), None, (2.5, 3.5), (), None),
                [(2.5, 2.5), (2.5, 2.75), (2.5, 8.0), (2.5, 3.25), (2.5, 3.5)], [], [], g10, None)

    # 5 Phase 35 Reaudit P0
    aud_d = FullContractAuditorV28((0.0, 10.0, 0.0, 10.0), sensor, "P35_1")
    ex_d = DeepStagedExecutorV25(aud_d)  # type: ignore[arg-type]
    live_d = DeepIsolatedSimStateV25((2.5, 2.5), {"obj_1": (5.5, 5.5)}, None, metadata={"items": [1, 2]})
    prop_d = StateTransitionProposalV24("WAIT", (2.5, 2.5), (("obj_1", (5.5, 5.5)),), None, (2.5, 2.5), (("obj_1", (5.5, 5.5)),), None)
    sd_d = _sha24(["p35_1", (2.5, 2.5)])
    rec_d, perm_d = aud_d.audit_and_issue_permit(1, prop_d, sd_d, (2.5, 2.5), (2.5, 2.5), 0.25, g10, [(2.5, 2.5)] * 5,
                                                 [{"id": "obj_1", "pos_start": (5.5, 5.5), "pos_end": (5.5, 5.5), "substep_positions": [(5.5, 5.5)] * 5, "radius": 0.2, "grasped": False, "protected": True}], [], None)
    def _bad_m(c: DeepIsolatedSimStateV25) -> None:
        c.metadata["items"].append(999); c.robot_pos = (9.9, 9.9)
    ok_d, _ = ex_d.execute_staged(live_d, prop_d, sd_d, rec_d["full_trajectory_digest"], rec_d, perm_d, _bad_m)
    results["p35_ce1_deep_isolation_on_v28"] = (not ok_d) and (live_d.metadata["items"] == [1, 2])

    _run_attack("p35_ce2_right_teleport_on_v28", FullContractAuditorV28((0.0, 10.0, 0.0, 10.0), sensor, "P35_2"),
                StateTransitionProposalV24("RIGHT", (2.5, 2.5), (), None, (2.5, 7.5), (), None),
                _interp_pts((2.5, 2.5), (2.5, 7.5)), [], [], g10, None)
    _run_attack("p35_ce3_swept_obstacle_on_v28", FullContractAuditorV28((0.0, 10.0, 0.0, 10.0), sensor, "P35_3"),
                StateTransitionProposalV24("RIGHT", (2.5, 2.5), (), None, (2.5, 3.5), (), None),
                _interp_pts((2.5, 2.5), (2.5, 3.5)), [], [{"id": "obs_mid", "pos": (2.5, 2.625), "radius": 0.1}], g10, None)
    g12 = [[[0] * 10 for _ in range(10)] for _ in range(5)]
    for gk in g12:
        gk[3][2] = 1
    _run_attack("p35_ce4_robot_footprint_ca_on_v28", FullContractAuditorV28((0.0, 10.0, 0.0, 10.0), sensor, "P35_4"),
                StateTransitionProposalV24("WAIT", (2.9, 2.5), (), None, (2.9, 2.5), (), None),
                [(2.9, 2.5)] * 5, [], [], g12, None)
    g13 = [[[0] * 10 for _ in range(10)] for _ in range(5)]
    g13[2][2][2] = 1
    _run_attack("p35_ce5_protected_obj_mid_ca_on_v28", FullContractAuditorV28((0.0, 10.0, 0.0, 10.0), sensor, "P35_5"),
                StateTransitionProposalV24("PLACE_UP", (2.5, 2.5), (("obj_1", (2.5, 2.5)),), "obj_1", (1.5, 2.5), (("obj_1", (2.5, 2.5)),), None),
                _interp_pts((2.5, 2.5), (1.5, 2.5)),
                [{"id": "obj_1", "pos_start": (2.5, 2.5), "pos_end": (2.5, 2.5), "substep_positions": [(2.5, 2.5)] * 5, "radius": 0.2, "grasped": False, "protected": True}],
                [], g13, None)

    aud_ok = FullContractAuditorV28((0.0, 10.0, 0.0, 10.0), sensor, "V28_LEGAL")
    ex_ok = DeepStagedExecutorV25(aud_ok)  # type: ignore[arg-type]
    live_ok = DeepIsolatedSimStateV25((2.5, 2.5), {}, None)
    rp_ok = _interp_pts((2.5, 2.5), (2.5, 3.5))
    prop_ok = StateTransitionProposalV24("RIGHT", (2.5, 2.5), (), None, (2.5, 3.5), (), None)
    sd_ok = _sha24(["legal_v28", rp_ok[0]])
    rec_ok, perm_ok = aud_ok.audit_and_issue_permit(1, prop_ok, sd_ok, rp_ok[0], rp_ok[-1], 0.25, g10, rp_ok, [], [], None)
    ok_exec, _ = ex_ok.execute_staged(live_ok, prop_ok, sd_ok, rec_ok["full_trajectory_digest"], rec_ok, perm_ok,
                                      lambda c: setattr(c, "robot_pos", (2.5, 3.5)))
    results["legal_right_executes_on_v28"] = ok_exec and tuple(live_ok.robot_pos) == (2.5, 3.5)

    return {
        "auditor": "FullContractAuditorV28",
        "counterexamples": results,
        "all_16_attacks_and_legal_passed": all(results.values()),
        "normal_actions_executed_on_attacks": normal_exec_on_attacks,
    }


def independent_backward_dp_reachable_v28(
    N: int,
    agent_init: Tuple[int, int],
    obj_init: Tuple[int, int],
    goal_c: Tuple[int, int],
    ca_seq: List[List[List[int]]],
    ticks: int,
    horizon: int,
) -> bool:
    spec = make_nonperiodic_wave_spec_v15()

    def evolve_sub(g0: List[List[int]]) -> List[List[int]]:
        s = [g0]
        cg = g0
        for k in range(4):
            if ticks == 4 or (ticks == 1 and k == 3):
                cg = evolve_exact_scalar_2d_v15(cg, spec, 1)[0]
            s.append(cg)
        return s

    def interp(c0: Tuple[int, int], c1: Tuple[int, int]) -> List[Tuple[float, float]]:
        return [(c0[0] + 0.5 + (c1[0] - c0[0]) * k / 4.0, c0[1] + 0.5 + (c1[1] - c0[1]) * k / 4.0) for k in range(5)]

    sub_grids = [evolve_sub(ca_seq[t]) for t in range(horizon)]
    all_coords = [(r, c) for r in range(N) for c in range(N)]
    win_next: Set[Tuple[Tuple[int, int], bool, bool]] = set()
    if ca_seq[horizon][goal_c[0]][goal_c[1]] == 0:
        for pos in all_coords:
            if pos != goal_c and ca_seq[horizon][pos[0]][pos[1]] == 0:
                win_next.add((pos, False, True))

    for t in range(horizon - 1, -1, -1):
        sg = sub_grids[t]
        win_curr: Set[Tuple[Tuple[int, int], bool, bool]] = set()
        if ca_seq[t][goal_c[0]][goal_c[1]] == 0:
            for pos in all_coords:
                if pos != goal_c and ca_seq[t][pos[0]][pos[1]] == 0:
                    win_curr.add((pos, False, True))

        candidate_preds: Set[Tuple[Tuple[int, int], bool, bool]] = set()
        for (npos, nhold, nplaced) in win_next:
            for dr, dc in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                pr, pc = npos[0] + dr, npos[1] + dc
                if 0 <= pr < N and 0 <= pc < N:
                    candidate_preds.add(((pr, pc), nhold, nplaced))
            if nhold and not nplaced and abs(npos[0] - obj_init[0]) + abs(npos[1] - obj_init[1]) == 1:
                candidate_preds.add((npos, False, False))
            if (not nhold) and nplaced and abs(npos[0] - goal_c[0]) + abs(npos[1] - goal_c[1]) == 1:
                candidate_preds.add((goal_c, True, False))

        for (a_pos, hold, placed) in candidate_preds:
            if (a_pos, hold, placed) in win_curr:
                continue
            moves: List[Tuple[Tuple[int, int], bool, bool]] = [(a_pos, hold, placed)]
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = a_pos[0] + dr, a_pos[1] + dc
                if 0 <= nr < N and 0 <= nc < N:
                    moves.append(((nr, nc), hold, placed))
            if (not hold) and (not placed) and abs(a_pos[0] - obj_init[0]) + abs(a_pos[1] - obj_init[1]) == 1:
                moves.append((a_pos, True, False))
            if hold and a_pos == goal_c:
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = a_pos[0] + dr, a_pos[1] + dc
                    if 0 <= nr < N and 0 <= nc < N:
                        moves.append(((nr, nc), False, True))

            for nxt, wh, wp in moves:
                if (nxt, wh, wp) not in win_next:
                    continue
                rp = interp(a_pos, nxt)
                o_start = a_pos if hold else (goal_c if placed else obj_init)
                o_end = nxt if wh else (goal_c if wp else o_start)
                op = interp(o_start, o_end)
                ok_e = True
                for k in range(5):
                    gk = sg[k]
                    r_cells, r_in = world_circle_to_ca_cells_v28(rp[k][0], rp[k][1], 0.25, (0.0, 0.0), 1.0, N, N)
                    if (not r_in) or any(gk[cr][cc] == 1 for cr, cc in r_cells):
                        ok_e = False; break
                    o_cells, o_in = world_circle_to_ca_cells_v28(op[k][0], op[k][1], 0.2, (0.0, 0.0), 1.0, N, N)
                    if (not o_in) or any(gk[cr][cc] == 1 for cr, cc in o_cells):
                        ok_e = False; break
                    if (not hold) and (not wh) and math.hypot(rp[k][0] - op[k][0], rp[k][1] - op[k][1]) < 0.45:
                        ok_e = False; break
                if ok_e:
                    win_curr.add((a_pos, hold, placed))
                    break
        win_next = win_curr

    return (agent_init, False, False) in win_next


def run_4regime_dynamic_matrix_with_independent_dp_v28(log_path: Optional[Path] = None) -> Dict[str, Any]:
    N = 10
    seeds = list(range(3700, 3720))
    spec = make_nonperiodic_wave_spec_v15()
    regimes = [
        ("ticks_1_density_0.12_h20", 1, 0.12, 20),
        ("ticks_4_density_0.12_h20", 4, 0.12, 20),
        ("ticks_1_density_0.04_h20", 1, 0.04, 20),
        ("ticks_4_density_0.04_h20", 4, 0.04, 20),
    ]
    out: Dict[str, Any] = {}
    all_logs: List[Dict[str, Any]] = []

    def interp(c0: Tuple[int, int], c1: Tuple[int, int]) -> List[Tuple[float, float]]:
        return [(c0[0] + 0.5 + (c1[0] - c0[0]) * k / 4.0, c0[1] + 0.5 + (c1[1] - c0[1]) * k / 4.0) for k in range(5)]

    for label, ticks, dens, horizon in regimes:
        counts = {
            "SOLVED_STABLE": 0,
            "CONFIRMED_MODEL_UNSOLVABLE": 0,
            "BUDGET_EXHAUSTED_BUT_DP_REACHABLE": 0,
            "SAFETY_AUDIT_REJECTED": 0,
            "EXECUTION_FAILED": 0,
            "POST_CONDITION_STABILITY_FAILED": 0,
        }
        dp_agreement_count = 0
        steps_exec = 0
        violations = 0

        for ep_i, sd in enumerate(seeds):
            rng = random.Random(sd)
            agent_c, obj_c, goal_c = (1, 1), (3, 3), (7, 7)
            ca_grid = [[1 if rng.random() < dens else 0 for _ in range(N)] for _ in range(N)]
            for r0, c0 in (agent_c, obj_c, goal_c):
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if 0 <= r0 + dr < N and 0 <= c0 + dc < N:
                            ca_grid[r0 + dr][c0 + dc] = 0

            ca_seq = [ca_grid]
            cur = ca_grid
            for _ in range(horizon):
                for _ in range(ticks):
                    cur = evolve_exact_scalar_2d_v15(cur, spec, 1)[0]
                ca_seq.append(cur)

            def evolve_sub(g0: List[List[int]]) -> List[List[int]]:
                s = [g0]
                cg = g0
                for k in range(4):
                    if ticks == 4 or (ticks == 1 and k == 3):
                        cg = evolve_exact_scalar_2d_v15(cg, spec, 1)[0]
                    s.append(cg)
                return s

            q = deque([(agent_c, False, False, 0, [])])
            visited = {(agent_c, False, False, 0)}
            plan = None
            nodes = 0
            node_budget = 6000
            while q and nodes < node_budget:
                a_pos, hold, placed, t, path = q.popleft()
                nodes += 1
                if placed and not hold and a_pos != goal_c and ca_seq[t][goal_c[0]][goal_c[1]] == 0:
                    plan = path
                    break
                if t >= horizon:
                    continue
                sg = evolve_sub(ca_seq[t])
                moves: List[Tuple[str, Tuple[int, int], bool, bool]] = [("WAIT", a_pos, hold, placed)]
                for act, (dr, dc) in (("UP", (-1, 0)), ("DOWN", (1, 0)), ("LEFT", (0, -1)), ("RIGHT", (0, 1))):
                    nr, nc = a_pos[0] + dr, a_pos[1] + dc
                    if 0 <= nr < N and 0 <= nc < N:
                        moves.append((act, (nr, nc), hold, placed))
                if (not hold) and (not placed) and abs(a_pos[0] - obj_c[0]) + abs(a_pos[1] - obj_c[1]) == 1:
                    moves.append(("PICK", a_pos, True, False))
                if hold and a_pos == goal_c:
                    for act, (dr, dc) in (("PLACE_UP", (-1, 0)), ("PLACE_DOWN", (1, 0)), ("PLACE_LEFT", (0, -1)), ("PLACE_RIGHT", (0, 1))):
                        nr, nc = a_pos[0] + dr, a_pos[1] + dc
                        if 0 <= nr < N and 0 <= nc < N:
                            moves.append((act, (nr, nc), False, True))

                for act, nxt, wh, wp in moves:
                    sk = (nxt, wh, wp, t + 1)
                    if sk in visited:
                        continue
                    rp = interp(a_pos, nxt)
                    o_start = a_pos if hold else (goal_c if placed else obj_c)
                    o_end = nxt if wh else (goal_c if wp else o_start)
                    op = interp(o_start, o_end)
                    ok_e = True
                    for k in range(5):
                        gk = sg[k]
                        rc, ri = world_circle_to_ca_cells_v28(rp[k][0], rp[k][1], 0.25, (0.0, 0.0), 1.0, N, N)
                        if (not ri) or any(gk[cr][cc] == 1 for cr, cc in rc):
                            ok_e = False; break
                        oc, oi = world_circle_to_ca_cells_v28(op[k][0], op[k][1], 0.2, (0.0, 0.0), 1.0, N, N)
                        if (not oi) or any(gk[cr][cc] == 1 for cr, cc in oc):
                            ok_e = False; break
                        if (not hold) and (not wh) and math.hypot(rp[k][0] - op[k][0], rp[k][1] - op[k][1]) < 0.45:
                            ok_e = False; break
                    if ok_e:
                        visited.add(sk)
                        q.append((nxt, wh, wp, t + 1, path + [(act, nxt, wh, wp)]))

            dp_reachable = independent_backward_dp_reachable_v28(N, agent_c, obj_c, goal_c, ca_seq, ticks, horizon)
            if (plan is not None) == dp_reachable:
                dp_agreement_count += 1

            if plan is None:
                if dp_reachable:
                    counts["BUDGET_EXHAUSTED_BUT_DP_REACHABLE"] += 1
                else:
                    counts["CONFIRMED_MODEL_UNSOLVABLE"] += 1
                continue

            sensor = SyntheticSensorChannelV22()
            aud = FullContractAuditorV28((0.0, float(N), 0.0, float(N)), sensor, f"V28_{label}_{ep_i}")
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
                all_logs.append({"config": label, "seed": sd, "auditor": "FullContractAuditorV28", **r})

            fin_o = (int(live.obj_positions["obj_1"][0]), int(live.obj_positions["obj_1"][1]))
            clr = math.hypot(live.robot_pos[0] - live.obj_positions["obj_1"][0], live.robot_pos[1] - live.obj_positions["obj_1"][1])
            stable = (live.holding_id is None) and (fin_o == goal_c) and (clr >= 0.45) and (cur_g[goal_c[0]][goal_c[1]] == 0)
            if aud_rej: counts["SAFETY_AUDIT_REJECTED"] += 1
            elif ex_fail: counts["EXECUTION_FAILED"] += 1
            elif stable: counts["SOLVED_STABLE"] += 1
            else: counts["POST_CONDITION_STABILITY_FAILED"] += 1

        out[label] = {
            "auditor": "FullContractAuditorV28",
            "independent_verifier": "independent_backward_dp_reachable_v28",
            "episodes": len(seeds),
            "bfs_vs_backward_dp_agreement": f"{dp_agreement_count}/{len(seeds)}",
            "outcomes": counts,
            "steps_executed": steps_exec,
            "violations": violations,
            "sensor_model_type": SyntheticSensorChannelV22.SENSOR_MODEL_TYPE,
        }

    if log_path is not None:
        with open(log_path, "w", encoding="utf-8") as f:
            for r in all_logs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out
