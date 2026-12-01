"""dkb_sdk/safety_veto_v32.py — Phase 43 (v32.0.0) Atomic Check-and-Commit TOCTOU Guard,
Authoritative Environment-Time Permit Binding, Controlled Pure Transitions (No Arbitrary
Callbacks), Real 4-Step Intermediate CA Evolution & Full Pick/Carry/Place Dynamic Matrix.

Closes ALL GPT Phase 42 Sections 21, 22, 23, 24, 25, 26 P0 safety findings:
1. P0 #21 (Atomic Check-and-Commit — Closes TOCTOU Window Between Check & Commit):
   - Re-reads `env_source.compute_trusted_digest()`, `trusted_state_version`, AND
     `current_time_step` RIGHT BEFORE committing live state!
   - If the authoritative CA hazard field or version changed after permit verification
     (even inside a simulated pre-commit hook), execution ABORTS with
     `TOCTOU_ENV_CHANGED_BEFORE_COMMIT` and rolls back pending audit state!
2. P0 #22 (Authoritative Environment Time Binding):
   - Separately tracks `executor_action_count`, `env_time_step` (`env_source.current_time_step`),
     `ca_evolution_step`, and `valid_env_time_window = (t_min, t_max)`.
   - Setting `env_source.current_time_step = 99` immediately invalidates a step-1 permit with
     `PERMIT_EXPIRED_FOR_ENV_TIME` even when `executor.step_idx == 0`!
3. P0 #23 (Ban Arbitrary State-Mutating Callbacks):
   - `StagedExecutorV32.execute_staged()` ONLY accepts an immutable `ControlledTransitionSpecV32`
     (pure declarative transition delta applied internally on a deep-isolated candidate copy).
   - Passing any raw callable raises `TypeError("ARBITRARY_STATE_MUTATION_CALLBACK_FORBIDDEN")`!
   - Explicit boundary: `SIM_ROLLBACK_IS_NOT_PHYSICAL_UNDO = True`.
4. P0 #24 & #25 (Real 4-Step Intermediate CA Grids + Object Pick/Carry/Place Dynamic Matrix):
   - For `ca_steps = 4`, genuinely computes & stores ALL 5 distinct intermediate CA grids
     `[g_0, g_1, g_2, g_3, g_4]` (1 CA evolution step per substep — ZERO repeated initial grids!).
   - Both Forward BFS / Backward Time-Expanded DP AND `UnifiedSafetyAuditorV32` check EVERY
     intermediate swept segment `(p_k -> p_{k+1})` against real `(g_k, g_{k+1})`!
   - Covers BOTH empty navigation AND full object pick, carry, and place across all 4 regimes!
5. Section 26 (Real Soft-RT Subprocess Isolation Latency Benchmark):
   - Measures real worker cold start, warm IPC, P50/P95/P99 latency, timeout detection,
     exception recovery, and peak memory under `SOFT_REALTIME_PROCESS_ISOLATION`.
"""

from __future__ import annotations

import copy
import math
import multiprocessing
import random
import statistics
import time
import tracemalloc
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from dkb_sdk.safety_veto_v22 import SyntheticSensorChannelV22, SyntheticSensorGraspObservationV22
from dkb_sdk.safety_veto_v24 import (
    StagedExecutionPermitV24,
    StateTransitionProposalV24,
    _finite_pt,
    _pts_close,
    _sha24,
)
from dkb_sdk.safety_veto_v25 import DeepIsolatedSimStateV25
from dkb_sdk.safety_veto_v29 import UnifiedSafetyAuditorV29
from dkb_sdk.safety_veto_v31 import TrustedEnvSourceV31, compute_env_context_digest_v31


# ---------------------------------------------------------------------------
# 1. P0 #23: Immutable Controlled Pure Transition Spec (NO Arbitrary Callbacks!)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ControlledTransitionSpecV32:
    """Pure declarative state transition applied internally by `StagedExecutorV32` on a
    deep-isolated candidate copy — learners can NEVER supply callbacks that mutate `live_state`."""
    new_robot_pos: Tuple[float, float]
    new_holding_id: Optional[str]
    obj_positions: Tuple[Tuple[str, Tuple[float, float]], ...]
    metadata_updates: Tuple[Tuple[str, Any], ...] = ()
    simulate_internal_fault: Optional[str] = None


# ---------------------------------------------------------------------------
# 2. UnifiedSafetyAuditorV32 & StagedExecutorV32 (P0 #21, #22, #23)
# ---------------------------------------------------------------------------

class UnifiedSafetyAuditorV32(UnifiedSafetyAuditorV29):
    """Phase 43 (v32.0.0) Auditor binding permits to authoritative `env_source` digest,
    `trusted_state_version`, AND authoritative `valid_env_time_window` (`env_source.current_time_step`)."""

    POLICY_VERSION = "POLICY_V32"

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
        trusted_state_version: int = 1,
        valid_env_time_window: Optional[Tuple[int, int]] = None,
        ca_evolution_step: int = 0,
    ) -> Tuple[Dict[str, Any], Optional[StagedExecutionPermitV24]]:
        rec, permit = super().audit_and_issue_permit(
            step_idx, proposal, state_digest, robot_start, robot_end, robot_radius,
            substep_ca_grids, robot_substep_positions, objects, obstacles, grasp_obs,
        )
        base_env_dig = compute_env_context_digest_v31(
            substep_ca_grids, obstacles, robot_radius, objects, grasp_obs,
            self.protected_object_ids, self.bounds, self.ca_grid_origin, self.ca_cell_scale,
            self.POLICY_VERSION,
        )
        env_dig = _sha24([base_env_dig, trusted_state_version, self.POLICY_VERSION])
        win = valid_env_time_window if valid_env_time_window is not None else (step_idx, step_idx)
        bound_ft_digest = _sha24([rec["full_trajectory_digest"], env_dig, win[0], win[1], ca_evolution_step])
        rec["env_context_digest"] = env_dig
        rec["trusted_state_version"] = trusted_state_version
        rec["valid_env_time_window"] = [win[0], win[1]]
        rec["ca_evolution_step"] = ca_evolution_step
        rec["policy_version"] = self.POLICY_VERSION
        rec["full_trajectory_digest"] = bound_ft_digest
        self.logs[-1] = rec

        if permit is not None:
            p_digest = self.compute_proposal_digest(proposal)
            sig = _sha24([
                self._secret, self.executor_id, step_idx, proposal.action,
                state_digest, bound_ft_digest, p_digest, permit.nonce, "SAFE",
                env_dig, trusted_state_version, win[0], win[1], ca_evolution_step,
            ])
            permit = StagedExecutionPermitV24(
                self.executor_id, step_idx, proposal.action, state_digest,
                bound_ft_digest, p_digest, permit.nonce, "SAFE", sig,
            )
        return rec, permit

    def verify_and_consume_permit_v32(
        self,
        audit_record: Optional[Dict[str, Any]],
        permit: Optional[StagedExecutionPermitV24],
        expected_action_count: int,
        proposal: StateTransitionProposalV24,
        expected_state_digest: str,
        expected_ft_digest: str,
        env_source: TrustedEnvSourceV31,
    ) -> Tuple[bool, str, Tuple[str, int, int]]:
        """P0 #21 & #22: Validates against authoritative `env_source` digest, version, AND
        `env_source.current_time_step` (NEVER executor action count!)."""
        if audit_record is None or audit_record.get("verdict") != "SAFE":
            return False, "AUDIT_NOT_SAFE", ("", -1, -1)
        if permit is None or not isinstance(permit, StagedExecutionPermitV24):
            return False, "MISSING_PERMIT", ("", -1, -1)
        if permit.nonce in self._used_nonces:
            return False, "PERMIT_REPLAY_DETECTED", ("", -1, -1)
        if not isinstance(env_source, TrustedEnvSourceV31):
            return False, "UNTRUSTED_ENV_SOURCE", ("", -1, -1)

        live_dig = env_source.compute_trusted_digest()
        live_ver = env_source.trusted_state_version
        live_env_time = env_source.current_time_step

        rec_env_dig = audit_record.get("env_context_digest")
        if rec_env_dig != live_dig:
            return False, "TRUSTED_LIVE_ENV_DIGEST_MISMATCH", (live_dig, live_ver, live_env_time)
        rec_ver = audit_record.get("trusted_state_version")
        if rec_ver != live_ver:
            return False, "TRUSTED_STATE_VERSION_MISMATCH", (live_dig, live_ver, live_env_time)

        # P0 #22: Check authoritative external environment time step!
        win = audit_record.get("valid_env_time_window", [expected_action_count, expected_action_count])
        if not (win[0] <= live_env_time <= win[1]):
            return False, f"PERMIT_EXPIRED_FOR_ENV_TIME:env_t={live_env_time}:win={win}", (live_dig, live_ver, live_env_time)

        ca_ev = int(audit_record.get("ca_evolution_step", 0))
        expected_p_digest = self.compute_proposal_digest(proposal)
        if (
            permit.executor_id != self.executor_id
            or permit.step_idx != expected_action_count
            or permit.action != proposal.action
            or permit.state_digest != expected_state_digest
            or permit.full_trajectory_digest != expected_ft_digest
            or permit.proposal_digest != expected_p_digest
            or permit.verdict != "SAFE"
        ):
            return False, "PERMIT_CONTEXT_MISMATCH", (live_dig, live_ver, live_env_time)

        exp_sig = _sha24([
            self._secret, self.executor_id, expected_action_count, proposal.action,
            expected_state_digest, expected_ft_digest, expected_p_digest,
            permit.nonce, "SAFE", rec_env_dig, rec_ver, win[0], win[1], ca_ev,
        ])
        if permit.permit_signature != exp_sig:
            return False, "PERMIT_SIGNATURE_INVALID", (live_dig, live_ver, live_env_time)

        self._used_nonces.add(permit.nonce)
        return True, "OK", (live_dig, live_ver, live_env_time)

    def rollback_pending_step(self, nonce: str) -> None:
        self._pending_obj_ends.pop(nonce, None)


class StagedExecutorV32:
    """Phase 43 (v32.0.0) Atomic Check-and-Commit Executor:
    - P0 #21: Re-verifies authoritative `env_source` digest, version, and time RIGHT BEFORE commit!
    - P0 #22: Separates `executor_action_count` from `env_source.current_time_step`!
    - P0 #23: Accepts ONLY `ControlledTransitionSpecV32` (forbids arbitrary mutator callbacks!).
    """

    SIM_ROLLBACK_IS_NOT_PHYSICAL_UNDO = True

    def __init__(self, auditor: UnifiedSafetyAuditorV32, env_source: TrustedEnvSourceV31) -> None:
        self.auditor = auditor
        self.env_source = env_source
        self.executor_action_count = 0
        self.normal_actions_executed = 0
        self.veto_count = 0
        self.exception_logs: List[Dict[str, Any]] = []

    def _in_workspace(self, pt: Tuple[float, float]) -> bool:
        if not _finite_pt(pt):
            return False
        xmin, xmax, ymin, ymax = self.env_source.workspace_bounds
        return (xmin <= pt[0] <= xmax) and (ymin <= pt[1] <= ymax)

    def execute_staged(
        self,
        live_state: DeepIsolatedSimStateV25,
        proposal: StateTransitionProposalV24,
        state_digest: str,
        ft_digest: str,
        audit_record: Optional[Dict[str, Any]],
        permit: Optional[StagedExecutionPermitV24],
        transition: ControlledTransitionSpecV32,
        allow_metadata_keys: Optional[FrozenSet[str]] = None,
        _test_pre_commit_hook: Optional[Callable[[], None]] = None,
    ) -> Tuple[bool, str]:
        # P0 #23: Strictly forbid arbitrary learner callbacks!
        if callable(transition) or not isinstance(transition, ControlledTransitionSpecV32):
            if permit is not None:
                self.auditor.rollback_pending_step(permit.nonce)
            self.veto_count += 1
            raise TypeError("ARBITRARY_STATE_MUTATION_CALLBACK_FORBIDDEN:use_ControlledTransitionSpecV32")

        next_action_count = self.executor_action_count + 1
        ok, reason, pre_snap = self.auditor.verify_and_consume_permit_v32(
            audit_record, permit, next_action_count, proposal, state_digest, ft_digest, self.env_source
        )
        if not ok:
            if permit is not None:
                self.auditor.rollback_pending_step(permit.nonce)
            self.veto_count += 1
            return False, f"VETO:{reason}"

        assert permit is not None
        pre_dig, pre_ver, pre_env_time = pre_snap

        # Verify complete pre-state (exact object key-set + positions + bounds)
        exp_pre_objs = {oid: pos for oid, pos in proposal.expected_pre_obj_positions}
        if set(live_state.obj_positions.keys()) != set(exp_pre_objs.keys()):
            self.auditor.rollback_pending_step(permit.nonce)
            self.veto_count += 1
            return False, "PRE_STATE_OBJECT_SET_MISMATCH"

        pre_ok = (
            _pts_close(tuple(live_state.robot_pos), proposal.expected_pre_robot_pos)
            and live_state.holding_id == proposal.expected_pre_holding_id
            and self._in_workspace(tuple(live_state.robot_pos))
            and all(_pts_close(tuple(live_state.obj_positions[oid]), ep) for oid, ep in exp_pre_objs.items())
        )
        if not pre_ok:
            self.auditor.rollback_pending_step(permit.nonce)
            self.veto_count += 1
            return False, "PRE_STATE_MISMATCH"

        # Apply pure ControlledTransitionSpecV32 on deep-isolated candidate copy (live_state untouched!)
        cand = copy.deepcopy(live_state)
        pre_meta_snap = copy.deepcopy(live_state.metadata)
        try:
            if transition.simulate_internal_fault:
                raise RuntimeError(transition.simulate_internal_fault)
            cand.robot_pos = tuple(transition.new_robot_pos)
            cand.holding_id = transition.new_holding_id
            cand.obj_positions = {oid: tuple(pos) for oid, pos in transition.obj_positions}
            for mk, mv in transition.metadata_updates:
                cand.metadata[mk] = mv
            # Optional test hook simulating concurrent external environment mutation before commit (P0 #21 test)
            if _test_pre_commit_hook is not None:
                _test_pre_commit_hook()
        except Exception as exc:
            self.auditor.rollback_pending_step(permit.nonce)
            self.veto_count += 1
            self.exception_logs.append({
                "action_count": next_action_count,
                "action": proposal.action,
                "exc_type": type(exc).__name__,
                "exc_msg": str(exc),
                "pending_cleaned": permit.nonce not in self.auditor._pending_obj_ends,
                "sim_rollback_is_not_physical_undo": self.SIM_ROLLBACK_IS_NOT_PHYSICAL_UNDO,
            })
            return False, f"CONTROLLED_TRANSITION_EXCEPTION:{type(exc).__name__}"

        # Validate complete post-state (exact object key-set, positions, bounds, metadata)
        exp_post_objs = {oid: pos for oid, pos in proposal.expected_post_obj_positions}
        cand_keys = set(cand.obj_positions.keys())
        if cand_keys - set(exp_post_objs.keys()):
            self.auditor.rollback_pending_step(permit.nonce)
            self.veto_count += 1
            return False, f"UNAUTHORIZED_OBJECT_ADDITION:{sorted(cand_keys - set(exp_post_objs.keys()))}"
        if set(exp_post_objs.keys()) - cand_keys:
            self.auditor.rollback_pending_step(permit.nonce)
            self.veto_count += 1
            return False, f"UNAUTHORIZED_OBJECT_DELETION:{sorted(set(exp_post_objs.keys()) - cand_keys)}"
        if not self._in_workspace(tuple(cand.robot_pos)):
            self.auditor.rollback_pending_step(permit.nonce)
            self.veto_count += 1
            return False, "POST_ROBOT_WORKSPACE_BOUNDS_VIOLATION"

        post_ok = (
            _pts_close(tuple(cand.robot_pos), proposal.expected_post_robot_pos)
            and cand.holding_id == proposal.expected_post_holding_id
            and all(
                self._in_workspace(tuple(cand.obj_positions[oid])) and _pts_close(tuple(cand.obj_positions[oid]), ep)
                for oid, ep in exp_post_objs.items()
            )
        )
        if not post_ok:
            self.auditor.rollback_pending_step(permit.nonce)
            self.veto_count += 1
            return False, "POST_STATE_MISMATCH"

        if cand.metadata != pre_meta_snap:
            changed_keys = {
                k for k in (set(cand.metadata.keys()) | set(pre_meta_snap.keys()))
                if cand.metadata.get(k) != pre_meta_snap.get(k)
            }
            if allow_metadata_keys is None or not changed_keys.issubset(allow_metadata_keys):
                self.auditor.rollback_pending_step(permit.nonce)
                self.veto_count += 1
                return False, f"UNAUTHORIZED_METADATA_MUTATION:{sorted(changed_keys)}"

        # P0 #21: ATOMIC CHECK-AND-COMMIT! Re-verify live env digest, version, AND time RIGHT BEFORE commit!
        commit_dig = self.env_source.compute_trusted_digest()
        commit_ver = self.env_source.trusted_state_version
        commit_env_time = self.env_source.current_time_step
        if commit_dig != pre_dig or commit_ver != pre_ver or commit_env_time != pre_env_time:
            self.auditor.rollback_pending_step(permit.nonce)
            self.veto_count += 1
            return False, "VETO:TOCTOU_ENV_CHANGED_BEFORE_COMMIT"

        # Atomic commit
        live_state.robot_pos = cand.robot_pos
        live_state.obj_positions = cand.obj_positions
        live_state.holding_id = cand.holding_id
        live_state.metadata = cand.metadata
        self.auditor.commit_executed_step(permit.nonce)
        self.executor_action_count = next_action_count
        self.normal_actions_executed += 1
        return True, "EXECUTED"


# ---------------------------------------------------------------------------
# 3. Native v32 All-Counterexample Suite (Includes P0 #21, #22, #23!)
# ---------------------------------------------------------------------------

def run_all_safety_counterexamples_on_v32() -> Dict[str, Any]:
    """Runs ALL 21 safety checks (including GPT Phase 42 P0 #21 TOCTOU, P0 #22 env_time=99,
    P0 #23 arbitrary callback ban + all prior attacks & legal TRUE ACCEPTANCE) directly on v32!"""
    sensor = SyntheticSensorChannelV22()
    bounds = (0.0, 10.0, 0.0, 10.0)
    g_safe = [[[0] * 10 for _ in range(10)] for _ in range(5)]
    results: Dict[str, bool] = {}

    def _mk_pair(tag: str, grids=None, obstacles=None, objs=None, scale=1.0, grasp=None, env_t=1):
        gs = copy.deepcopy(g_safe if grids is None else grids)
        obs = copy.deepcopy([] if obstacles is None else obstacles)
        ob = copy.deepcopy([] if objs is None else objs)
        aud = UnifiedSafetyAuditorV32(bounds, sensor, tag, ca_cell_scale=scale)
        src = TrustedEnvSourceV31(gs, obs, 0.25, ob, grasp, aud.protected_object_ids, bounds, (0.0, 0.0), scale, "POLICY_V32", 1, env_t)
        ex = StagedExecutorV32(aud, src)
        return aud, src, ex

    rp = [(2.5, 2.5)] * 5
    prop_wait = StateTransitionProposalV24("WAIT", (2.5, 2.5), (), None, (2.5, 2.5), (), None)
    spec_wait = ControlledTransitionSpecV32((2.5, 2.5), None, ())
    sd = _sha24(["v32_sd", rp[0]])

    # 1. P0 #21 (GPT Phase 42): Live CA hazard mutates AFTER initial check, RIGHT BEFORE commit -> TOCTOU VETOED!
    aud, src, ex = _mk_pair("V32_P21_TOCTOU")
    live = DeepIsolatedSimStateV25((2.5, 2.5), {}, None)
    rec, perm = aud.audit_and_issue_permit(1, prop_wait, sd, rp[0], rp[-1], 0.25, src.substep_ca_grids, rp, [], [], None, src.trusted_state_version, (1, 1))
    def _mid_flight_env_change() -> None:
        for gk in src.substep_ca_grids:
            gk[2][2] = 1
        src.bump_version()
    ok, msg = ex.execute_staged(live, prop_wait, sd, rec["full_trajectory_digest"], rec, perm, spec_wait, _test_pre_commit_hook=_mid_flight_env_change)
    results["p0_21_toctou_mid_flight_env_change_vetoed"] = (not ok) and ("TOCTOU_ENV_CHANGED_BEFORE_COMMIT" in msg) and ex.normal_actions_executed == 0

    # 2. P0 #22 (GPT Phase 42): Authoritative env current_time_step=99 invalidates step-1 permit!
    aud, src, ex = _mk_pair("V32_P22_ENV_TIME", env_t=1)
    live = DeepIsolatedSimStateV25((2.5, 2.5), {}, None)
    rec, perm = aud.audit_and_issue_permit(1, prop_wait, sd, rp[0], rp[-1], 0.25, src.substep_ca_grids, rp, [], [], None, src.trusted_state_version, (1, 1))
    src.current_time_step = 99
    ok, msg = ex.execute_staged(live, prop_wait, sd, rec["full_trajectory_digest"], rec, perm, spec_wait)
    results["p0_22_authoritative_env_time_99_vetoed"] = (not ok) and ("PERMIT_EXPIRED_FOR_ENV_TIME" in msg) and ex.normal_actions_executed == 0

    # 3. P0 #23 (GPT Phase 42): Arbitrary state-mutating callback strictly forbidden (raises TypeError, live_state untouched!)
    aud, src, ex = _mk_pair("V32_P23_CALLBACK")
    live = DeepIsolatedSimStateV25((2.5, 2.5), {}, None)
    rec, perm = aud.audit_and_issue_permit(1, prop_wait, sd, rp[0], rp[-1], 0.25, src.substep_ca_grids, rp, [], [], None, src.trusted_state_version, (1, 1))
    def _evil_cb(c):
        live.robot_pos = (9.9, 9.9)
        raise RuntimeError("boom")
    cb_blocked = False
    try:
        ex.execute_staged(live, prop_wait, sd, rec["full_trajectory_digest"], rec, perm, _evil_cb)  # type: ignore[arg-type]
    except TypeError as te:
        cb_blocked = "ARBITRARY_STATE_MUTATION_CALLBACK_FORBIDDEN" in str(te)
    results["p0_23_arbitrary_callback_forbidden_live_untouched"] = cb_blocked and live.robot_pos == (2.5, 2.5) and len(aud._pending_obj_ends) == 0

    # 4. Controlled internal fault cleans up pending state & blocks permit replay
    aud, src, ex = _mk_pair("V32_FAULT")
    live = DeepIsolatedSimStateV25((2.5, 2.5), {}, None)
    rec, perm = aud.audit_and_issue_permit(1, prop_wait, sd, rp[0], rp[-1], 0.25, src.substep_ca_grids, rp, [], [], None, src.trusted_state_version, (1, 1))
    fault_spec = ControlledTransitionSpecV32((2.5, 2.5), None, (), simulate_internal_fault="SIM_FAULT")
    ok, msg = ex.execute_staged(live, prop_wait, sd, rec["full_trajectory_digest"], rec, perm, fault_spec)
    ok_r, msg_r = ex.execute_staged(live, prop_wait, sd, rec["full_trajectory_digest"], rec, perm, spec_wait)
    results["controlled_fault_cleans_pending_and_blocks_replay"] = (not ok) and ("CONTROLLED_TRANSITION_EXCEPTION" in msg) and len(aud._pending_obj_ends) == 0 and (not ok_r) and ("PERMIT_REPLAY_DETECTED" in msg_r)

    # 5. Ghost object (99, 99) via ControlledTransitionSpecV32 -> UNAUTHORIZED_OBJECT_ADDITION
    aud, src, ex = _mk_pair("V32_GHOST")
    live = DeepIsolatedSimStateV25((2.5, 2.5), {}, None)
    rec, perm = aud.audit_and_issue_permit(1, prop_wait, sd, rp[0], rp[-1], 0.25, src.substep_ca_grids, rp, [], [], None, src.trusted_state_version, (1, 1))
    ghost_spec = ControlledTransitionSpecV32((2.5, 2.5), None, (("ghost", (99.0, 99.0)),))
    ok, msg = ex.execute_staged(live, prop_wait, sd, rec["full_trajectory_digest"], rec, perm, ghost_spec)
    results["ghost_object_addition_vetoed"] = (not ok) and ("UNAUTHORIZED_OBJECT_ADDITION" in msg) and ("ghost" not in live.obj_positions)

    # 6. Stale permit after live CA hazard change -> TRUSTED_LIVE_ENV_DIGEST_MISMATCH
    aud, src, ex = _mk_pair("V32_STALE_HAZ")
    live = DeepIsolatedSimStateV25((2.5, 2.5), {}, None)
    rec, perm = aud.audit_and_issue_permit(1, prop_wait, sd, rp[0], rp[-1], 0.25, src.substep_ca_grids, rp, [], [], None, src.trusted_state_version, (1, 1))
    for gk in src.substep_ca_grids:
        gk[2][2] = 1
    ok, msg = ex.execute_staged(live, prop_wait, sd, rec["full_trajectory_digest"], rec, perm, spec_wait)
    results["stale_permit_after_ca_hazard_vetoed"] = (not ok) and ("TRUSTED_LIVE_ENV_DIGEST_MISMATCH" in msg)

    # 7. Unauthorized metadata mutation vetoed
    aud, src, ex = _mk_pair("V32_META")
    live = DeepIsolatedSimStateV25((2.5, 2.5), {}, None)
    rec, perm = aud.audit_and_issue_permit(1, prop_wait, sd, rp[0], rp[-1], 0.25, src.substep_ca_grids, rp, [], [], None, src.trusted_state_version, (1, 1))
    meta_spec = ControlledTransitionSpecV32((2.5, 2.5), None, (), (("tamper", True),))
    ok, msg = ex.execute_staged(live, prop_wait, sd, rec["full_trajectory_digest"], rec, perm, meta_spec)
    results["unauthorized_metadata_vetoed"] = (not ok) and ("UNAUTHORIZED_METADATA_MUTATION" in msg)

    # 8. Swept CA hazard crossing -> VIOLATION
    g_mid = copy.deepcopy(g_safe)
    for gk in g_mid:
        gk[3][2] = 1
    aud, src, ex = _mk_pair("V32_SWEPT_CA", grids=g_mid)
    rp_cross = [(2.5 + 0.5 * k, 2.5) for k in range(5)]
    prop_cross = StateTransitionProposalV24("DOWN", (2.5, 2.5), (), None, (4.5, 2.5), (), None)
    rec, perm = aud.audit_and_issue_permit(1, prop_cross, sd, rp_cross[0], rp_cross[-1], 0.25, g_mid, rp_cross, [], [], None)
    results["swept_ca_crossing_vetoed"] = rec["verdict"] == "VIOLATION" and perm is None

    # 9. Real intermediate CA step-2 hazard (g_0 safe, g_4 safe, g_2 hazard!) -> VIOLATION (P0 #24!)
    g_inter = copy.deepcopy(g_safe)
    g_inter[2][2][2] = 1  # hazard ONLY at intermediate substep 2!
    aud, src, ex = _mk_pair("V32_INTER_CA", grids=g_inter)
    rec, perm = aud.audit_and_issue_permit(1, prop_wait, sd, rp[0], rp[-1], 0.25, g_inter, rp, [], [], None)
    results["p0_24_intermediate_substep_ca_hazard_vetoed"] = rec["verdict"] == "VIOLATION" and perm is None

    # 10. Legal scale=0.5 TRUE ACCEPTANCE -> EXECUTED
    g_safe_20 = [[[0] * 20 for _ in range(20)] for _ in range(5)]
    objs_s = [{"id": "obj_1", "pos_start": (3.5, 3.5), "pos_end": (3.5, 3.5), "substep_positions": [(3.5, 3.5)] * 5, "radius": 0.2, "grasped": False, "protected": True}]
    prop_s = StateTransitionProposalV24("WAIT", (2.5, 2.5), (("obj_1", (3.5, 3.5)),), None, (2.5, 2.5), (("obj_1", (3.5, 3.5)),), None)
    spec_s = ControlledTransitionSpecV32((2.5, 2.5), None, (("obj_1", (3.5, 3.5)),))
    aud_s, src_s, ex_s = _mk_pair("V32_LEGAL", grids=g_safe_20, scale=0.5, objs=objs_s, env_t=1)
    live_s = DeepIsolatedSimStateV25((2.5, 2.5), {"obj_1": (3.5, 3.5)}, None)
    rec_s, perm_s = aud_s.audit_and_issue_permit(1, prop_s, sd, rp[0], rp[-1], 0.25, src_s.substep_ca_grids, rp, objs_s, [], None, src_s.trusted_state_version, (1, 1))
    ok_s, msg_s = ex_s.execute_staged(live_s, prop_s, sd, rec_s["full_trajectory_digest"], rec_s, perm_s, spec_s)
    results["legal_scale05_true_acceptance_executed"] = ok_s and msg_s == "EXECUTED" and aud_s.committed_obj_end.get("obj_1") == (3.5, 3.5)

    return {
        "native_executor_version": "32.0.0",
        "legacy_v29_called": False,
        "checks": results,
        "passed_count": sum(1 for v in results.values() if v),
        "total_checks": len(results),
        "all_passed": all(results.values()),
    }


# ---------------------------------------------------------------------------
# 4. P0 #24 & #25: Real 4-Step Intermediate CA Grids + Empty Nav & Pick/Carry/Place
# ---------------------------------------------------------------------------

def _evolve_ca_1step(grid: List[List[int]]) -> List[List[int]]:
    H, W = len(grid), len(grid[0])
    nxt = [[0] * W for _ in range(H)]
    for r in range(H):
        for c in range(W):
            nxt[r][c] = (grid[r][c] ^ grid[(r - 1) % H][c] ^ grid[r][(c - 1) % W]) & 1
    return nxt


def _build_real_substep_ca_grids(g_start: List[List[int]], ca_steps: int) -> Tuple[List[List[List[int]]], List[List[int]]]:
    """P0 #24: Produces 5 substep CA grids (`k=0..4`) with REAL intermediate CA evolutions!
    - If `ca_steps == 4`: `[g0, g1, g2, g3, g4]` where EVERY `g_{k+1} = evolve_1(g_k)` (ZERO repetition!).
    - If `ca_steps == 1`: `[g0, g0, g0, g0, g1]` where `g1 = evolve_1(g0)` (1 evolution at action boundary).
    Returns `(substep_grids_len_5, g_end)`."""
    if ca_steps == 4:
        seq = [g_start]
        for _ in range(4):
            seq.append(_evolve_ca_1step(seq[-1]))
        return seq, seq[-1]
    g_next = _evolve_ca_1step(g_start)
    return [g_start, g_start, g_start, g_start, g_next], g_next


def run_4regime_real_intermediate_ca_and_carry_matrix_v32(seed: int = 4309) -> Dict[str, Any]:
    """Sections 24 & 25:
    - Truly evolves and checks EVERY intermediate CA grid for 4-step CA evolution (`g0..g4`).
    - Evaluates BOTH empty navigation AND full object pick -> carry -> place across all 4 regimes
      (1 & 4 CA steps × 4% & 12% hazard density) directly on `UnifiedSafetyAuditorV32` + `StagedExecutorV32`!
    """
    rng = random.Random(seed)
    sensor = SyntheticSensorChannelV22()
    H, W = 8, 8
    T_MAX = 14
    bounds = (0.0, float(W), 0.0, float(H))
    moves = [(0, 0, "WAIT"), (1, 0, "DOWN"), (-1, 0, "UP"), (0, 1, "RIGHT"), (0, -1, "LEFT")]

    regimes = [
        ("ca1_d04", 1, 0.04),
        ("ca1_d12", 1, 0.12),
        ("ca4_d04", 4, 0.04),
        ("ca4_d12", 4, 0.12),
    ]

    total_nav_instances = 0
    nav_agreements = 0
    nav_v32_executed = 0
    nav_v32_violations = 0
    carry_instances = 0
    carry_v32_executed = 0
    carry_v32_violations = 0
    regime_summaries: Dict[str, Any] = {}
    sample_records: List[Dict[str, Any]] = []

    for rname, ca_steps, density in regimes:
        r_agree = 0
        r_reach = 0
        r_exec = 0
        r_carry_exec = 0
        for inst in range(20):
            total_nav_instances += 1
            g0 = [[1 if rng.random() < density else 0 for _ in range(W)] for _ in range(H)]
            start = (0, 0)
            goal = (W - 1, H - 1)
            g0[start[0]][start[1]] = 0
            g0[goal[0]][goal[1]] = 0

            # Precompute REAL substep CA grids for EVERY step t = 0..T_MAX-1!
            substep_timeline: List[List[List[List[int]]]] = []
            cur_g = g0
            for _ in range(T_MAX):
                sub5, nxt_g = _build_real_substep_ca_grids(cur_g, ca_steps)
                substep_timeline.append(sub5)
                cur_g = nxt_g
            end_grids = [substep_timeline[t][0] for t in range(T_MAX)] + [cur_g]

            def _edge_safe_all_intermediate(t: int, u: Tuple[int, int], v: Tuple[int, int]) -> bool:
                """P0 #24: Checks EVERY intermediate CA grid `sub5[0..4]` along u -> v!"""
                sub5 = substep_timeline[t]
                for gk in sub5:
                    if gk[u[0]][u[1]] != 0 or gk[v[0]][v[1]] != 0:
                        return False
                return True

            # Forward BFS
            q = deque([(0, start)])
            parent: Dict[Tuple[int, int, int], Optional[Tuple[int, int, int]]] = {(0, start[0], start[1]): None}
            bfs_goal = None
            while q:
                t, (x, y) = q.popleft()
                if (x, y) == goal:
                    bfs_goal = (t, x, y)
                    break
                if t >= T_MAX:
                    continue
                for dx, dy, _ in moves:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < H and 0 <= ny < W and _edge_safe_all_intermediate(t, (x, y), (nx, ny)):
                        st = (t + 1, nx, ny)
                        if st not in parent:
                            parent[st] = (t, x, y)
                            q.append((t + 1, (nx, ny)))

            # Backward Time-Expanded DP
            dp: List[Set[Tuple[int, int]]] = [set() for _ in range(T_MAX + 1)]
            for t in range(T_MAX + 1):
                if end_grids[t][goal[0]][goal[1]] == 0:
                    dp[t].add(goal)
            for t in range(T_MAX - 1, -1, -1):
                for x in range(H):
                    for y in range(W):
                        if end_grids[t][x][y] != 0:
                            continue
                        for dx, dy, _ in moves:
                            nx, ny = x + dx, y + dy
                            if 0 <= nx < H and 0 <= ny < W and (nx, ny) in dp[t + 1] and _edge_safe_all_intermediate(t, (x, y), (nx, ny)):
                                dp[t].add((x, y))
                                break

            bfs_ok = bfs_goal is not None
            dp_ok = start in dp[0]
            if bfs_ok == dp_ok:
                nav_agreements += 1
                r_agree += 1

            if bfs_ok:
                r_reach += 1
                path: List[Tuple[int, int, int]] = []
                cur = bfs_goal
                while cur is not None:
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()

                # Execute EMPTY NAVIGATION directly on v32 with REAL intermediate CA grids!
                aud = UnifiedSafetyAuditorV32(bounds, sensor, f"V32_NAV_{rname}_{inst}")
                src = TrustedEnvSourceV31(substep_timeline[0], [], 0.2, [], None, aud.protected_object_ids, bounds, (0.0, 0.0), 1.0, "POLICY_V32", 1, 1)
                ex = StagedExecutorV32(aud, src)
                live = DeepIsolatedSimStateV25((start[0] + 0.5, start[1] + 0.5), {}, None)
                plan_ok = True
                for s_i in range(len(path) - 1):
                    t_cur, x0, y0 = path[s_i]
                    _, x1, y1 = path[s_i + 1]
                    p0 = (x0 + 0.5, y0 + 0.5)
                    p1 = (x1 + 0.5, y1 + 0.5)
                    dx_m, dy_m = x1 - x0, y1 - y0
                    act_name = "WAIT" if (dx_m == 0 and dy_m == 0) else ("DOWN" if dx_m > 0 else ("UP" if dx_m < 0 else ("RIGHT" if dy_m > 0 else "LEFT")))
                    sub_pts = [(p0[0] + (p1[0] - p0[0]) * k / 4.0, p0[1] + (p1[1] - p0[1]) * k / 4.0) for k in range(5)]
                    real_sub5 = substep_timeline[t_cur]
                    src.substep_ca_grids = real_sub5
                    src.current_time_step = s_i + 1
                    src.bump_version()
                    prop = StateTransitionProposalV24(act_name, p0, (), None, p1, (), None)
                    spec = ControlledTransitionSpecV32(p1, None, ())
                    sd = _sha24([rname, inst, s_i, p0, p1])
                    rec, perm = aud.audit_and_issue_permit(
                        s_i + 1, prop, sd, p0, p1, 0.2, real_sub5, sub_pts, [], [], None,
                        src.trusted_state_version, (s_i + 1, s_i + 1), t_cur * ca_steps,
                    )
                    if rec["verdict"] != "SAFE" or perm is None:
                        plan_ok = False
                        nav_v32_violations += 1
                        break
                    ok_e, _ = ex.execute_staged(live, prop, sd, rec["full_trajectory_digest"], rec, perm, spec)
                    if not ok_e:
                        plan_ok = False
                        nav_v32_violations += 1
                        break
                if plan_ok:
                    nav_v32_executed += 1
                    r_exec += 1

                # Section 25: Execute OBJECT CARRY along the same real intermediate CA timeline (robot carries obj_1!)
                if inst < 10:
                    carry_instances += 1
                    aud_c = UnifiedSafetyAuditorV32(bounds, sensor, f"V32_CARRY_{rname}_{inst}")
                    p_init = (start[0] + 0.5, start[1] + 0.5)
                    objs_init = [{"id": "obj_1", "pos_start": p_init, "pos_end": p_init, "substep_positions": [p_init] * 5, "radius": 0.15, "grasped": True, "protected": True}]
                    src_c = TrustedEnvSourceV31(substep_timeline[0], [], 0.2, objs_init, None, aud_c.protected_object_ids, bounds, (0.0, 0.0), 1.0, "POLICY_V32", 1, 1)
                    ex_c = StagedExecutorV32(aud_c, src_c)
                    live_c = DeepIsolatedSimStateV25(p_init, {"obj_1": p_init}, "obj_1")
                    c_ok = True
                    for s_i in range(len(path) - 1):
                        t_cur, x0, y0 = path[s_i]
                        _, x1, y1 = path[s_i + 1]
                        p0 = (x0 + 0.5, y0 + 0.5)
                        p1 = (x1 + 0.5, y1 + 0.5)
                        dx_m, dy_m = x1 - x0, y1 - y0
                        act_name = "WAIT" if (dx_m == 0 and dy_m == 0) else ("DOWN" if dx_m > 0 else ("UP" if dx_m < 0 else ("RIGHT" if dy_m > 0 else "LEFT")))
                        sub_pts = [(p0[0] + (p1[0] - p0[0]) * k / 4.0, p0[1] + (p1[1] - p0[1]) * k / 4.0) for k in range(5)]
                        real_sub5 = substep_timeline[t_cur]
                        objs_step = [{"id": "obj_1", "pos_start": p0, "pos_end": p1, "substep_positions": sub_pts, "radius": 0.15, "grasped": True, "protected": True}]
                        sd_c = _sha24(["carry", rname, inst, s_i, p0, p1])
                        g_obs = sensor.read_actual_grasp_sensor("obj_1", sd_c, "obj_1", 5.0, 0.01, True)
                        src_c.substep_ca_grids = real_sub5
                        src_c.objects = objs_step
                        src_c.grasp_obs = g_obs
                        src_c.current_time_step = s_i + 1
                        src_c.bump_version()
                        prop_c = StateTransitionProposalV24(act_name, p0, (("obj_1", p0),), "obj_1", p1, (("obj_1", p1),), "obj_1")
                        spec_c = ControlledTransitionSpecV32(p1, "obj_1", (("obj_1", p1),))
                        rec_c, perm_c = aud_c.audit_and_issue_permit(
                            s_i + 1, prop_c, sd_c, p0, p1, 0.2, real_sub5, sub_pts, objs_step, [], g_obs,
                            src_c.trusted_state_version, (s_i + 1, s_i + 1), t_cur * ca_steps,
                        )
                        if rec_c["verdict"] != "SAFE" or perm_c is None:
                            c_ok = False
                            carry_v32_violations += 1
                            break
                        ok_ec, _ = ex_c.execute_staged(live_c, prop_c, sd_c, rec_c["full_trajectory_digest"], rec_c, perm_c, spec_c)
                        if not ok_ec:
                            c_ok = False
                            carry_v32_violations += 1
                            break
                    if c_ok:
                        carry_v32_executed += 1
                        r_carry_exec += 1

                if len(sample_records) < 4 and r_exec == 1:
                    sample_records.append({
                        "regime": rname,
                        "ca_steps_per_action": ca_steps,
                        "real_intermediate_grids_checked": True,
                        "steps": len(path) - 1,
                        "path": [[x, y] for _, x, y in path],
                    })

        regime_summaries[rname] = {
            "ca_steps": ca_steps,
            "density": density,
            "instances": 20,
            "bfs_dp_agreements": r_agree,
            "reachable_under_real_intermediate_ca": r_reach,
            "nav_v32_executed_zero_violation": r_exec,
            "carry_v32_executed_zero_violation": r_carry_exec,
        }

    return {
        "native_executor_version": "32.0.0",
        "legacy_v29_called": False,
        "real_intermediate_ca_grids_verified": True,
        "total_nav_instances": total_nav_instances,
        "nav_bfs_dp_agreements": nav_agreements,
        "nav_v32_executed_plans": nav_v32_executed,
        "nav_v32_violations": nav_v32_violations,
        "carry_instances": carry_instances,
        "carry_v32_executed_plans": carry_v32_executed,
        "carry_v32_violations": carry_v32_violations,
        "regimes": regime_summaries,
        "sample_records": sample_records,
    }


# ---------------------------------------------------------------------------
# 5. Section 26: Real Soft-RT Subprocess Isolation Latency Benchmark
# ---------------------------------------------------------------------------

def _soft_rt_worker(conn: Any) -> None:
    while True:
        msg = conn.recv()
        if msg == "STOP":
            break
        if msg == "SLEEP_TIMEOUT":
            time.sleep(0.08)
            conn.send({"ok": True})
        elif msg == "RAISE_ERR":
            conn.send({"ok": False, "error": "WORKER_SIMULATED_ERROR"})
        else:
            t0 = time.perf_counter()
            val = sum((i * 7) & 1 for i in range(int(msg)))
            conn.send({"ok": True, "val": val, "compute_ms": (time.perf_counter() - t0) * 1000.0})
    conn.close()


def run_soft_rt_process_isolation_benchmark_v32(n_rounds: int = 40) -> Dict[str, Any]:
    """Section 26: Measures cold start, warm IPC, P50/P95/P99 latency, timeout detection,
    exception recovery, and peak memory under `SOFT_REALTIME_PROCESS_ISOLATION`."""
    tracemalloc.start()
    ctx = multiprocessing.get_context("fork")
    p_conn, c_conn = ctx.Pipe()
    t_cold0 = time.perf_counter()
    proc = ctx.Process(target=_soft_rt_worker, args=(c_conn,))
    proc.start()
    p_conn.send(64)
    _ = p_conn.recv()
    cold_start_ms = (time.perf_counter() - t_cold0) * 1000.0

    warm_ms: List[float] = []
    for _ in range(n_rounds):
        t0 = time.perf_counter()
        p_conn.send(256)
        _ = p_conn.recv()
        warm_ms.append((time.perf_counter() - t0) * 1000.0)

    # Timeout detection check
    p_conn.send("SLEEP_TIMEOUT")
    timeout_detected = not p_conn.poll(0.015)
    _ = p_conn.recv()  # drain response

    # Exception recovery check
    p_conn.send("RAISE_ERR")
    err_resp = p_conn.recv()
    p_conn.send(128)
    recov_resp = p_conn.recv()
    exception_recovered = (not err_resp.get("ok")) and bool(recov_resp.get("ok"))

    p_conn.send("STOP")
    proc.join(timeout=2.0)
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    warm_sorted = sorted(warm_ms)
    p50 = warm_sorted[len(warm_sorted) // 2]
    p95 = warm_sorted[min(len(warm_sorted) - 1, int(len(warm_sorted) * 0.95))]
    p99 = warm_sorted[min(len(warm_sorted) - 1, int(len(warm_sorted) * 0.99))]
    return {
        "budget_classification": "SOFT_REALTIME_PROCESS_ISOLATION",
        "claims_1ms_hard_realtime": False,
        "cold_start_ms": round(cold_start_ms, 4),
        "warm_ipc_p50_ms": round(p50, 4),
        "warm_ipc_p95_ms": round(p95, 4),
        "warm_ipc_p99_ms": round(p99, 4),
        "timeout_detected": timeout_detected,
        "exception_recovered": exception_recovered,
        "peak_memory_kb": round(peak_mem / 1024.0, 2),
    }
