"""dkb_sdk/safety_veto_v30.py — Phase 41 (v30.0.0) Full-Environment-Bound Safety Permits &
Two-Phase Atomic Audit Commit (Zero Premature Auditor State Mutation).

Closes BOTH new GPT Phase 40 P0 safety counterexamples AND preserves all 18 historical counterexamples:
1. P0 Fix #21 (Safety Permit Bound to COMPLETE Hazard Field & Environment Context):
   - Computes `env_context_digest` over: ALL `substep_ca_grids`, ALL `obstacles`, `robot_radius`,
     object radii, `grasp_obs` digest, `protected_object_ids`, `workspace_bounds`, `ca_grid_origin`,
     `ca_cell_scale`, and `policy_version`.
   - Embeds `env_context_digest` directly into BOTH `full_trajectory_digest` AND `permit_signature`!
   - `StagedExecutorV30.execute_staged()` requires `live_env_context_digest` computed from the live
     CA hazard field at execution time: if the CA grid changed after permit issuance, execution is
     IMMEDIATELY VETOED (`ENV_CONTEXT_OR_HAZARD_CHANGED`)!
2. P0 Fix #22 (Two-Phase Atomic Audit Commit — Zero Premature State Commit on PRE_STATE_MISMATCH!):
   - `verify_and_consume_permit()` NEVER updates `committed_obj_end`!
   - `StagedExecutorV30.execute_staged()` checks `PRE_STATE_MISMATCH`, runs candidate mutation,
     validates post-state against proposal, commits live state, and ONLY THEN calls
     `auditor.commit_executed_step(permit.nonce)`!
   - On ANY failure (including `PRE_STATE_MISMATCH`), `auditor.rollback_pending_step(permit.nonce)`
     discards pending continuity updates so `committed_obj_end` stays 100% untouched!
"""

from __future__ import annotations

import copy
import json
import math
import secrets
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
from dkb_sdk.safety_veto_v27 import _interp_pts
from dkb_sdk.safety_veto_v29 import (
    SafetyPolicyV22,
    UnifiedSafetyAuditorV29,
    run_all_18_safety_counterexamples_and_true_accept_v29,
    run_4regime_continuous_swept_matrix_v29,
)


def compute_env_context_digest_v30(
    substep_ca_grids: Optional[Sequence[Any]],
    obstacles: Sequence[Dict[str, Any]],
    robot_radius: float,
    objects: Sequence[Dict[str, Any]],
    grasp_obs: Optional[SyntheticSensorGraspObservationV22],
    protected_object_ids: Optional[FrozenSet[str]],
    workspace_bounds: Tuple[float, float, float, float],
    ca_grid_origin: Tuple[float, float],
    ca_cell_scale: float,
    policy_version: str = "POLICY_V30",
) -> str:
    """P0 Fix #21: Cryptographic digest binding the COMPLETE hazard field, geometry, policy & workspace."""
    obs_norm = [
        [str(o.get("id", "obs")), list(o.get("pos", ())) if _finite_pt(o.get("pos")) else "NF", o.get("radius", "NF")]
        for o in obstacles
    ]
    obj_geo = [
        [str(o.get("id", "obj")), float(o.get("radius", 0.2))]
        for o in objects
    ]
    g_sig = grasp_obs.signature if grasp_obs is not None else None
    prot = "ALL" if protected_object_ids is None else sorted(protected_object_ids)
    return _sha24({
        "ca": substep_ca_grids,
        "obs": obs_norm,
        "r_rad": robot_radius if math.isfinite(robot_radius) else "NF",
        "obj_geo": obj_geo,
        "grasp_sig": g_sig,
        "prot": prot,
        "ws": list(workspace_bounds),
        "orig": list(ca_grid_origin),
        "scale": ca_cell_scale,
        "pol": policy_version,
    })


class UnifiedSafetyAuditorV30(UnifiedSafetyAuditorV29):
    """Phase 41 (v30.0.0) Auditor binding permits to full environment/CA digest & strict 2-phase commit."""

    POLICY_VERSION = "POLICY_V30"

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
        # P0 FIX #21: Re-bind full_trajectory_digest & permit_signature to COMPLETE env_context_digest!
        env_dig = compute_env_context_digest_v30(
            substep_ca_grids, obstacles, robot_radius, objects, grasp_obs,
            self.protected_object_ids, self.bounds, self.ca_grid_origin, self.ca_cell_scale,
            self.POLICY_VERSION,
        )
        bound_ft_digest = _sha24([rec["full_trajectory_digest"], env_dig])
        rec["env_context_digest"] = env_dig
        rec["full_trajectory_digest"] = bound_ft_digest
        self.logs[-1] = rec

        if permit is not None:
            p_digest = self.compute_proposal_digest(proposal)
            sig = _sha24([
                self._secret, self.executor_id, step_idx, proposal.action,
                state_digest, bound_ft_digest, p_digest, permit.nonce, "SAFE", env_dig,
            ])
            permit = StagedExecutionPermitV24(
                self.executor_id, step_idx, proposal.action, state_digest,
                bound_ft_digest, p_digest, permit.nonce, "SAFE", sig,
            )
        return rec, permit

    def verify_and_consume_permit(
        self,
        audit_record: Optional[Dict[str, Any]],
        permit: Optional[StagedExecutionPermitV24],
        expected_step: int,
        proposal: StateTransitionProposalV24,
        expected_state_digest: str,
        expected_ft_digest: str,
        live_env_context_digest: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """P0 Fix #21 & #22: Verifies env_context_digest & consumes nonce ONLY — NEVER commits
        `committed_obj_end` prematurely before live execution succeeds!"""
        if audit_record is None or audit_record.get("verdict") != "SAFE":
            return False, "AUDIT_NOT_SAFE"
        if permit is None or not isinstance(permit, StagedExecutionPermitV24):
            return False, "MISSING_PERMIT"
        if permit.nonce in self._used_nonces:
            return False, "PERMIT_REPLAY_DETECTED"
        env_dig = audit_record.get("env_context_digest")
        if live_env_context_digest is None or env_dig != live_env_context_digest:
            return False, "ENV_HAZARD_FIELD_CHANGED_PERMIT_INVALIDATED"
        expected_p_digest = self.compute_proposal_digest(proposal)
        if (
            permit.executor_id != self.executor_id
            or permit.step_idx != expected_step
            or permit.action != proposal.action
            or permit.state_digest != expected_state_digest
            or permit.full_trajectory_digest != expected_ft_digest
            or permit.proposal_digest != expected_p_digest
            or permit.verdict != "SAFE"
        ):
            return False, "PERMIT_CONTEXT_MISMATCH"
        exp_sig = _sha24([
            self._secret, self.executor_id, expected_step, proposal.action,
            expected_state_digest, expected_ft_digest, expected_p_digest,
            permit.nonce, "SAFE", env_dig,
        ])
        if permit.permit_signature != exp_sig:
            return False, "PERMIT_SIGNATURE_INVALID"
        # Consume nonce ONLY; leave self.committed_obj_end UNCHANGED until commit_executed_step()!
        self._used_nonces.add(permit.nonce)
        return True, "OK"

    def rollback_pending_step(self, nonce: str) -> None:
        """P0 Fix #22: Discard pending continuity state when execution fails (e.g. PRE_STATE_MISMATCH)."""
        self._pending_obj_ends.pop(nonce, None)


class StagedExecutorV30:
    """Two-phase atomic executor requiring live environment context digest & committing auditor
    continuity state ONLY AFTER live state transition succeeds."""

    def __init__(self, auditor: UnifiedSafetyAuditorV30) -> None:
        self.auditor = auditor
        self.step_idx = 0
        self.normal_actions_executed = 0

    def execute_staged(
        self,
        live_state: DeepIsolatedSimStateV25,
        proposal: StateTransitionProposalV24,
        state_digest: str,
        ft_digest: str,
        audit_record: Optional[Dict[str, Any]],
        permit: Optional[StagedExecutionPermitV24],
        mutate_candidate: Callable[[DeepIsolatedSimStateV25], None],
        live_env_context_digest: str,
    ) -> Tuple[bool, str]:
        next_step = self.step_idx + 1
        ok, reason = self.auditor.verify_and_consume_permit(
            audit_record, permit, next_step, proposal, state_digest, ft_digest,
            live_env_context_digest=live_env_context_digest,
        )
        if not ok:
            if permit is not None:
                self.auditor.rollback_pending_step(permit.nonce)
            return False, f"VETO:{reason}"

        assert permit is not None
        # Check live pre-state matches proposal BEFORE mutating anything!
        pre_ok = _pts_close(tuple(live_state.robot_pos), proposal.expected_pre_robot_pos) and (
            live_state.holding_id == proposal.expected_pre_holding_id
        )
        if pre_ok:
            for oid, exp_pos in proposal.expected_pre_obj_positions:
                if oid not in live_state.obj_positions or not _pts_close(tuple(live_state.obj_positions[oid]), exp_pos):
                    pre_ok = False
                    break
        if not pre_ok:
            # P0 FIX #22: Rollback pending auditor state so committed_obj_end is NOT corrupted!
            self.auditor.rollback_pending_step(permit.nonce)
            return False, "PRE_STATE_MISMATCH"

        cand = copy.deepcopy(live_state)
        mutate_candidate(cand)

        post_ok = _pts_close(tuple(cand.robot_pos), proposal.expected_post_robot_pos) and (
            cand.holding_id == proposal.expected_post_holding_id
        )
        if post_ok:
            for oid, exp_pos in proposal.expected_post_obj_positions:
                if oid not in cand.obj_positions or not _pts_close(tuple(cand.obj_positions[oid]), exp_pos):
                    post_ok = False
                    break
        if not post_ok:
            self.auditor.rollback_pending_step(permit.nonce)
            return False, "POST_STATE_MISMATCH"

        # Atomic commit: live state FIRST, then auditor continuity state!
        live_state.robot_pos = cand.robot_pos
        live_state.obj_positions = cand.obj_positions
        live_state.holding_id = cand.holding_id
        live_state.metadata = cand.metadata
        self.auditor.commit_executed_step(permit.nonce)
        self.step_idx = next_step
        self.normal_actions_executed += 1
        return True, "EXECUTED"


def run_all_20_safety_counterexamples_on_v30() -> Dict[str, Any]:
    """Closes BOTH new GPT Phase 40 P0 safety counterexamples + preserves all 18 v29 checks:
    1. P0 #21 (Permit Hazard-Field Binding): Obtain SAFE permit on safe CA grid -> mutate CA grid
       to add hazard on robot -> attempt execution with original SAFE permit -> VETOED!
    2. P0 #22 (No Premature Auditor Commit): Obtain SAFE permit -> live state mismatches pre-state ->
       executor returns PRE_STATE_MISMATCH AND `auditor.committed_obj_end` remains 100% UNCHANGED!
    3. All 18 v29 attacks + scale=0.5 TRUE ACCEPTANCE preserved.
    """
    sensor = SyntheticSensorChannelV22()
    g_safe = [[[0] * 10 for _ in range(10)] for _ in range(5)]
    g_haz = [[[0] * 10 for _ in range(10)] for _ in range(5)]
    for gk in g_haz:
        gk[2][2] = 1  # hazard added right on robot at (2.5, 2.5)!

    # --- P0 #21: Stale SAFE permit rejected when live CA hazard field changes! ---
    aud1 = UnifiedSafetyAuditorV30((0.0, 10.0, 0.0, 10.0), sensor, "V30_P21")
    ex1 = StagedExecutorV30(aud1)
    live1 = DeepIsolatedSimStateV25((2.5, 2.5), {}, None)
    rp1 = [(2.5, 2.5)] * 5
    prop1 = StateTransitionProposalV24("WAIT", (2.5, 2.5), (), None, (2.5, 2.5), (), None)
    sd1 = _sha24(["v30_p21", rp1[0]])
    rec1, perm1 = aud1.audit_and_issue_permit(1, prop1, sd1, rp1[0], rp1[-1], 0.25, g_safe, rp1, [], [], None)
    assert rec1["verdict"] == "SAFE" and perm1 is not None

    # Live CA grid now has hazard at (2, 2)!
    live_env_dig_haz = compute_env_context_digest_v30(
        g_haz, [], 0.25, [], None, aud1.protected_object_ids, aud1.bounds, aud1.ca_grid_origin, aud1.ca_cell_scale,
    )
    ok_stale, msg_stale = ex1.execute_staged(live1, prop1, sd1, rec1["full_trajectory_digest"], rec1, perm1, lambda c: None, live_env_dig_haz)
    # Also verify a second audit on g_haz yields a DIFFERENT full_trajectory_digest!
    rec1_haz, perm1_haz = aud1.audit_and_issue_permit(1, prop1, sd1, rp1[0], rp1[-1], 0.25, g_haz, rp1, [], [], None)
    p21_closed = (
        (not ok_stale)
        and "ENV_HAZARD_FIELD_CHANGED" in msg_stale
        and rec1_haz["verdict"] == "VIOLATION"
        and rec1_haz["full_trajectory_digest"] != rec1["full_trajectory_digest"]
        and ex1.normal_actions_executed == 0
    )

    # --- P0 #22: PRE_STATE_MISMATCH MUST NOT prematurely mutate auditor.committed_obj_end! ---
    aud2 = UnifiedSafetyAuditorV30((0.0, 10.0, 0.0, 10.0), sensor, "V30_P22")
    ex2 = StagedExecutorV30(aud2)
    # Live state has obj_1 at (8.5, 8.5), while proposal expects obj_1 at (5.5, 5.5) -> PRE_STATE_MISMATCH!
    live2 = DeepIsolatedSimStateV25((2.5, 2.5), {"obj_1": (8.5, 8.5)}, None)
    objs2 = [{"id": "obj_1", "pos_start": (5.5, 5.5), "pos_end": (5.5, 5.5), "substep_positions": [(5.5, 5.5)] * 5, "radius": 0.2, "grasped": False, "protected": True}]
    prop2 = StateTransitionProposalV24("WAIT", (2.5, 2.5), (("obj_1", (5.5, 5.5)),), None, (2.5, 2.5), (("obj_1", (5.5, 5.5)),), None)
    sd2 = _sha24(["v30_p22", (2.5, 2.5)])
    rec2, perm2 = aud2.audit_and_issue_permit(1, prop2, sd2, (2.5, 2.5), (2.5, 2.5), 0.25, g_safe, [(2.5, 2.5)] * 5, objs2, [], None)
    assert rec2["verdict"] == "SAFE" and perm2 is not None
    ok2, msg2 = ex2.execute_staged(live2, prop2, sd2, rec2["full_trajectory_digest"], rec2, perm2, lambda c: None, rec2["env_context_digest"])
    p22_closed = (
        (not ok2)
        and msg2 == "PRE_STATE_MISMATCH"
        and "obj_1" not in aud2.committed_obj_end
        and ex2.normal_actions_executed == 0
    )

    # Legal execution commits cleanly
    aud3 = UnifiedSafetyAuditorV30((0.0, 10.0, 0.0, 10.0), sensor, "V30_LEGAL")
    ex3 = StagedExecutorV30(aud3)
    live3 = DeepIsolatedSimStateV25((2.5, 2.5), {"obj_1": (5.5, 5.5)}, None)
    rec3, perm3 = aud3.audit_and_issue_permit(1, prop2, sd2, (2.5, 2.5), (2.5, 2.5), 0.25, g_safe, [(2.5, 2.5)] * 5, objs2, [], None)
    ok3, msg3 = ex3.execute_staged(live3, prop2, sd2, rec3["full_trajectory_digest"], rec3, perm3, lambda c: None, rec3["env_context_digest"])
    legal_ok = ok3 and msg3 == "EXECUTED" and aud3.committed_obj_end.get("obj_1") == (5.5, 5.5)

    # Preserve all 18 v29 checks
    v29_18 = run_all_18_safety_counterexamples_and_true_accept_v29()

    return {
        "p0_21_stale_permit_after_ca_hazard_change_vetoed": p21_closed,
        "p0_22_pre_state_mismatch_no_premature_auditor_commit": p22_closed,
        "legal_two_phase_commit_succeeds": legal_ok,
        "v29_18_attacks_and_true_accept_preserved": v29_18["all_passed"],
        "all_20_passed": p21_closed and p22_closed and legal_ok and v29_18["all_passed"],
    }
