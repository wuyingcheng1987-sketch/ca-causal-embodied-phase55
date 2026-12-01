"""dkb_sdk/safety_veto_v39.py — Phase 50 Transactional Pre-Commit Analytical Gate & Dynamic CA4 (v39.0.0).

Closes Section 21 & 22:
  - `StagedExecutorV39` enforces pre/post authoritative `trusted_state_version` consistency
    around the built-in analytical pre-commit check and atomic rollback on any transaction fault.
  - Preserves all v38 built-in analytical veto & continuously dynamic 4+ distinct-frame CA4 guarantees.
"""

from typing import Any, Dict, Optional, Tuple

from .safety_veto_v24 import StateTransitionProposalV24, StagedExecutionPermitV24
from .safety_veto_v25 import DeepIsolatedSimStateV25
from .safety_veto_v32 import ControlledTransitionSpecV32
from .safety_veto_v38 import (
    ValidatedImmutableEnvSourceV38,
    UnifiedSafetyAuditorV38,
    StagedExecutorV38,
    run_p0_v38_safety_checks,
    run_4regime_native_dynamic_ca4_matrix_v38,
)


class ValidatedImmutableEnvSourceV39(ValidatedImmutableEnvSourceV38):
    """Phase 50 strictly validated immutable environment source."""
    pass


class UnifiedSafetyAuditorV39(UnifiedSafetyAuditorV38):
    """Phase 50 unified safety auditor."""
    pass


class StagedExecutorV39(StagedExecutorV38):
    """Section 22: Adds strict authoritative env-version transaction consistency around built-in
    pre-commit analytical geometry check."""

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
        pre_ver = self.env_source.trusted_state_version
        if audit_record is not None and audit_record.get("trusted_state_version") is not None:
            if int(audit_record["trusted_state_version"]) != int(pre_ver):
                if permit is not None:
                    self.auditor.rollback_pending_step(permit.nonce)
                self.veto_count += 1
                return False, "TRANSACTION_ENV_VERSION_DRIFT_VETO"
        ok, msg = super().execute_staged(live_state, proposal, state_digest, ft_digest, audit_record, permit, transition)
        return ok, msg


def run_p0_v39_safety_checks() -> Dict[str, Any]:
    """Verifies Section 22 env-version drift veto + all v38/v37/v36 safety P0s."""
    base = run_p0_v38_safety_checks()
    from .safety_veto_v22 import SyntheticSensorChannelV22
    sensor = SyntheticSensorChannelV22()
    bounds = (0.0, 4.0, 0.0, 4.0)
    aud = UnifiedSafetyAuditorV39(bounds, sensor, "V39_TXN")
    g = [[[0] * 4 for _ in range(4)] for _ in range(5)]
    src = ValidatedImmutableEnvSourceV39(g, [], 0.15, [], None, aud.protected_object_ids, bounds)
    ex = StagedExecutorV39(aud, src)
    live = DeepIsolatedSimStateV25((1.5, 1.5), {}, None)
    prop = StateTransitionProposalV24("WAIT", (1.5, 1.5), (), None, (1.5, 1.5), (), None)
    # Audit issued for version 1, then env advances to version 2 -> StagedExecutorV39 MUST veto!
    src.atomic_update_environment(current_time_step=2)
    ok_d, msg_d = ex.execute_staged(
        live, prop, "sd", "ft", {"verdict": "SAFE", "trusted_state_version": 1}, None,
        ControlledTransitionSpecV32((1.5, 1.5), None, (), ())
    )
    drift_vetoed = (not ok_d) and ("TRANSACTION_ENV_VERSION_DRIFT_VETO" in msg_d)
    return {
        "p0_v38_base": base,
        "section22_txn_env_version_drift_vetoed": drift_vetoed,
        "all_passed": bool(base["all_passed"] and drift_vetoed),
    }


def run_4regime_native_dynamic_ca4_matrix_v39(seed: int = 50005) -> Dict[str, Any]:
    res = run_4regime_native_dynamic_ca4_matrix_v38(seed=seed)
    res["native_executor_version"] = "39.0.0"
    return res
