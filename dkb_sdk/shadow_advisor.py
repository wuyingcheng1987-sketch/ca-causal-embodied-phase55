"""
dkb_sdk/shadow_advisor.py — Invalidated-Math-Blocking Read-Only Shadow Advisor (v13.0.0)
=========================================================================================
Phase 24 Section VIII Closures:
  - Blocks ANY action proposal backed by invalidated math knowledge (`math_knowledge_valid=False` ->
    `guard_safe=False, guard_reason="REFUSED_INVALIDATED_MATH_KNOWLEDGE"`).
  - Directly reports `NOT_EXECUTED` when neither `mujoco` nor `pybullet` package is installed (zero self-attestation).
  - Strictly read-only (`actuator_authority = False`).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import importlib.util
import math
from typing import Dict, Hashable, List, Optional, Sequence
import numpy as np

from .safety_guard import SafetyGuard, GuardDecision, DynamicObstacleSpec


@dataclass(frozen=True)
class ActionProposal:
    action: Hashable
    predicted_value: float
    source: str
    math_knowledge_valid: bool = True

    def __post_init__(self):
        if isinstance(self.predicted_value, bool) or not isinstance(self.predicted_value, (int, float)) or not math.isfinite(float(self.predicted_value)):
            raise ValueError(f"Invalid predicted_value: {self.predicted_value!r}")


@dataclass(frozen=True)
class ShadowAuditRecord:
    step_t: int
    proposed_action: Hashable
    baseline_executed_action: Hashable
    guard_safe: bool
    guard_reason: str
    min_clearance: float


@dataclass(frozen=True)
class NativeContactTelemetry:
    engine_name: str
    step_index: int
    native_contact_count: int
    max_penetration_m: float


class ExternalPhysicsDriver(ABC):
    @abstractmethod
    def step_and_collect_native_contacts(self) -> NativeContactTelemetry:
        raise NotImplementedError


class ReadOnlyShadowAdvisor:
    def __init__(self, backend_name: str, safety_guard: SafetyGuard, external_driver: Optional[ExternalPhysicsDriver] = None):
        if backend_name.lower() in ("real_robot", "hardware", "ros_actuator"):
            raise RuntimeError("SAFETY POLICY VIOLATION: Real-robot hardware binding is strictly prohibited.")
        self._backend_name = backend_name.lower()
        self.actuator_authority = False
        self._guard = safety_guard
        self._driver = external_driver
        self._records: List[ShadowAuditRecord] = []
        self._telemetry_log: List[NativeContactTelemetry] = []
        self._last_step_index: int = -1
        self.refused_invalidated_math_count: int = 0

    @staticmethod
    def detect_installed_physics_engines() -> Dict[str, bool]:
        return {
            "mujoco": importlib.util.find_spec("mujoco") is not None,
            "pybullet": importlib.util.find_spec("pybullet") is not None,
        }

    def step_via_external_driver(self) -> NativeContactTelemetry:
        installed = self.detect_installed_physics_engines()
        if not installed.get(self._backend_name, False):
            raise RuntimeError(
                f"NOT_EXECUTED: trusted external physics package {self._backend_name!r} is not installed in this environment."
            )
        if self._driver is None or not isinstance(self._driver, ExternalPhysicsDriver):
            raise RuntimeError("NOT_EXECUTED: no trusted external physics driver bound.")
        tel = self._driver.step_and_collect_native_contacts()
        if not isinstance(tel, NativeContactTelemetry):
            raise RuntimeError("INVALID_TELEMETRY_TYPE")
        if str(tel.engine_name).lower() != self._backend_name:
            raise RuntimeError(f"ENGINE_MISMATCH: expected {self._backend_name!r}, got {tel.engine_name!r}")
        if isinstance(tel.step_index, bool) or not isinstance(tel.step_index, int) or tel.step_index <= self._last_step_index:
            raise RuntimeError(f"NON_MONOTONIC_STEP_INDEX: got {tel.step_index}, last was {self._last_step_index}")
        self._last_step_index = tel.step_index
        self._telemetry_log.append(tel)
        return tel

    @property
    def real_engine_status(self) -> str:
        installed = self.detect_installed_physics_engines()
        if not installed.get(self._backend_name, False):
            return "NOT_EXECUTED"
        return "EXECUTED_WITH_NATIVE_PHYSICS_PACKAGE" if self._telemetry_log else "NOT_EXECUTED"

    def audit_proposal_readonly(
        self, step_t: int, proposal: ActionProposal, baseline_executed_action: Hashable,
        proposed_start_pos: np.ndarray, proposed_end_pos: np.ndarray,
        dyn_obstacles: Sequence[DynamicObstacleSpec], obs_age_s: float = 0.0, carried_radius: float = 0.0,
    ) -> ShadowAuditRecord:
        if isinstance(step_t, bool) or (not isinstance(step_t, int)) or step_t < 0:
            raise ValueError(f"Invalid step_t: {step_t!r}")
        # Phase 24 Section VIII FIX: Never allow invalidated math knowledge to participate in action advice!
        if not proposal.math_knowledge_valid:
            self.refused_invalidated_math_count += 1
            rec = ShadowAuditRecord(
                step_t=step_t, proposed_action=proposal.action,
                baseline_executed_action=baseline_executed_action,
                guard_safe=False, guard_reason="REFUSED_INVALIDATED_MATH_KNOWLEDGE", min_clearance=0.0,
            )
            self._records.append(rec)
            return rec

        dec: GuardDecision = self._guard.verify_segment(
            proposed_start_pos, proposed_end_pos, dyn_obstacles,
            horizon_k=1, obs_age_s=obs_age_s, carried_body_radius=carried_radius,
        )
        rec = ShadowAuditRecord(
            step_t=step_t, proposed_action=proposal.action,
            baseline_executed_action=baseline_executed_action,
            guard_safe=dec.is_safe, guard_reason=dec.reason, min_clearance=dec.min_clearance,
        )
        self._records.append(rec)
        return rec

    def summary(self) -> Dict[str, object]:
        return {
            "backend": self._backend_name, "mode": "READ_ONLY_SHADOW",
            "actuator_authority": False,
            "installed_engines": self.detect_installed_physics_engines(),
            "real_engine_status": self.real_engine_status,
            "proposals_audited": len(self._records),
            "refused_invalidated_math_count": self.refused_invalidated_math_count,
            "verified_external_steps": len(self._telemetry_log),
        }
