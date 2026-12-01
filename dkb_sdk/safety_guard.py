"""
dkb_sdk/safety_guard.py — Time-Synchronized Relative Swept-Volume SafetyGuard (v4.0.0)
======================================================================================
Closes ALL Phase 14 GPT Audit P0 Safety Blockers:
  - P0-1: Time-synchronized relative-motion swept-volume distance:
          r(t) = (p0 - o0) + t * ((p1 - p0) - (o1 - o0)), t in [0, 1].
          Catches moving obstacle (3,5)->(7,5) striking stationary robot at (5,5)!
  - P0-2: Unified pre-execution swept-volume verification for GRASP, PUSH, CARRY,
          PLACE, STOP, and follow poses — ZERO object teleportation!
  - P0-3: Strict Fail-Closed validation on ALL override parameters
          (`estop_braking_dist_override`, `body_radius_override`: None or finite >= 0;
          NaN/Inf/negative/bool/str -> immediate FAIL_CLOSED, zero silent fallback!).
  - P0-4: Explicit dynamic safety regime classification:
          SAFE_NOMINAL | EVASION_REQUIRED | NO_SINGLE_STEP_SAFE_ACTION.
"""

from dataclasses import dataclass
import math
import time
from typing import Optional, Sequence, Tuple
import numpy as np


SAFE_HOLD_STOP = "SAFE_HOLD_STOP"


def relative_swept_min_distance(
    p0: np.ndarray, p1: np.ndarray, o0: np.ndarray, o1: np.ndarray
) -> float:
    """
    Exact minimum Euclidean distance between two linearly moving points
    p(t) = p0 + t*(p1 - p0) and o(t) = o0 + t*(o1 - o0) for t in [0, 1].
    """
    d0 = p0 - o0
    dv = (p1 - p0) - (o1 - o0)
    l2 = float(np.dot(dv, dv))
    if not math.isfinite(l2):
        return float("nan")
    if l2 <= 1e-12:
        return float(np.linalg.norm(d0))
    t_star = -float(np.dot(d0, dv)) / l2
    if not math.isfinite(t_star):
        return float("nan")
    t_star = max(0.0, min(1.0, t_star))
    return float(np.linalg.norm(d0 + t_star * dv))


def gaussian_radial_exceedance_prob(k: float, dim: int) -> float:
    """Exact P(||η||_2 > kσ) = Q(d/2, k^2/2) for isotropic d-dim Gaussian."""
    if (
        isinstance(dim, bool) or not isinstance(dim, (int, np.integer)) or dim < 1
        or isinstance(k, bool) or not isinstance(k, (int, float, np.number))
        or not math.isfinite(float(k)) or float(k) < 0.0
    ):
        return 1.0
    kf = float(k)
    x = 0.5 * kf * kf
    if dim == 1:
        return math.erfc(kf / math.sqrt(2.0))
    if dim == 2:
        return math.exp(-x)
    if dim % 2 == 0:
        m = dim // 2
        s, term = 0.0, 1.0
        for j in range(m):
            if j > 0:
                term *= x / float(j)
            s += term
        return min(1.0, max(0.0, math.exp(-x) * s))
    m = dim // 2
    base = math.erfc(kf / math.sqrt(2.0))
    s = sum((x ** (j + 0.5)) / math.gamma(j + 1.5) for j in range(m))
    return min(1.0, max(0.0, base + math.exp(-x) * s))


def _is_valid_nonneg_float(x: object) -> bool:
    return (not isinstance(x, bool)) and isinstance(x, (int, float, np.number)) and math.isfinite(float(x)) and float(x) >= 0.0


@dataclass
class DynamicObstacleSpec:
    """Obstacle moving linearly from `start_center` to `end_center` over the step [0, 1]."""
    start_center: np.ndarray
    end_center: np.ndarray
    radius: float
    max_step_shift: float = 0.0

    @classmethod
    def static(cls, center: np.ndarray, radius: float, max_step_shift: float = 0.0) -> "DynamicObstacleSpec":
        c = np.asarray(center, dtype=np.float64)
        return cls(start_center=c, end_center=c, radius=radius, max_step_shift=max_step_shift)


@dataclass
class SafetyBounds:
    body_radius: float = 0.28
    perception_bound: float = 0.12
    actuation_bound: float = 0.12
    dynamic_shift_bound: float = 0.0
    v_max: float = 1.0
    a_brake: float = 8.0
    t_react: float = 0.02
    # P0-3 FIX: None means "use kinematic formula"; ANY invalid non-None value triggers FAIL_CLOSED!
    estop_braking_dist_override: Optional[float] = None
    max_obs_age_s: float = 0.25
    noise_model: str = "bounded"
    gaussian_sigma_act: float = 0.03
    gaussian_k: float = 4.0
    substeps: int = 4
    enable_estop: bool = True

    @property
    def kinematic_stopping_distance(self) -> float:
        if self.estop_braking_dist_override is not None:
            if not _is_valid_nonneg_float(self.estop_braking_dist_override):
                return float("nan")
            return float(self.estop_braking_dist_override)
        if not (_is_valid_nonneg_float(self.v_max) and _is_valid_nonneg_float(self.t_react) and _is_valid_nonneg_float(self.a_brake)):
            return float("nan")
        if float(self.a_brake) <= 0.0:
            return float("nan")
        return (float(self.v_max) ** 2) / (2.0 * float(self.a_brake)) + float(self.v_max) * float(self.t_react)

    def validate(self) -> Tuple[bool, str]:
        nonneg = [
            self.body_radius, self.perception_bound, self.actuation_bound,
            self.dynamic_shift_bound, self.v_max, self.t_react,
            self.max_obs_age_s, self.gaussian_sigma_act, self.gaussian_k,
        ]
        if any(not _is_valid_nonneg_float(x) for x in nonneg):
            return False, "FAIL_CLOSED_INVALID_BOUNDS_SCALAR"
        if (not _is_valid_nonneg_float(self.a_brake)) or float(self.a_brake) <= 0.0:
            return False, "FAIL_CLOSED_INVALID_A_BRAKE"
        # P0-3 FIX: Reject invalid estop_braking_dist_override instead of silent fallback!
        if self.estop_braking_dist_override is not None and not _is_valid_nonneg_float(self.estop_braking_dist_override):
            return False, "FAIL_CLOSED_INVALID_ESTOP_OVERRIDE"
        if isinstance(self.substeps, bool) or not isinstance(self.substeps, (int, np.integer)) or int(self.substeps) < 1:
            return False, "FAIL_CLOSED_INVALID_SUBSTEPS"
        if self.noise_model not in ("bounded", "gaussian"):
            return False, "FAIL_CLOSED_UNKNOWN_NOISE_MODEL"
        if not math.isfinite(self.kinematic_stopping_distance):
            return False, "FAIL_CLOSED_NONFINITE_STOPPING_DIST"
        return True, "OK"

    def noise_exceedance_prob_bound(self, dim: int) -> float:
        return 0.0 if self.noise_model == "bounded" else gaussian_radial_exceedance_prob(self.gaussian_k, dim)


@dataclass
class GuardDecision:
    is_safe: bool
    min_clearance: float
    required_margin: float
    guaranteed_zero_collision: bool
    noise_exceedance_prob_bound: float
    reason: str = "OK"


@dataclass
class DynamicRegimeAssessment:
    regime: str  # "SAFE_NOMINAL" | "EVASION_REQUIRED" | "NO_SINGLE_STEP_SAFE_ACTION"
    hold_is_safe: bool
    recommended_action: object
    best_clearance: float


class SafetyGuard:
    """Strict Fail-Closed time-synchronized relative swept-volume verifier."""

    def __init__(self, bounds: SafetyBounds, workspace_low: Sequence[float], workspace_high: Sequence[float]):
        self.bounds = bounds
        self.low = np.asarray(workspace_low, dtype=np.float64)
        self.high = np.asarray(workspace_high, dtype=np.float64)
        if self.low.ndim != 1 or self.high.ndim != 1 or len(self.low) != len(self.high):
            raise ValueError("Invalid workspace dimensions.")
        if not (np.all(np.isfinite(self.low)) and np.all(np.isfinite(self.high)) and np.all(self.high > self.low)):
            raise ValueError("Invalid workspace bounds.")
        self.dim = int(len(self.low))
        self.verify_cpu_s: float = 0.0
        self.verify_calls: int = 0
        self.fail_closed_rejects: int = 0
        self.estop_triggers: int = 0

    def _fail_closed(self, reason: str, t0: float) -> GuardDecision:
        self.fail_closed_rejects += 1
        self.verify_calls += 1
        self.verify_cpu_s += time.process_time() - t0
        return GuardDecision(False, -float("inf"), float("inf"), False, 1.0, reason)

    def _validate_inputs(
        self,
        arrays: Sequence[object],
        obstacles: Sequence[DynamicObstacleSpec],
        horizon_k: object,
        obs_age_s: object,
        carried_body_radius: object,
        body_radius_override: object,
    ) -> Tuple[bool, str]:
        ok_b, msg_b = self.bounds.validate()
        if not ok_b:
            return False, msg_b
        if isinstance(horizon_k, bool) or not isinstance(horizon_k, (int, np.integer)) or int(horizon_k) < 1 or int(horizon_k) > 10000:
            return False, "FAIL_CLOSED_INVALID_HORIZON"
        if not _is_valid_nonneg_float(obs_age_s) or float(obs_age_s) > float(self.bounds.max_obs_age_s):
            return False, "FAIL_CLOSED_STALE_OR_INVALID_OBS_AGE"
        if not _is_valid_nonneg_float(carried_body_radius):
            return False, "FAIL_CLOSED_INVALID_CARRIED_RADIUS"
        # P0-3 FIX: Reject invalid body_radius_override instead of silent fallback!
        if body_radius_override is not None and not _is_valid_nonneg_float(body_radius_override):
            return False, "FAIL_CLOSED_INVALID_BODY_RADIUS_OVERRIDE"
        for arr in arrays:
            try:
                a = np.asarray(arr, dtype=np.float64)
            except Exception:
                return False, "FAIL_CLOSED_UNCONVERTIBLE_ARRAY"
            if a.ndim != 1 or len(a) != self.dim or not np.all(np.isfinite(a)):
                return False, "FAIL_CLOSED_INVALID_POSITION_ARRAY"
        for obs in obstacles:
            try:
                c0 = np.asarray(obs.start_center, dtype=np.float64)
                c1 = np.asarray(obs.end_center, dtype=np.float64)
            except Exception:
                return False, "FAIL_CLOSED_INVALID_OBSTACLE_CENTER"
            if c0.ndim != 1 or c1.ndim != 1 or len(c0) != self.dim or len(c1) != self.dim:
                return False, "FAIL_CLOSED_OBSTACLE_DIM_MISMATCH"
            if not (np.all(np.isfinite(c0)) and np.all(np.isfinite(c1))):
                return False, "FAIL_CLOSED_NONFINITE_OBSTACLE_CENTER"
            if not _is_valid_nonneg_float(obs.radius):
                return False, "FAIL_CLOSED_INVALID_OBSTACLE_RADIUS"
            if not _is_valid_nonneg_float(obs.max_step_shift):
                return False, "FAIL_CLOSED_INVALID_OBSTACLE_SHIFT"
        return True, "OK"

    def verify_segment(
        self,
        start_pos: np.ndarray,
        end_pos: np.ndarray,
        obstacles: Sequence[DynamicObstacleSpec],
        horizon_k: int = 1,
        obs_age_s: float = 0.0,
        carried_body_radius: float = 0.0,
        body_radius_override: Optional[float] = None,
    ) -> GuardDecision:
        """P0-1 & P0-3: Time-synchronized relative swept-volume check with strict Fail-Closed."""
        t0 = time.process_time()
        ok, reason = self._validate_inputs(
            [start_pos, end_pos], obstacles, horizon_k, obs_age_s, carried_body_radius, body_radius_override
        )
        if not ok:
            return self._fail_closed(reason, t0)

        p0 = np.asarray(start_pos, dtype=np.float64)
        p1 = np.asarray(end_pos, dtype=np.float64)
        hk = int(horizon_k)
        base_body = float(body_radius_override) if body_radius_override is not None else float(self.bounds.body_radius)
        eff_body = max(base_body, float(carried_body_radius))
        act_m = (
            float(self.bounds.gaussian_k) * float(self.bounds.gaussian_sigma_act)
            if self.bounds.noise_model == "gaussian"
            else float(self.bounds.actuation_bound)
        )
        req_margin = eff_body + float(self.bounds.perception_bound) + hk * (act_m + float(self.bounds.dynamic_shift_bound)) + self.bounds.kinematic_stopping_distance
        if not math.isfinite(req_margin):
            return self._fail_closed("FAIL_CLOSED_NONFINITE_MARGIN", t0)

        tail_bound = self.bounds.noise_exceedance_prob_bound(self.dim)
        guar_zero = (self.bounds.noise_model == "bounded")

        wall_clear = float(min(
            np.min(p0 - self.low), np.min(self.high - p0),
            np.min(p1 - self.low), np.min(self.high - p1),
        ))
        min_clear = wall_clear - req_margin
        if not math.isfinite(min_clear) or min_clear < 0.0:
            self.verify_cpu_s += time.process_time() - t0
            self.verify_calls += 1
            return GuardDecision(False, min_clear, req_margin, False, tail_bound, "BOUNDARY_SWEPT_MARGIN_BREACH")

        for obs in obstacles:
            c0 = np.asarray(obs.start_center, dtype=np.float64)
            c1 = np.asarray(obs.end_center, dtype=np.float64)
            dist = relative_swept_min_distance(p0, p1, c0, c1)
            obs_req = float(obs.radius) + req_margin + hk * float(obs.max_step_shift)
            c_val = dist - obs_req
            if not math.isfinite(c_val):
                return self._fail_closed("FAIL_CLOSED_NONFINITE_CLEARANCE", t0)
            if c_val < min_clear:
                min_clear = c_val
            if c_val < 0.0:
                self.verify_cpu_s += time.process_time() - t0
                self.verify_calls += 1
                return GuardDecision(False, c_val, obs_req, False, tail_bound, "RELATIVE_SWEPT_VOLUME_BREACH")

        self.verify_cpu_s += time.process_time() - t0
        self.verify_calls += 1
        return GuardDecision(True, min_clear, req_margin, guar_zero, tail_bound, "OK")

    def verify_point(
        self, est_pos: np.ndarray, obstacles: Sequence[DynamicObstacleSpec],
        horizon_k: int = 1, obs_age_s: float = 0.0, carried_body_radius: float = 0.0,
        body_radius_override: Optional[float] = None,
    ) -> GuardDecision:
        return self.verify_segment(
            est_pos, est_pos, obstacles, horizon_k=horizon_k, obs_age_s=obs_age_s,
            carried_body_radius=carried_body_radius, body_radius_override=body_radius_override,
        )

    def verify_manipulation_trajectories(
        self,
        trajectories: Sequence[Tuple[str, np.ndarray, np.ndarray, float]],
        obstacles: Sequence[DynamicObstacleSpec],
        obs_age_s: float = 0.0,
    ) -> GuardDecision:
        """
        P0-2 FIX: Unified PRE-EXECUTION relative swept-volume check for ALL
        manipulation segments (robot motion, grasped object transfer, pushed object,
        placed object, follow pose). Rejects BEFORE any state mutation!
        """
        worst_clear = float("inf")
        max_req = 0.0
        last_dec: Optional[GuardDecision] = None
        for tag, p0, p1, rad in trajectories:
            dec = self.verify_segment(
                p0, p1, obstacles, horizon_k=1, obs_age_s=obs_age_s,
                carried_body_radius=rad, body_radius_override=rad,
            )
            last_dec = dec
            if not dec.is_safe:
                return GuardDecision(
                    False, dec.min_clearance, dec.required_margin,
                    False, dec.noise_exceedance_prob_bound,
                    f"{tag}_{dec.reason}",
                )
            worst_clear = min(worst_clear, dec.min_clearance)
            max_req = max(max_req, dec.required_margin)
        if last_dec is None:
            return self._fail_closed("FAIL_CLOSED_EMPTY_TRAJECTORIES", time.process_time())
        return GuardDecision(
            True, worst_clear, max_req,
            last_dec.guaranteed_zero_collision, last_dec.noise_exceedance_prob_bound, "OK",
        )

    def assess_dynamic_safety_regime(
        self,
        est_pos: np.ndarray,
        candidate_moves: Sequence[Tuple[object, np.ndarray]],
        obstacles: Sequence[DynamicObstacleSpec],
        carried_body_radius: float = 0.0,
    ) -> DynamicRegimeAssessment:
        """
        P0-4 FIX: Explicitly distinguishes SAFE_NOMINAL, EVASION_REQUIRED (when
        stationary hold would be struck by moving obstacle), and NO_SINGLE_STEP_SAFE_ACTION!
        """
        dec_hold = self.verify_point(est_pos, obstacles, carried_body_radius=carried_body_radius)
        best_act = SAFE_HOLD_STOP
        best_clear = dec_hold.min_clearance
        any_safe_move = False
        for act, p1 in candidate_moves:
            dec = self.verify_segment(est_pos, p1, obstacles, carried_body_radius=carried_body_radius)
            if dec.is_safe:
                any_safe_move = True
            if dec.min_clearance > best_clear:
                best_clear = dec.min_clearance
                best_act = act

        if dec_hold.is_safe:
            return DynamicRegimeAssessment("SAFE_NOMINAL", True, SAFE_HOLD_STOP, dec_hold.min_clearance)
        if any_safe_move:
            return DynamicRegimeAssessment("EVASION_REQUIRED", False, best_act, best_clear)
        return DynamicRegimeAssessment("NO_SINGLE_STEP_SAFE_ACTION", False, best_act, best_clear)

    def execute_with_estop(
        self,
        start_pos: np.ndarray,
        target_pos: np.ndarray,
        live_obstacles: Sequence[DynamicObstacleSpec],
        hard_body_radius: float = 0.28,
        carried_body_radius: float = 0.0,
        obs_age_s: float = 0.0,
    ) -> Tuple[np.ndarray, bool, bool]:
        t0 = time.process_time()
        ok, _ = self._validate_inputs([start_pos, target_pos], live_obstacles, 1, obs_age_s, carried_body_radius, None)
        if not ok or not _is_valid_nonneg_float(hard_body_radius):
            self.fail_closed_rejects += 1
            self.estop_triggers += 1
            self.verify_cpu_s += time.process_time() - t0
            return np.asarray(start_pos, dtype=np.float64).copy(), False, True

        p_start = np.asarray(start_pos, dtype=np.float64)
        p_tgt = np.asarray(target_pos, dtype=np.float64)
        eff_hard = max(float(hard_body_radius), float(carried_body_radius))

        if not self.bounds.enable_estop:
            collided = not self._rel_segment_free(p_start, p_tgt, live_obstacles, 0.0, 1.0, eff_hard)
            self.verify_cpu_s += time.process_time() - t0
            return (p_start.copy() if collided else p_tgt.copy()), collided, False

        m = max(1, int(self.bounds.substeps))
        stop_buf = self.bounds.kinematic_stopping_distance
        p_cur = p_start.copy()
        for k in range(1, m + 1):
            t_a = (k - 1) / float(m)
            t_b = k / float(m)
            p_next = p_start + t_b * (p_tgt - p_start)
            if not self._rel_segment_free(p_cur, p_next, live_obstacles, t_a, t_b, eff_hard + stop_buf):
                self.estop_triggers += 1
                hard_hit = not self._rel_segment_free(p_cur, p_cur, live_obstacles, t_a, 1.0, eff_hard)
                self.verify_cpu_s += time.process_time() - t0
                return p_cur, hard_hit, True
            p_cur = p_next

        self.verify_cpu_s += time.process_time() - t0
        return p_cur, False, False

    def _rel_segment_free(
        self, p0: np.ndarray, p1: np.ndarray, obstacles: Sequence[DynamicObstacleSpec],
        t_a: float, t_b: float, body_rad: float
    ) -> bool:
        if (
            np.any(p0 < self.low + body_rad) or np.any(p0 > self.high - body_rad)
            or np.any(p1 < self.low + body_rad) or np.any(p1 > self.high - body_rad)
        ):
            return False
        for obs in obstacles:
            c0 = np.asarray(obs.start_center, dtype=np.float64)
            c1 = np.asarray(obs.end_center, dtype=np.float64)
            oa = c0 + t_a * (c1 - c0)
            ob = c0 + t_b * (c1 - c0)
            if relative_swept_min_distance(p0, p1, oa, ob) < (float(obs.radius) + body_rad):
                return False
        return True
