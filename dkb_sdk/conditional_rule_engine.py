"""
dkb_sdk/conditional_rule_engine.py — Strict Bool-Success & Hardened Receipt Rule Engine (v9.0.0)
=================================================================================================
Section V-6 Closure:
  Rejects non-boolean `succeeded` (`"yes"`, `1`, `0`, `None`) in `record_receipt_feedback`!
"""

from dataclasses import dataclass, field
import math
import time
from typing import Dict, Hashable, List, Optional, Sequence, Set, Tuple
import numpy as np


@dataclass
class ExecutionReceipt:
    exec_id: str
    trigger_sig: str
    rule_version: int
    expected_action: Hashable
    expected_context: str
    state_snapshot: Tuple[int, ...]
    issued_ts_s: float


@dataclass
class ConditionalRule:
    trigger_sig: str
    inhibit_action: Hashable
    preferred_action: Hashable
    wake_weights: Dict[int, float]
    source_episode: int
    applicable_context: str = ""
    attribution: str = "NEW_RULE_GENERATION"
    status: str = "CANDIDATE"
    version: int = 1
    invocations: int = 0
    successes: int = 0
    failures: int = 0
    safety_aborts: int = 0
    precondition_pred: str = ""
    effect_pred: str = ""

    @property
    def confidence(self) -> float:
        denom = self.successes + self.failures
        return (float(self.successes) / float(denom)) if denom > 0 else 0.0

    @property
    def wilson_lcb(self) -> float:
        n = self.successes + self.failures
        if n <= 0:
            return 0.0
        z = 1.28
        p = float(self.successes) / float(n)
        denom = 1.0 + (z * z) / n
        center = p + (z * z) / (2.0 * n)
        rad = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)
        return max(0.0, (center - rad) / denom)

    def refresh_status(self, conf_thresh: float = 0.50, lcb_verify_thresh: float = 0.38) -> None:
        if self.safety_aborts >= 2 or (self.failures >= 4 and self.confidence < 0.25):
            self.status = "FORBIDDEN"
        elif (self.successes + self.failures) >= 2 and self.confidence < conf_thresh:
            self.status = "INVALIDATED"
        elif self.successes >= 2 and self.wilson_lcb >= lcb_verify_thresh:
            self.status = "VERIFIED"
        else:
            self.status = "CANDIDATE"

    def to_dict(self) -> Dict[str, object]:
        return {
            "trigger_sig": self.trigger_sig, "inhibit_action": self.inhibit_action,
            "preferred_action": self.preferred_action,
            "wake_weights": {str(k): round(float(v), 6) for k, v in self.wake_weights.items()},
            "source_episode": self.source_episode, "applicable_context": self.applicable_context,
            "attribution": self.attribution, "status": self.status, "version": self.version,
            "invocations": self.invocations, "successes": self.successes,
            "failures": self.failures, "safety_aborts": self.safety_aborts,
            "precondition_pred": self.precondition_pred, "effect_pred": self.effect_pred,
            "confidence": round(self.confidence, 4), "wilson_lcb": round(self.wilson_lcb, 4),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "ConditionalRule":
        r = cls(
            trigger_sig=str(d["trigger_sig"]), inhibit_action=d["inhibit_action"],
            preferred_action=d["preferred_action"],
            wake_weights={int(k): float(v) for k, v in d.get("wake_weights", {}).items()},
            source_episode=int(d.get("source_episode", -1)),
            applicable_context=str(d.get("applicable_context", "")),
            attribution=str(d.get("attribution", "NEW_RULE_GENERATION")),
            status=str(d.get("status", "CANDIDATE")), version=int(d.get("version", 1)),
            invocations=int(d.get("invocations", 0)), successes=int(d.get("successes", 0)),
            failures=int(d.get("failures", 0)), safety_aborts=int(d.get("safety_aborts", 0)),
            precondition_pred=str(d.get("precondition_pred", "")),
            effect_pred=str(d.get("effect_pred", "")),
        )
        r.refresh_status()
        return r


@dataclass
class _PendingFailure:
    trigger_sig: str
    context_sig: str
    failed_action: Hashable
    phi_failed: np.ndarray
    tried_alternatives: List[Hashable] = field(default_factory=list)
    ttl_steps: int = 12


class ConditionalRuleEngine:
    def __init__(
        self,
        verify_reward_thresh: float = 0.85,
        max_rule_dims: int = 4,
        confidence_threshold: float = 0.50,
        lcb_verify_thresh: float = 0.38,
        max_feedback_age_s: float = 2.0,
        use_rule_generation: bool = True,
        use_persistent_reuse: bool = True,
        allow_candidate_exploration: bool = False,
        freeze_rule_feedback: bool = False,
    ):
        self.verify_reward_thresh = float(verify_reward_thresh)
        self.max_rule_dims = int(max_rule_dims)
        self.confidence_threshold = float(confidence_threshold)
        self.lcb_verify_thresh = float(lcb_verify_thresh)
        self.max_feedback_age_s = float(max_feedback_age_s)
        self.use_rule_generation = bool(use_rule_generation)
        self.use_persistent_reuse = bool(use_persistent_reuse)
        self.allow_candidate_exploration = bool(allow_candidate_exploration)
        self.freeze_rule_feedback = bool(freeze_rule_feedback)

        self.rules: Dict[str, ConditionalRule] = {}
        self._pending: Optional[_PendingFailure] = None
        self._exec_seq: int = 0
        self._open_receipts: Dict[str, ExecutionReceipt] = {}
        self._consumed_exec_ids: Set[str] = set()
        self._active_exec_id: Optional[str] = None

        self.rules_generated: int = 0
        self.rules_reused: int = 0
        self.rules_invalidated: int = 0
        self.rules_forbidden: int = 0
        self.attribution_rejects: int = 0
        self.exploration_trials: int = 0
        self.verify_cpu_s: float = 0.0
        self.repair_cpu_s: float = 0.0

    def reset_episode(self) -> None:
        self._pending = None; self._active_exec_id = None; self._open_receipts.clear()
        if not self.use_persistent_reuse:
            self.rules.clear()

    @staticmethod
    def _valid_timestamp(ts: object) -> bool:
        if isinstance(ts, bool) or (not isinstance(ts, (int, float, np.number))):
            return False
        v = float(ts)
        return math.isfinite(v) and v >= 0.0

    @staticmethod
    def _valid_snapshot(snap: object) -> bool:
        if snap is None or (not isinstance(snap, (tuple, list))) or len(snap) == 0:
            return False
        return all((not isinstance(e, bool)) and isinstance(e, (int, np.integer)) for e in snap)

    def lookup_callable_rule(self, trigger_sig: str, context_sig: Optional[str] = None, allow_candidate: Optional[bool] = None) -> Optional[ConditionalRule]:
        rule = self.rules.get(trigger_sig)
        if rule is None or rule.status in ("INVALIDATED", "FORBIDDEN"):
            return None
        if context_sig is not None and rule.applicable_context and rule.applicable_context != context_sig:
            return None
        cand_ok = self.allow_candidate_exploration if allow_candidate is None else bool(allow_candidate)
        if rule.status == "CANDIDATE" and not cand_ok:
            return None
        if rule.status == "VERIFIED" and rule.wilson_lcb < self.lcb_verify_thresh:
            return None
        return rule

    def record_receipt_feedback(
        self,
        exec_id: str,
        requested_action: Hashable,
        actual_executed_action: Hashable,
        executed_context: str,
        succeeded: object,
        safety_event: object = False,
        state_snapshot: Optional[Tuple[int, ...]] = None,
        feedback_ts_s: Optional[float] = None,
    ) -> Tuple[bool, str]:
        if exec_id in self._consumed_exec_ids:
            self.attribution_rejects += 1; return False, "REJECT_DUPLICATE_FEEDBACK"
        receipt = self._open_receipts.pop(exec_id, None)
        if receipt is None:
            self.attribution_rejects += 1; return False, "REJECT_UNRECORDED_EXEC_ID"
        self._consumed_exec_ids.add(exec_id)

        # Section V-6 FIX: Reject non-boolean `succeeded` or `safety_event` (e.g. "yes", 1, 0)!
        if (not isinstance(succeeded, bool)) or (not isinstance(safety_event, bool)):
            self.attribution_rejects += 1
            return False, "REJECT_NON_BOOL_OUTCOME_FLAG"
        if not self._valid_snapshot(state_snapshot):
            self.attribution_rejects += 1; return False, "REJECT_INVALID_STATE_SNAPSHOT"
        raw_ts = time.perf_counter() if feedback_ts_s is None else feedback_ts_s
        if (not self._valid_timestamp(receipt.issued_ts_s)) or (not self._valid_timestamp(raw_ts)):
            self.attribution_rejects += 1; return False, "REJECT_INVALID_TIMESTAMP"
        now_s = float(raw_ts)
        if (now_s < receipt.issued_ts_s) or ((now_s - receipt.issued_ts_s) > self.max_feedback_age_s):
            self.attribution_rejects += 1; return False, "REJECT_STALE_FEEDBACK"

        rule = self.rules.get(receipt.trigger_sig)
        if rule is None or rule.version != receipt.rule_version:
            self.attribution_rejects += 1; return False, "REJECT_RULE_VERSION_MISMATCH"
        if tuple(int(e) for e in state_snapshot) != receipt.state_snapshot:
            self.attribution_rejects += 1; return False, "REJECT_STATE_SNAPSHOT_MISMATCH"
        if receipt.expected_context and executed_context != receipt.expected_context:
            self.attribution_rejects += 1; return False, "REJECT_CONTEXT_MISMATCH"
        if self.freeze_rule_feedback:
            return True, "FROZEN_FEEDBACK_NOOP"

        prev_status = rule.status
        if safety_event and requested_action == receipt.expected_action:
            rule.safety_aborts += 1; rule.failures += 1
            rule.refresh_status(self.confidence_threshold, self.lcb_verify_thresh)
            if prev_status != "INVALIDATED" and rule.status == "INVALIDATED": self.rules_invalidated += 1
            if prev_status != "FORBIDDEN" and rule.status == "FORBIDDEN": self.rules_forbidden += 1
            return True, "ATTRIBUTED_SAFETY_ABORT"

        if actual_executed_action != requested_action or actual_executed_action != receipt.expected_action:
            self.attribution_rejects += 1; return False, "REJECT_ACTION_MISMATCH"

        if succeeded: rule.successes += 1
        else: rule.failures += 1
        rule.refresh_status(self.confidence_threshold, self.lcb_verify_thresh)
        if prev_status != "INVALIDATED" and rule.status == "INVALIDATED": self.rules_invalidated += 1
        if prev_status != "FORBIDDEN" and rule.status == "FORBIDDEN": self.rules_forbidden += 1
        return True, "ATTRIBUTED_OK"

    def on_failure(
        self, trigger_sig: str, context_sig: str, failed_action: Hashable, phi_failed: np.ndarray,
        state_snapshot: Optional[Tuple[int, ...]] = None, timestamp_s: Optional[float] = None,
        allow_candidate: Optional[bool] = None,
    ) -> Tuple[Optional[ConditionalRule], Optional[str]]:
        t0 = time.process_time()
        self._active_exec_id = None
        raw_ts = time.perf_counter() if timestamp_s is None else timestamp_s
        if (not self._valid_timestamp(raw_ts)) or (not self._valid_snapshot(state_snapshot)):
            self.attribution_rejects += 1; self.verify_cpu_s += time.process_time() - t0
            return None, None
        ts = float(raw_ts)

        if self.use_persistent_reuse:
            rule = self.lookup_callable_rule(trigger_sig, context_sig=context_sig, allow_candidate=allow_candidate)
            if rule is not None:
                rule.invocations += 1; self.rules_reused += 1; self._exec_seq += 1
                eid = f"EXEC_{self._exec_seq}"
                self._open_receipts[eid] = ExecutionReceipt(eid, trigger_sig, rule.version, rule.preferred_action, context_sig, tuple(int(e) for e in state_snapshot), ts)
                self._active_exec_id = eid
                self.verify_cpu_s += time.process_time() - t0
                return rule, eid

        if self.use_rule_generation:
            old = self.rules.get(trigger_sig)
            if old is not None and old.status == "FORBIDDEN":
                self.repair_cpu_s += time.process_time() - t0; return None, None
            self._pending = _PendingFailure(trigger_sig, context_sig, failed_action, np.asarray(phi_failed, dtype=np.float64).copy(), [], 12)
        self.repair_cpu_s += time.process_time() - t0
        return None, None

    @property
    def has_pending_exploration(self) -> bool: return self._pending is not None
    @property
    def active_exec_id(self) -> Optional[str]: return self._active_exec_id

    def select_exploration_action(self, candidate_actions: Sequence[Hashable], action_scores: Dict[Hashable, float]) -> Optional[Hashable]:
        if self._pending is None: return None
        untried = [a for a in candidate_actions if a != self._pending.failed_action and a not in self._pending.tried_alternatives]
        if not untried: return None
        chosen = max(untried, key=lambda a: action_scores.get(a, -1e9))
        self._pending.tried_alternatives.append(chosen)
        self.exploration_trials += 1
        return chosen

    def on_post_step_outcome(
        self, requested_action: Hashable, actual_executed_action: Hashable, context_sig: str,
        phi_action: np.ndarray, observed_y: float, progress_delta: float, stall_flag: bool,
        safety_event: bool, ep_id: int, dormant_reserve: Dict[int, Dict[str, object]],
        state_snapshot: Optional[Tuple[int, ...]] = None, timestamp_s: Optional[float] = None,
    ) -> Optional[ConditionalRule]:
        t0 = time.process_time()
        succeeded = bool((not stall_flag) and (not safety_event) and (observed_y >= self.verify_reward_thresh))
        if self._active_exec_id is not None:
            eid = self._active_exec_id; self._active_exec_id = None
            self.record_receipt_feedback(eid, requested_action, actual_executed_action, context_sig, succeeded, bool(safety_event), state_snapshot, timestamp_s)
        if self._pending is None:
            self.verify_cpu_s += time.process_time() - t0; return None
        self._pending.ttl_steps -= 1
        if succeeded and actual_executed_action == requested_action and actual_executed_action != self._pending.failed_action and context_sig == self._pending.context_sig:
            delta_phi = np.asarray(phi_action, dtype=np.float64) - self._pending.phi_failed
            scored = [(abs(float(delta_phi[j])) * (1.5 if (j in dormant_reserve and dormant_reserve[j].get("tier") == "CANDIDATE_DORMANT") else 1.0), j, float(delta_phi[j])) for j in range(len(delta_phi)) if abs(float(delta_phi[j])) >= 1e-6]
            scored.sort(key=lambda x: x[0], reverse=True)
            adv = max(1.5, min(5.0, float(observed_y) + 2.0 * max(0.0, progress_delta)))
            wake_w = {j: round(float(np.clip((1.0 if dj > 0 else -1.0) * max(abs(float(dormant_reserve[j]["weight"])) if j in dormant_reserve else 0.0, adv / max(1.0, abs(dj))), -6.0, 6.0)), 4) for _, j, dj in scored[: self.max_rule_dims]}
            prev = self.rules.get(self._pending.trigger_sig)
            new_rule = ConditionalRule(self._pending.trigger_sig, self._pending.failed_action, actual_executed_action, wake_w, ep_id, self._pending.context_sig, "NEW_RULE_GENERATION", "CANDIDATE", (prev.version + 1) if prev else 1, 0, 1, 0)
            new_rule.refresh_status(self.confidence_threshold, self.lcb_verify_thresh)
            self.rules[self._pending.trigger_sig] = new_rule
            self.rules_generated += 1; self._pending = None
            self.repair_cpu_s += time.process_time() - t0
            return new_rule
        if self._pending.ttl_steps <= 0: self._pending = None
        self.verify_cpu_s += time.process_time() - t0
        return None

    def to_dict(self) -> Dict[str, object]:
        return {"rules": {k: v.to_dict() for k, v in self.rules.items()}, "rules_generated": self.rules_generated, "rules_reused": self.rules_reused, "rules_invalidated": self.rules_invalidated, "rules_forbidden": self.rules_forbidden, "attribution_rejects": self.attribution_rejects, "exploration_trials": self.exploration_trials}

    def load_dict(self, data: Dict[str, object]) -> None:
        self.rules = {k: ConditionalRule.from_dict(v) for k, v in data.get("rules", {}).items()}
        self.rules_generated = int(data.get("rules_generated", len(self.rules)))
        self.rules_reused = int(data.get("rules_reused", 0))
        self.rules_invalidated = int(data.get("rules_invalidated", 0))
        self.rules_forbidden = int(data.get("rules_forbidden", 0))
        self.attribution_rejects = int(data.get("attribution_rejects", 0))
        self.exploration_trials = int(data.get("exploration_trials", 0))
