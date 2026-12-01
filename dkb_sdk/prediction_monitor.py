"""
dkb_sdk/prediction_monitor.py — Prediction Error & Ineffective Action Monitor (v2.0.0)
======================================================================================
Supports independent ablation switches for `use_inhibition` and `use_quotient_tabu`,
plus tracks first-failure counts and total failure/stall events for continual-learning
discrimination audits.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Hashable, Optional, Set, Tuple


@dataclass
class MonitorEvent:
    prediction_error: float
    is_surprise: bool
    is_stall: bool
    is_loop: bool
    is_ineffective: bool
    is_repeated_ineffective: bool
    trigger_signature: Optional[str]


class PredictionMonitor:
    """Environment-agnostic prediction error, inhibition, and quotient-tabu monitor."""

    def __init__(
        self,
        error_threshold: float = 0.55,
        progress_eps: float = 0.04,
        loop_visit_threshold: int = 2,
        tabu_penalty: float = 0.45,
        use_inhibition: bool = True,
        use_quotient_tabu: bool = True,
    ):
        self.error_threshold = float(error_threshold)
        self.progress_eps = float(progress_eps)
        self.loop_visit_threshold = int(loop_visit_threshold)
        self.tabu_penalty = float(tabu_penalty)
        self.use_inhibition = bool(use_inhibition)
        self.use_quotient_tabu = bool(use_quotient_tabu)
        self.reset_episode()

    def reset_episode(self) -> None:
        self.visited_buckets: Counter = Counter()
        self.bucket_action_visits: Counter = Counter()
        self.inhibited_by_context: Dict[str, Set[Hashable]] = defaultdict(set)
        self.last_action: Optional[Hashable] = None
        self.last_context: Optional[str] = None
        self.last_was_ineffective: bool = False
        self.ineffective_repeats: int = 0
        self.surprise_events: int = 0
        self.stall_events: int = 0
        self.loop_events: int = 0

    def is_inhibited(self, context_sig: str, action: Hashable) -> bool:
        if not self.use_inhibition:
            return False
        return action in self.inhibited_by_context.get(context_sig, set())

    def inhibit(self, context_sig: str, action: Hashable) -> None:
        if self.use_inhibition:
            self.inhibited_by_context[context_sig].add(action)

    def clear_inhibited(self, context_sig: Optional[str] = None) -> None:
        if context_sig is None:
            self.inhibited_by_context.clear()
        else:
            self.inhibited_by_context.pop(context_sig, None)

    def quotient_tabu_penalty(self, bucket: Tuple[int, ...], action: Hashable) -> float:
        if not self.use_quotient_tabu:
            return 0.0
        cnt = self.bucket_action_visits[(bucket, action)]
        if cnt <= 0:
            return 0.0
        return self.tabu_penalty * float(min(cnt, 6))

    def observe(
        self,
        context_sig: str,
        action: Hashable,
        predicted_y: float,
        observed_y: float,
        progress_delta: float,
        state_displacement: float,
        stall_flag: bool,
        new_bucket: Tuple[int, ...],
        prev_bucket: Optional[Tuple[int, ...]] = None,
    ) -> MonitorEvent:
        self.visited_buckets[new_bucket] += 1
        if prev_bucket is not None:
            self.bucket_action_visits[(prev_bucket, action)] += 1

        pred_err = float(predicted_y - observed_y)
        is_surprise = (pred_err > self.error_threshold) and (observed_y < 0.0)
        is_stall = bool(stall_flag) or (state_displacement < self.progress_eps and observed_y <= -0.15)
        is_loop = (
            self.visited_buckets[new_bucket] >= self.loop_visit_threshold
            and progress_delta <= self.progress_eps
        )

        is_ineff = is_stall or (state_displacement < self.progress_eps and progress_delta <= 0.0)
        is_rep = bool(
            is_ineff
            and self.last_was_ineffective
            and action == self.last_action
            and context_sig == self.last_context
        )
        if is_rep:
            self.ineffective_repeats += 1
        if is_surprise:
            self.surprise_events += 1
        if is_stall:
            self.stall_events += 1
        if is_loop:
            self.loop_events += 1

        self.last_was_ineffective = is_ineff
        self.last_action = action
        self.last_context = context_sig

        trig_sig: Optional[str] = None
        if is_stall or is_surprise:
            trig_sig = f"FAIL::{context_sig}::ACT={action}"
            self.inhibit(context_sig, action)
        elif is_loop:
            trig_sig = f"LOOP::{context_sig}::ACT={action}"

        return MonitorEvent(
            prediction_error=pred_err,
            is_surprise=is_surprise,
            is_stall=is_stall,
            is_loop=is_loop,
            is_ineffective=is_ineff,
            is_repeated_ineffective=is_rep,
            trigger_signature=trig_sig,
        )
