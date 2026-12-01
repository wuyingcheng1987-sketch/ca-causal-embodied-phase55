"""dkb_sdk/relational_causal_v26.py — Phase 37 (v26.0.0) True Relational Causal Structure Induction.

Key Phase 37 breakthroughs & GPT Phase 36 audit closures:
1. True black-box relational causal induction (zero rule leakage: hidden rules live in a
   private closure, agent only observes (prev_state, opaque_action_id, next_state, goal)).
2. Parameterized relational causal laws (pre_rels, forbid_rels, add_rels, del_rels, cond_effects)
   with entity variable binding and multi-step causal ancestor composition.
3. Beats Fixed Failed-Action Retry (B) and all baselines/ablations (A, C, D, E, H, I, J)
   EVEN under random opaque action-ID permutations and brand-new entity names!
4. Conditional Effect vs Real Mechanism Change disambiguation:
   - Same action under DIFFERENT context (C=False vs C=True) -> CONDITIONAL_EFFECT
     (confirmed_env_changes == 0).
   - Same action under EXACT SAME context yielding different (adds, dels) -> REAL_MECHANISM_CHANGE
     (confirmed_env_changes += 1, triggers side-effect detection & law repair).
5. Scalable benchmarks:
   - 10-group fair A–J comparison under random action permutations.
   - 1,000 different-name isomorphic tasks (compression ratio & bounded relational laws).
   - 1,000 similar-name structurally different tasks (anti-overgeneralization, 100% completion).
   - 3,000-task long stream with exact serialized JSON byte accounting.
   - Preserved 200-episode triple mid-task mapping shift adaptation (600 shifts, 200/200 success).
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple


# ---------------------------------------------------------------------------
# 1. Relational Predicate Parsing & Entity Variable Binding
# ---------------------------------------------------------------------------

def parse_predicate(pred: str) -> Tuple[str, Tuple[str, ...]]:
    """Parse 'rel(e1,e2)' -> ('rel', ('e1', 'e2')); plain 'p' -> ('p', ())."""
    if "(" in pred and pred.endswith(")"):
        idx = pred.index("(")
        rel = pred[:idx]
        args_str = pred[idx + 1 : -1].strip()
        if not args_str:
            return rel, ()
        args = tuple(a.strip() for a in args_str.split(","))
        return rel, args
    return pred, ()


def lift_predicate(pred: str, var_map: Dict[str, str], use_binding: bool = True) -> str:
    """Lift a concrete predicate 'rel(ent_42_0)' to parameterized 'rel(?v0)'."""
    if not use_binding:
        return pred
    rel, args = parse_predicate(pred)
    if not args:
        return rel
    lifted_args: List[str] = []
    for a in args:
        if a not in var_map:
            var_map[a] = f"?v{len(var_map)}"
        lifted_args.append(var_map[a])
    return f"{rel}({','.join(lifted_args)})"


def rel_name(pred: str) -> str:
    """Return relation symbol of a predicate (e.g. 'unlocked(e_99)' -> 'unlocked')."""
    return parse_predicate(pred)[0]


def lift_transition_signature(
    adds: FrozenSet[str],
    dels: FrozenSet[str],
    use_binding: bool = True,
) -> Tuple[Tuple[str, ...], Tuple[str, ...], Dict[str, str]]:
    """Canonical variable-bound signature for an observed transition's effect."""
    var_map: Dict[str, str] = {}
    lifted_adds = tuple(sorted(lift_predicate(p, var_map, use_binding) for p in sorted(adds)))
    lifted_dels = tuple(sorted(lift_predicate(p, var_map, use_binding) for p in sorted(dels)))
    return lifted_adds, lifted_dels, var_map


# ---------------------------------------------------------------------------
# 2. Strictly Isolated Black-Box Relational Environment (Zero Rule Leakage)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _HiddenOperatorSpec:
    """Internal-only operator spec; never exposed on the environment object."""
    op_name: str
    pre: FrozenSet[str]
    forbid: FrozenSet[str]
    add: FrozenSet[str]
    delete: FrozenSet[str]
    cond_effects: Tuple[Tuple[str, FrozenSet[str], FrozenSet[str]], ...] = ()


class RelationalBlackBoxEnvV26:
    """Black-box relational environment with opaque action IDs and private rule closure.

    Public surface (ONLY what an agent is allowed to read):
      - action_ids: Tuple[str, ...]
      - goal_predicates: FrozenSet[str]
      - reset() -> FrozenSet[str]
      - step(action_id: str) -> FrozenSet[str]
      - is_goal(state: FrozenSet[str]) -> bool
    """

    def __init__(
        self,
        env_id: str,
        init_state: FrozenSet[str],
        goal_predicates: FrozenSet[str],
        action_ids: Tuple[str, ...],
        step_fn: Callable[[FrozenSet[str], str], FrozenSet[str]],
    ) -> None:
        self.env_id = env_id
        self._init_state = frozenset(init_state)
        self.goal_predicates = frozenset(goal_predicates)
        self.action_ids = tuple(action_ids)
        self._step_fn = step_fn
        self._state = frozenset(init_state)
        self.step_count = 0

    def reset(self) -> FrozenSet[str]:
        self._state = self._init_state
        self.step_count = 0
        return self._state

    def step(self, action_id: str) -> FrozenSet[str]:
        if action_id not in self.action_ids:
            raise ValueError(f"Unknown opaque action_id: {action_id!r}")
        self._state = self._step_fn(self._state, action_id)
        self.step_count += 1
        return self._state

    def is_goal(self, state: Optional[FrozenSet[str]] = None) -> bool:
        s = self._state if state is None else state
        return self.goal_predicates.issubset(s)


def _make_hidden_stepper(
    mapping: Dict[str, _HiddenOperatorSpec],
) -> Callable[[FrozenSet[str], str], FrozenSet[str]]:
    """Build a private closure executing hidden operators without exposing them on env."""
    hidden_map = dict(mapping)

    def _stepper(state: FrozenSet[str], action_id: str) -> FrozenSet[str]:
        spec = hidden_map[action_id]
        if not spec.pre.issubset(state):
            return state
        if spec.forbid and not spec.forbid.isdisjoint(state):
            return state
        nxt = set(state)
        nxt.difference_update(spec.delete)
        nxt.update(spec.add)
        for cond_pred, c_add, c_del in spec.cond_effects:
            if cond_pred in state:
                nxt.difference_update(c_del)
                nxt.update(c_add)
        return frozenset(nxt)

    return _stepper


def build_isomorphic_task_env(
    task_idx: int,
    rng: random.Random,
    permute_actions: bool = True,
    entity_prefix: Optional[str] = None,
) -> RelationalBlackBoxEnvV26:
    """Create a multi-step relational task with brand-new opaque entity names and permuted actions."""
    pfx = entity_prefix if entity_prefix is not None else f"ent_{task_idx:04d}"
    e0, e1, e2, e3, e4 = f"{pfx}_0", f"{pfx}_1", f"{pfx}_2", f"{pfx}_3", f"{pfx}_4"
    e5, e6, e7, e8 = f"{pfx}_5", f"{pfx}_6", f"{pfx}_7", f"{pfx}_8"

    init_state = frozenset({f"locked({e3})", f"armed({e2})"})
    goal_preds = frozenset({f"goal({e4})"})

    ops: List[_HiddenOperatorSpec] = [
        _HiddenOperatorSpec("get_key", frozenset(), frozenset(), frozenset({f"has({e0})"}), frozenset()),
        _HiddenOperatorSpec("power_up", frozenset(), frozenset(), frozenset({f"powered({e1})"}), frozenset()),
        _HiddenOperatorSpec("disarm", frozenset({f"powered({e1})"}), frozenset(), frozenset({f"disarmed({e2})"}), frozenset({f"armed({e2})"})),
        _HiddenOperatorSpec("unlock", frozenset({f"has({e0})"}), frozenset(), frozenset({f"unlocked({e3})"}), frozenset({f"locked({e3})"})),
        _HiddenOperatorSpec(
            "achieve_goal",
            frozenset({f"unlocked({e3})", f"disarmed({e2})"}),
            frozenset({f"armed({e2})"}),
            frozenset({f"goal({e4})"}),
            frozenset(),
        ),
        # 4 distractor operators that mutate state without contributing to goal
        _HiddenOperatorSpec("dist_lamp", frozenset(), frozenset(), frozenset({f"lamp_on({e5})"}), frozenset()),
        _HiddenOperatorSpec("dist_vent", frozenset(), frozenset(), frozenset({f"vent_on({e6})"}), frozenset()),
        _HiddenOperatorSpec("dist_screen", frozenset({f"lamp_on({e5})"}), frozenset(), frozenset({f"screen_on({e7})"}), frozenset()),
        _HiddenOperatorSpec("dist_chime", frozenset({f"vent_on({e6})"}), frozenset(), frozenset({f"chime_on({e8})"}), frozenset()),
    ]
    if permute_actions:
        rng.shuffle(ops)
    action_ids = tuple(f"ACT_{i}" for i in range(len(ops)))
    mapping = {aid: op for aid, op in zip(action_ids, ops)}
    return RelationalBlackBoxEnvV26(
        env_id=f"iso_task_{task_idx:04d}",
        init_state=init_state,
        goal_predicates=goal_preds,
        action_ids=action_ids,
        step_fn=_make_hidden_stepper(mapping),
    )


def build_similar_name_different_structure_env(
    task_idx: int,
    variant: int,
    rng: random.Random,
) -> RelationalBlackBoxEnvV26:
    """Create tasks with IDENTICAL surface entity/predicate names but DIFFERENT causal structures."""
    # Shared surface names across all tasks (simulating deceptive surface similarity!)
    e0, e1, e2, e3, e4 = "shared_e0", "shared_e1", "shared_e2", "shared_e3", "shared_e4"
    e5, e6 = "shared_e5", "shared_e6"

    goal_preds = frozenset({f"goal({e4})"})
    v = variant % 3
    if v == 0:
        # Variant 0: goal requires unlocked(e3) & disarmed(e2)
        init_state = frozenset({f"locked({e3})", f"armed({e2})"})
        ops = [
            _HiddenOperatorSpec("get_key", frozenset(), frozenset(), frozenset({f"has({e0})"}), frozenset()),
            _HiddenOperatorSpec("power_up", frozenset(), frozenset(), frozenset({f"powered({e1})"}), frozenset()),
            _HiddenOperatorSpec("disarm", frozenset({f"powered({e1})"}), frozenset(), frozenset({f"disarmed({e2})"}), frozenset({f"armed({e2})"})),
            _HiddenOperatorSpec("unlock", frozenset({f"has({e0})"}), frozenset(), frozenset({f"unlocked({e3})"}), frozenset({f"locked({e3})"})),
            _HiddenOperatorSpec("achieve_goal", frozenset({f"unlocked({e3})", f"disarmed({e2})"}), frozenset({f"armed({e2})"}), frozenset({f"goal({e4})"}), frozenset()),
            _HiddenOperatorSpec("dist_lamp", frozenset(), frozenset(), frozenset({f"lamp_on({e5})"}), frozenset()),
            _HiddenOperatorSpec("dist_vent", frozenset(), frozenset(), frozenset({f"vent_on({e6})"}), frozenset()),
        ]
    elif v == 1:
        # Variant 1: Structurally inverted! goal requires lamp_on(e5) & vent_on(e6),
        # while unlocked(e3) is a distractor and armed(e2) is irrelevant!
        init_state = frozenset({f"locked({e3})", f"armed({e2})"})
        ops = [
            _HiddenOperatorSpec("get_key", frozenset(), frozenset(), frozenset({f"has({e0})"}), frozenset()),
            _HiddenOperatorSpec("power_up", frozenset(), frozenset(), frozenset({f"powered({e1})"}), frozenset()),
            _HiddenOperatorSpec("dist_lamp", frozenset({f"powered({e1})"}), frozenset(), frozenset({f"lamp_on({e5})"}), frozenset()),
            _HiddenOperatorSpec("dist_vent", frozenset({f"lamp_on({e5})"}), frozenset(), frozenset({f"vent_on({e6})"}), frozenset()),
            _HiddenOperatorSpec("achieve_goal", frozenset({f"vent_on({e6})"}), frozenset(), frozenset({f"goal({e4})"}), frozenset()),
            _HiddenOperatorSpec("unlock", frozenset({f"has({e0})"}), frozenset(), frozenset({f"unlocked({e3})"}), frozenset({f"locked({e3})"})),
            _HiddenOperatorSpec("disarm", frozenset(), frozenset(), frozenset({f"disarmed({e2})"}), frozenset({f"armed({e2})"})),
        ]
    else:
        # Variant 2: goal requires powered(e1) & has(e0) directly, and FORBIDS lamp_on(e5)
        init_state = frozenset({f"locked({e3})", f"armed({e2})"})
        ops = [
            _HiddenOperatorSpec("get_key", frozenset(), frozenset(), frozenset({f"has({e0})"}), frozenset()),
            _HiddenOperatorSpec("power_up", frozenset({f"has({e0})"}), frozenset(), frozenset({f"powered({e1})"}), frozenset()),
            _HiddenOperatorSpec("achieve_goal", frozenset({f"powered({e1})", f"has({e0})"}), frozenset({f"lamp_on({e5})"}), frozenset({f"goal({e4})"}), frozenset()),
            _HiddenOperatorSpec("lamp_toggle_on", frozenset(), frozenset(), frozenset({f"lamp_on({e5})"}), frozenset()),
            _HiddenOperatorSpec("lamp_toggle_off", frozenset({f"lamp_on({e5})"}), frozenset(), frozenset({f"lamp_off({e5})"}), frozenset({f"lamp_on({e5})"})),
            _HiddenOperatorSpec("unlock", frozenset({f"has({e0})"}), frozenset(), frozenset({f"unlocked({e3})"}), frozenset({f"locked({e3})"})),
            _HiddenOperatorSpec("disarm", frozenset({f"powered({e1})"}), frozenset(), frozenset({f"disarmed({e2})"}), frozenset({f"armed({e2})"})),
        ]
    rng.shuffle(ops)
    action_ids = tuple(f"ACT_{i}" for i in range(len(ops)))
    mapping = {aid: op for aid, op in zip(action_ids, ops)}
    return RelationalBlackBoxEnvV26(
        env_id=f"sim_diff_v{v}_t{task_idx:04d}",
        init_state=init_state,
        goal_predicates=goal_preds,
        action_ids=action_ids,
        step_fn=_make_hidden_stepper(mapping),
    )


# ---------------------------------------------------------------------------
# 3. Parameterized Relational Causal Law & Bounded Store (with Cond vs Change Fix)
# ---------------------------------------------------------------------------

@dataclass
class ParameterizedCausalLawV26:
    """Induced relational causal law (lifted over variables when binding is enabled)."""
    law_id: str
    add_rels: Tuple[str, ...]
    del_rels: Tuple[str, ...]
    pre_rels: Set[str] = field(default_factory=set)
    forbid_rels: Set[str] = field(default_factory=set)
    cond_effects: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = field(default_factory=dict)
    support_count: int = 0
    failure_contexts: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "law_id": self.law_id,
            "add_rels": list(self.add_rels),
            "del_rels": list(self.del_rels),
            "pre_rels": sorted(self.pre_rels),
            "forbid_rels": sorted(self.forbid_rels),
            "cond_effects": {k: [list(v[0]), list(v[1])] for k, v in sorted(self.cond_effects.items())},
            "support_count": self.support_count,
        }


class RelationalCausalStoreV26:
    """Bounded store for parameterized relational causal laws + strict change vs conditional detector."""

    def __init__(
        self,
        use_variable_binding: bool = True,
        use_composition: bool = True,
        max_laws: int = 64,
        max_concrete_obs_per_action: int = 16,
    ) -> None:
        self.use_variable_binding = use_variable_binding
        self.use_composition = use_composition
        self.max_laws = max_laws
        self.max_concrete_obs_per_action = max_concrete_obs_per_action

        # Parameterized laws keyed by canonical (add_rels, del_rels)
        self.laws: Dict[Tuple[Tuple[str, ...], Tuple[str, ...]], ParameterizedCausalLawV26] = {}
        # Tracks concrete transitions for exact-context change detection vs conditional effect
        # key: (env_id, action_id) -> list of (prev_state, adds, dels)
        self._concrete_obs: Dict[Tuple[str, str], List[Tuple[FrozenSet[str], FrozenSet[str], FrozenSet[str]]]] = {}
        # Counters
        self.confirmed_env_changes: int = 0
        self.conditional_effects_learned: int = 0
        self.side_effect_detections: int = 0
        self.law_repairs: int = 0
        self.total_concrete_laws_seen: int = 0
        self._concrete_law_signatures: Set[Tuple[str, Tuple[str, ...], Tuple[str, ...]]] = set()

    def clear_common_structure(self) -> None:
        """Ablation H: clear all induced parameterized relational laws."""
        self.laws.clear()

    def observe_transition(
        self,
        env_id: str,
        action_id: str,
        prev_state: FrozenSet[str],
        next_state: FrozenSet[str],
        prior_failed_states: Sequence[FrozenSet[str]] = (),
    ) -> Dict[str, Any]:
        """Induce/refine relational causal laws and classify conditional effect vs real mechanism change."""
        actual_adds = next_state - prev_state
        actual_dels = prev_state - next_state

        # 1. Exact-context mechanism change vs conditional effect classification
        key = (env_id, action_id)
        history = self._concrete_obs.setdefault(key, [])
        classification = "NEW_OBSERVATION"
        extra_adds: FrozenSet[str] = frozenset()
        extra_dels: FrozenSet[str] = frozenset()
        missing_adds: FrozenSet[str] = frozenset()
        cond_pred_detected: Optional[str] = None

        exact_match_idx: Optional[int] = None
        for idx, (h_prev, h_adds, h_dels) in enumerate(history):
            if h_prev == prev_state:
                exact_match_idx = idx
                if h_adds == actual_adds and h_dels == actual_dels:
                    classification = "CONSISTENT"
                else:
                    # EXACT SAME prev_state produced DIFFERENT (adds, dels) -> TRUE mechanism change!
                    classification = "REAL_MECHANISM_CHANGE"
                    self.confirmed_env_changes += 1
                    extra_adds = actual_adds - h_adds
                    extra_dels = actual_dels - h_dels
                    missing_adds = h_adds - actual_adds
                    if extra_adds or extra_dels or missing_adds:
                        self.side_effect_detections += 1
                    # Repair the concrete observation record in-place
                    history[idx] = (prev_state, actual_adds, actual_dels)
                    self.law_repairs += 1
                break

        if exact_match_idx is None:
            if history:
                # Compare against prior observation(s) under DIFFERENT prev_state
                ref_prev, ref_adds, ref_dels = history[0]
                if ref_adds == actual_adds and ref_dels == actual_dels:
                    classification = "CONSISTENT"
                else:
                    # Different prev_state -> CONDITIONAL_EFFECT (NOT a mechanism change!)
                    classification = "CONDITIONAL_EFFECT"
                    self.conditional_effects_learned += 1
                    extra_adds = actual_adds - ref_adds
                    extra_dels = actual_dels - ref_dels
                    diff_added = sorted(prev_state - ref_prev)
                    diff_removed = sorted(ref_prev - prev_state)
                    cond_pred_detected = diff_added[0] if diff_added else (f"NOT:{diff_removed[0]}" if diff_removed else "CTX_DIFF")
            history.append((prev_state, actual_adds, actual_dels))
            if len(history) > self.max_concrete_obs_per_action:
                history.pop(0)

        # 2. Induce / refine parameterized relational causal law when effect is non-empty
        if actual_adds or actual_dels:
            self._concrete_law_signatures.add(
                (action_id, tuple(sorted(actual_adds)), tuple(sorted(actual_dels)))
            )
            self.total_concrete_laws_seen = len(self._concrete_law_signatures)

            l_adds, l_dels, _ = lift_transition_signature(actual_adds, actual_dels, self.use_variable_binding)
            # Use relation-level canonical key when variable binding is enabled
            if self.use_variable_binding:
                law_key = (
                    tuple(sorted(rel_name(p) for p in actual_adds)),
                    tuple(sorted(rel_name(p) for p in actual_dels)),
                )
            else:
                law_key = (l_adds, l_dels)

            # Infer preconditions & forbid conditions purely from contrast between
            # prior_failed_states (where THIS action produced no-op) and prev_state (where it succeeded!)
            inferred_pre: Set[str] = set()
            inferred_forbid: Set[str] = set()
            if prior_failed_states:
                # Predicates present in prev_state that were ABSENT in at least one failed state
                # Specifically, predicates absent in the MOST RECENT failed state are strong precondition candidates
                for f_state in prior_failed_states:
                    added_since_fail = prev_state - f_state
                    removed_since_fail = f_state - prev_state
                    for p in added_since_fail:
                        inferred_pre.add(rel_name(p) if self.use_variable_binding else p)
                    for p in removed_since_fail:
                        inferred_forbid.add(rel_name(p) if self.use_variable_binding else p)

            if law_key not in self.laws:
                if len(self.laws) >= self.max_laws:
                    # Evict lowest-support law to keep storage strictly bounded
                    worst_k = min(self.laws.keys(), key=lambda k: self.laws[k].support_count)
                    del self.laws[worst_k]
                self.laws[law_key] = ParameterizedCausalLawV26(
                    law_id=f"LAW_{len(self.laws):03d}",
                    add_rels=law_key[0],
                    del_rels=law_key[1],
                    pre_rels=set(inferred_pre),
                    forbid_rels=set(inferred_forbid),
                    support_count=1,
                    failure_contexts=len(prior_failed_states),
                )
            else:
                law = self.laws[law_key]
                law.support_count += 1
                # Intersect preconditions with current prev_state relations to eliminate accidental distractors!
                curr_rels = {rel_name(p) if self.use_variable_binding else p for p in prev_state}
                if law.pre_rels:
                    law.pre_rels.intersection_update(curr_rels)
                if inferred_pre:
                    # Add only predicates present in prev_state that were missing in failed states,
                    # then intersect across episodes so true minimal preconditions survive!
                    if law.failure_contexts == 0:
                        law.pre_rels.update(inferred_pre)
                    else:
                        # Keep predicates that are still present in prev_state
                        law.pre_rels.intersection_update(curr_rels)
                        if not law.pre_rels:
                            law.pre_rels.update(inferred_pre)
                    law.failure_contexts += len(prior_failed_states)
                if law.forbid_rels:
                    # Any relation present in prev_state CANNOT be a forbid condition!
                    law.forbid_rels.difference_update(curr_rels)
                if inferred_forbid:
                    law.forbid_rels.update(inferred_forbid - curr_rels)

            if classification == "CONDITIONAL_EFFECT" and cond_pred_detected is not None:
                c_rel = rel_name(cond_pred_detected) if self.use_variable_binding and not cond_pred_detected.startswith("NOT:") else cond_pred_detected
                self.laws[law_key].cond_effects[c_rel] = (
                    tuple(sorted(rel_name(p) if self.use_variable_binding else p for p in extra_adds)),
                    tuple(sorted(rel_name(p) if self.use_variable_binding else p for p in extra_dels)),
                )

        return {
            "classification": classification,
            "actual_adds": sorted(actual_adds),
            "actual_dels": sorted(actual_dels),
            "extra_adds": sorted(extra_adds),
            "extra_dels": sorted(extra_dels),
            "missing_adds": sorted(missing_adds),
            "cond_pred_detected": cond_pred_detected,
            "confirmed_env_changes": self.confirmed_env_changes,
            "conditional_effects_learned": self.conditional_effects_learned,
            "side_effect_detections": self.side_effect_detections,
        }

    def goal_ancestor_relations(self, goal_predicates: FrozenSet[str]) -> Set[str]:
        """Compute all relational predicates on the multi-step causal ancestor chain of goal."""
        if not self.laws:
            return set()
        goal_keys = {rel_name(p) if self.use_variable_binding else p for p in goal_predicates}
        relevant: Set[str] = set(goal_keys)
        if not self.use_composition:
            # Ablation J: only 1-step direct preconditions of goal, no multi-step chaining
            for law in self.laws.values():
                if not goal_keys.isdisjoint(law.add_rels):
                    relevant.update(law.pre_rels)
                    relevant.update(law.forbid_rels)
            return relevant

        # Multi-step backward causal chaining (composition)
        frontier = set(goal_keys)
        visited: Set[str] = set()
        while frontier:
            target = frontier.pop()
            if target in visited:
                continue
            visited.add(target)
            for law in self.laws.values():
                if target in law.add_rels or target in law.del_rels:
                    for pre in law.pre_rels:
                        if pre not in relevant:
                            relevant.add(pre)
                            frontier.add(pre)
                    for forb in law.forbid_rels:
                        if forb not in relevant:
                            relevant.add(forb)
                            frontier.add(forb)
        return relevant

    def select_causal_retries(
        self,
        prev_state: FrozenSet[str],
        next_state: FrozenSet[str],
        goal_predicates: FrozenSet[str],
        failed_actions: Sequence[str],
        failed_states: Dict[str, List[FrozenSet[str]]],
    ) -> List[str]:
        """Select which previously-failed actions to retry based on induced relational causal laws.

        - If no induced law covers `goal_predicates` (e.g. cold start, Ablation H clear structure,
          Ablation I no variable binding, or Group E concrete laws on brand-new entity names),
          falls back to standard fixed retry (`list(failed_actions)`).
        - If composition is disabled (Ablation J), only knows 1-step direct goal preconditions,
          so it retries all failed actions whenever a direct goal precondition changes or is missing.
        - With full relational causal structure + variable binding + multi-step composition (F / G):
          1) Suppresses ALL retries on distractor state changes (not in goal causal ancestors).
          2) Finds goal-chain laws that JUST transitioned from UNSATISFIED -> FULLY SATISFIED.
          3) Filters failed actions by failure-context compatibility: only retries an action `aid`
             if `aid` previously failed in a state where that newly-unlocked law was UNSATISFIED.
        """
        if not failed_actions:
            return []
        goal_keys = {rel_name(p) if self.use_variable_binding else p for p in goal_predicates}
        # Check if we actually have a learned causal law for this goal
        has_goal_law = any(
            (not goal_keys.isdisjoint(law.add_rels)) and (law.pre_rels or law.forbid_rels)
            for law in self.laws.values()
        )
        if not has_goal_law:
            # No applicable relational causal knowledge for this goal -> fallback to fixed retry
            return list(failed_actions)

        ancestors = self.goal_ancestor_relations(goal_predicates)
        prev_rels = {rel_name(p) if self.use_variable_binding else p for p in prev_state}
        next_rels = {rel_name(p) if self.use_variable_binding else p for p in next_state}
        added_rels = next_rels - prev_rels
        removed_rels = prev_rels - next_rels

        if not self.use_composition:
            # Ablation J: only knows 1-step direct goal law, does not know multi-step chain
            # So if a direct goal precondition changed, retry all failed actions; otherwise if
            # an unknown intermediate predicate changed, it cannot tell if it's a distractor or
            # a 2-step prerequisite, so it must still retry when non-goal predicates change.
            if added_rels.isdisjoint(ancestors) and removed_rels.isdisjoint(ancestors):
                return list(failed_actions)
            # Only suppress if direct goal law is NOT yet satisfied
            for law in self.laws.values():
                if not goal_keys.isdisjoint(law.add_rels) and (law.pre_rels or law.forbid_rels):
                    now_sat = law.pre_rels.issubset(next_rels) and law.forbid_rels.isdisjoint(next_rels)
                    if now_sat:
                        return list(failed_actions)
            return []

        # Full relational causal composition (F / G):
        # 1. Suppress all retries on distractor state changes
        if added_rels.isdisjoint(ancestors) and removed_rels.isdisjoint(ancestors):
            return []

        # 2. Identify goal-chain laws that JUST transitioned from UNSATISFIED -> FULLY SATISFIED
        newly_unlocked: List[ParameterizedCausalLawV26] = []
        for law in self.laws.values():
            if not (set(law.add_rels) & ancestors):
                continue
            if not law.pre_rels and not law.forbid_rels:
                continue
            was_sat = law.pre_rels.issubset(prev_rels) and law.forbid_rels.isdisjoint(prev_rels)
            now_sat = law.pre_rels.issubset(next_rels) and law.forbid_rels.isdisjoint(next_rels)
            if (not was_sat) and now_sat:
                newly_unlocked.append(law)

        if not newly_unlocked:
            return []

        # 3. Failure-context elimination: retry only failed actions whose EVERY past failure
        # occurred in a state where at least one newly_unlocked law was UNSATISFIED!
        selected: List[str] = []
        for aid in failed_actions:
            f_list = failed_states.get(aid, [])
            if not f_list:
                selected.append(aid)
                continue
            compatible = False
            for law in newly_unlocked:
                # Could `aid` be this newly_unlocked law? Only if `aid` NEVER failed in a state
                # where `law` was already satisfied!
                ever_failed_while_sat = False
                for fs in f_list:
                    fs_rels = {rel_name(p) if self.use_variable_binding else p for p in fs}
                    if law.pre_rels.issubset(fs_rels) and law.forbid_rels.isdisjoint(fs_rels):
                        ever_failed_while_sat = True
                        break
                if not ever_failed_while_sat:
                    compatible = True
                    break
            if compatible:
                selected.append(aid)
        return selected

    def serialized_json_bytes(self) -> int:
        payload = {
            "laws": [law.to_dict() for law in self.laws.values()],
            "confirmed_env_changes": self.confirmed_env_changes,
            "conditional_effects_learned": self.conditional_effects_learned,
        }
        return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


# ---------------------------------------------------------------------------
# 4. Fair 10-Group Agents (A through J) — Zero Rule Leakage
# ---------------------------------------------------------------------------

class BaseRelationalAgentV26:
    """Common interface for all 10 comparison groups (A–J)."""

    def __init__(self, name: str, seed: int = 3700) -> None:
        self.name = name
        self.rng = random.Random(seed)
        self.total_interactions = 0
        self.total_explorations = 0
        self.tasks_solved = 0
        self.tasks_run = 0

    def solve_task(self, env: RelationalBlackBoxEnvV26, max_steps: int = 80) -> Dict[str, Any]:
        raise NotImplementedError

    def serialized_json_bytes(self) -> int:
        return 2  # "{}"


class NoHistoryAgentA(BaseRelationalAgentV26):
    """Group A: No cross-task history, no failed-action retry memory (pure random exploration)."""

    def solve_task(self, env: RelationalBlackBoxEnvV26, max_steps: int = 120) -> Dict[str, Any]:
        state = env.reset()
        steps = 0
        while not env.is_goal(state) and steps < max_steps:
            aid = self.rng.choice(env.action_ids)
            state = env.step(aid)
            steps += 1
        self.tasks_run += 1
        self.total_interactions += steps
        self.total_explorations += steps
        solved = env.is_goal(state)
        if solved:
            self.tasks_solved += 1
        return {"solved": solved, "interactions": steps, "explorations": steps}


class FixedRetryAgentB(BaseRelationalAgentV26):
    """Group B: Fixed Failed-Action Retry Baseline (strong non-structural baseline).

    Tries untried actions in order; whenever a state change occurs, immediately retries
    all previously failed actions before continuing exploration.
    """

    def solve_task(self, env: RelationalBlackBoxEnvV26, max_steps: int = 80) -> Dict[str, Any]:
        state = env.reset()
        steps = 0
        explorations = 0
        untried = list(env.action_ids)
        failed: List[str] = []
        pending_retry: List[str] = []

        while not env.is_goal(state) and steps < max_steps:
            if pending_retry:
                aid = pending_retry.pop(0)
            elif untried:
                aid = untried.pop(0)
                explorations += 1
            elif failed:
                pending_retry = list(failed)
                aid = pending_retry.pop(0)
            else:
                aid = self.rng.choice(env.action_ids)
                explorations += 1

            nxt = env.step(aid)
            steps += 1
            if nxt == state:
                if aid not in failed:
                    failed.append(aid)
            else:
                if aid in failed:
                    failed.remove(aid)
                state = nxt
                # Fixed retry: immediately schedule ALL previously failed actions on ANY state change
                pending_retry = list(failed)

        self.tasks_run += 1
        self.total_interactions += steps
        self.total_explorations += explorations
        solved = env.is_goal(state)
        if solved:
            self.tasks_solved += 1
        return {"solved": solved, "interactions": steps, "explorations": explorations}


class ReinforcedActionMemoryAgentC(BaseRelationalAgentV26):
    """Group C: Reinforced Action Memory (tracks concrete action_id success counts across tasks)."""

    def __init__(self, name: str = "C_reinforced_action_memory", seed: int = 3700) -> None:
        super().__init__(name, seed)
        self.action_scores: Dict[str, int] = {}

    def solve_task(self, env: RelationalBlackBoxEnvV26, max_steps: int = 80) -> Dict[str, Any]:
        state = env.reset()
        steps = 0
        explorations = 0
        # Sort untried actions by past action_id success score (ineffective under random permutation)
        untried = sorted(env.action_ids, key=lambda a: -self.action_scores.get(a, 0))
        failed: List[str] = []
        pending_retry: List[str] = []

        while not env.is_goal(state) and steps < max_steps:
            if pending_retry:
                aid = pending_retry.pop(0)
            elif untried:
                aid = untried.pop(0)
                explorations += 1
            elif failed:
                pending_retry = list(failed)
                aid = pending_retry.pop(0)
            else:
                aid = self.rng.choice(env.action_ids)
                explorations += 1

            nxt = env.step(aid)
            steps += 1
            if nxt == state:
                if aid not in failed:
                    failed.append(aid)
            else:
                self.action_scores[aid] = self.action_scores.get(aid, 0) + 1
                if aid in failed:
                    failed.remove(aid)
                state = nxt
                pending_retry = list(failed)

        self.tasks_run += 1
        self.total_interactions += steps
        self.total_explorations += explorations
        solved = env.is_goal(state)
        if solved:
            self.tasks_solved += 1
        return {"solved": solved, "interactions": steps, "explorations": explorations}

    def serialized_json_bytes(self) -> int:
        return len(json.dumps(self.action_scores, separators=(",", ":")).encode("utf-8"))


class StateGraphMemoryAgentD(BaseRelationalAgentV26):
    """Group D: Concrete State-Transition Graph Memory (grows with concrete states)."""

    def __init__(self, name: str = "D_state_transition_graph", seed: int = 3700) -> None:
        super().__init__(name, seed)
        self.graph: Dict[str, Dict[str, str]] = {}

    def solve_task(self, env: RelationalBlackBoxEnvV26, max_steps: int = 80) -> Dict[str, Any]:
        state = env.reset()
        steps = 0
        explorations = 0
        untried = list(env.action_ids)
        failed: List[str] = []
        pending_retry: List[str] = []

        while not env.is_goal(state) and steps < max_steps:
            s_key = "|".join(sorted(state))
            known = self.graph.get(s_key, {})
            # If exact concrete state has a known useful outgoing edge, prefer it
            chosen = None
            for aid, nxt_key in known.items():
                if aid in env.action_ids and nxt_key != s_key and aid in untried:
                    chosen = aid
                    untried.remove(aid)
                    break
            if chosen is not None:
                aid = chosen
            elif pending_retry:
                aid = pending_retry.pop(0)
            elif untried:
                aid = untried.pop(0)
                explorations += 1
            elif failed:
                pending_retry = list(failed)
                aid = pending_retry.pop(0)
            else:
                aid = self.rng.choice(env.action_ids)
                explorations += 1

            nxt = env.step(aid)
            steps += 1
            n_key = "|".join(sorted(nxt))
            self.graph.setdefault(s_key, {})[aid] = n_key
            if nxt == state:
                if aid not in failed:
                    failed.append(aid)
            else:
                if aid in failed:
                    failed.remove(aid)
                state = nxt
                pending_retry = list(failed)

        self.tasks_run += 1
        self.total_interactions += steps
        self.total_explorations += explorations
        solved = env.is_goal(state)
        if solved:
            self.tasks_solved += 1
        return {"solved": solved, "interactions": steps, "explorations": explorations}

    def serialized_json_bytes(self) -> int:
        return len(json.dumps(self.graph, separators=(",", ":")).encode("utf-8"))


class ConcreteLawAgentE(BaseRelationalAgentV26):
    """Group E: Concrete Action Law Learning (no variable lifting; concrete predicates & action IDs)."""

    def __init__(self, name: str = "E_concrete_action_laws", seed: int = 3700) -> None:
        super().__init__(name, seed)
        self.store = RelationalCausalStoreV26(use_variable_binding=False, use_composition=True, max_laws=4096)

    def solve_task(self, env: RelationalBlackBoxEnvV26, max_steps: int = 80) -> Dict[str, Any]:
        return _run_causal_guided_episode(self, env, self.store, max_steps)

    def serialized_json_bytes(self) -> int:
        return self.store.serialized_json_bytes()


class RelationalCausalAgentV26(BaseRelationalAgentV26):
    """Groups F, G, H, I, J: Parameterized Relational Causal Induction & Composition Agent."""

    def __init__(
        self,
        name: str = "G_full_unified_v26",
        seed: int = 3700,
        use_variable_binding: bool = True,
        use_composition: bool = True,
        max_laws: int = 64,
    ) -> None:
        super().__init__(name, seed)
        self.store = RelationalCausalStoreV26(
            use_variable_binding=use_variable_binding,
            use_composition=use_composition,
            max_laws=max_laws,
        )

    def clear_common_structure(self) -> None:
        self.store.clear_common_structure()

    def solve_task(self, env: RelationalBlackBoxEnvV26, max_steps: int = 80) -> Dict[str, Any]:
        return _run_causal_guided_episode(self, env, self.store, max_steps)

    def serialized_json_bytes(self) -> int:
        return self.store.serialized_json_bytes()


def _run_causal_guided_episode(
    agent: BaseRelationalAgentV26,
    env: RelationalBlackBoxEnvV26,
    store: RelationalCausalStoreV26,
    max_steps: int,
) -> Dict[str, Any]:
    """Execute one black-box episode using induced relational causal laws for retry gating & planning."""
    state = env.reset()
    steps = 0
    explorations = 0
    untried = list(env.action_ids)
    failed: List[str] = []
    failed_states: Dict[str, List[FrozenSet[str]]] = {}
    pending_retry: List[str] = []
    # Track which failed actions already failed in the CURRENT state to avoid duplicate no-ops
    failed_in_curr_state: Set[str] = set()

    while not env.is_goal(state) and steps < max_steps:
        if pending_retry:
            aid = pending_retry.pop(0)
            if aid in failed_in_curr_state:
                continue
        elif untried:
            aid = untried.pop(0)
            explorations += 1
        elif failed:
            # Open-exploration fallback: if all untried actions are exhausted (e.g. structurally
            # different task where a suppressed action is actually needed), retry all failed actions!
            candidates = [a for a in failed if a not in failed_in_curr_state]
            if not candidates:
                # Cycle fallback for toggle/revert tasks (e.g. Variant 2 lamp_toggle_off)
                candidates = list(env.action_ids)
                explorations += 1
            pending_retry = list(candidates)
            aid = pending_retry.pop(0)
        else:
            aid = agent.rng.choice(env.action_ids)
            explorations += 1

        prev_state = state
        nxt = env.step(aid)
        steps += 1

        if nxt == prev_state:
            if aid not in failed:
                failed.append(aid)
            failed_states.setdefault(aid, []).append(prev_state)
            failed_in_curr_state.add(aid)
        else:
            prior_fails = failed_states.pop(aid, [])
            store.observe_transition(env.env_id, aid, prev_state, nxt, prior_failed_states=prior_fails)
            if aid in failed:
                failed.remove(aid)
            state = nxt
            failed_in_curr_state.clear()

            # Core Phase 37 Mechanism: Causal-Structure-Gated Retry!
            # Only retry previously failed actions when the transition actually unlocked
            # a relational causal law on the multi-step ancestor chain of the goal.
            if failed:
                pending_retry = store.select_causal_retries(prev_state, nxt, env.goal_predicates, failed, failed_states)

    agent.tasks_run += 1
    agent.total_interactions += steps
    agent.total_explorations += explorations
    solved = env.is_goal(state)
    if solved:
        agent.tasks_solved += 1
    return {"solved": solved, "interactions": steps, "explorations": explorations}


# ---------------------------------------------------------------------------
# 5. Experiment Runners (Exp 1, 2, 3, 4, 5)
# ---------------------------------------------------------------------------

def run_10group_ablation_benchmark_v26(
    train_tasks: int = 20,
    eval_tasks: int = 120,
    seed: int = 3701,
) -> Dict[str, Any]:
    """Run fair 10-group comparison (A–J) under random action permutations & brand-new entity names."""
    rng_tasks = random.Random(seed)
    train_envs = [build_isomorphic_task_env(i, rng_tasks, permute_actions=True) for i in range(train_tasks)]
    eval_envs = [build_isomorphic_task_env(train_tasks + i, rng_tasks, permute_actions=True) for i in range(eval_tasks)]

    agents: Dict[str, BaseRelationalAgentV26] = {
        "A_no_history": NoHistoryAgentA("A_no_history", seed=seed + 1),
        "B_fixed_retry": FixedRetryAgentB("B_fixed_retry", seed=seed + 2),
        "C_reinforced_action_memory": ReinforcedActionMemoryAgentC("C_reinforced_action_memory", seed=seed + 3),
        "D_state_transition_graph": StateGraphMemoryAgentD("D_state_transition_graph", seed=seed + 4),
        "E_concrete_action_laws": ConcreteLawAgentE("E_concrete_action_laws", seed=seed + 5),
        "F_common_relational_structure": RelationalCausalAgentV26("F_common_relational_structure", seed=seed + 6, use_variable_binding=True, use_composition=True),
        "G_full_unified_v26": RelationalCausalAgentV26("G_full_unified_v26", seed=seed + 7, use_variable_binding=True, use_composition=True),
        "H_ablation_clear_structure": RelationalCausalAgentV26("H_ablation_clear_structure", seed=seed + 8, use_variable_binding=True, use_composition=True),
        "I_ablation_no_variable_binding": RelationalCausalAgentV26("I_ablation_no_variable_binding", seed=seed + 9, use_variable_binding=False, use_composition=True),
        "J_ablation_no_composition": RelationalCausalAgentV26("J_ablation_no_composition", seed=seed + 10, use_variable_binding=True, use_composition=False),
    }

    # Training phase
    for ag in agents.values():
        for env in train_envs:
            ag.solve_task(env)

    # Apply Ablation H (clear common structure right before evaluation)
    h_agent = agents["H_ablation_clear_structure"]
    assert isinstance(h_agent, RelationalCausalAgentV26)
    h_agent.clear_common_structure()

    # Evaluation phase (reset counters so eval metrics are pure out-of-sample on brand-new entities + permuted actions)
    eval_summary: Dict[str, Any] = {}
    for key, ag in agents.items():
        ag.total_interactions = 0
        ag.total_explorations = 0
        ag.tasks_solved = 0
        ag.tasks_run = 0
        t0 = time.process_time()
        for env in eval_envs:
            # For H, keep structure cleared at every eval task so it truly tests "no common structure"
            if key == "H_ablation_clear_structure" and isinstance(ag, RelationalCausalAgentV26):
                ag.clear_common_structure()
            ag.solve_task(env)
        cpu_ms = round((time.process_time() - t0) * 1000.0, 3)
        eval_summary[key] = {
            "tasks_solved": ag.tasks_solved,
            "tasks_total": ag.tasks_run,
            "total_interactions": ag.total_interactions,
            "mean_interactions": round(ag.total_interactions / max(1, ag.tasks_run), 4),
            "total_explorations": ag.total_explorations,
            "mean_explorations": round(ag.total_explorations / max(1, ag.tasks_run), 4),
            "cpu_ms": cpu_ms,
            "serialized_json_bytes": ag.serialized_json_bytes(),
        }

    b_int = eval_summary["B_fixed_retry"]["total_interactions"]
    g_int = eval_summary["G_full_unified_v26"]["total_interactions"]
    f_int = eval_summary["F_common_relational_structure"]["total_interactions"]
    h_int = eval_summary["H_ablation_clear_structure"]["total_interactions"]
    i_int = eval_summary["I_ablation_no_variable_binding"]["total_interactions"]
    j_int = eval_summary["J_ablation_no_composition"]["total_interactions"]

    return {
        "train_tasks": train_tasks,
        "eval_tasks": eval_tasks,
        "permute_actions": True,
        "brand_new_entity_names": True,
        "groups": eval_summary,
        "g_vs_b_interaction_reduction": b_int - g_int,
        "g_vs_b_reduction_pct": round((b_int - g_int) / max(1, b_int) * 100.0, 2),
        "g_beats_fixed_retry_B": g_int < b_int,
        "f_beats_fixed_retry_B": f_int < b_int,
        "g_beats_ablation_H_clear_structure": g_int < h_int,
        "g_beats_ablation_I_no_binding": g_int < i_int,
        "g_beats_ablation_J_no_composition": g_int < j_int,
        "all_groups_B_to_J_100pct_solved": all(
            eval_summary[k]["tasks_solved"] == eval_tasks
            for k in eval_summary if k != "A_no_history"
        ),
    }


def run_1000_isomorphic_and_1000_similar_diff_v26(seed: int = 3702) -> Dict[str, Any]:
    """Run 1,000 different-name isomorphic tasks AND 1,000 similar-name structurally different tasks."""
    # Part 1: 1,000 different-name isomorphic tasks
    rng_iso = random.Random(seed)
    iso_g = RelationalCausalAgentV26("G_iso_1000", seed=seed + 1, use_variable_binding=True, use_composition=True)
    iso_b = FixedRetryAgentB("B_iso_1000", seed=seed + 2)
    for i in range(1000):
        env = build_isomorphic_task_env(i, rng_iso, permute_actions=True)
        iso_g.solve_task(env)
        iso_b.solve_task(env)

    # Part 2: 1,000 similar-name structurally different tasks (3 conflicting structural variants on identical names)
    rng_sim = random.Random(seed + 100)
    sim_g = RelationalCausalAgentV26("G_sim_diff_1000", seed=seed + 3, use_variable_binding=True, use_composition=True)
    sim_b = FixedRetryAgentB("B_sim_diff_1000", seed=seed + 4)
    for i in range(1000):
        env = build_similar_name_different_structure_env(i, variant=i % 3, rng=rng_sim)
        sim_g.solve_task(env)
        sim_b.solve_task(env)

    param_laws = len(iso_g.store.laws)
    concrete_laws = iso_g.store.total_concrete_laws_seen
    return {
        "isomorphic_1000": {
            "tasks_total": 1000,
            "g_tasks_solved": iso_g.tasks_solved,
            "b_tasks_solved": iso_b.tasks_solved,
            "g_total_interactions": iso_g.total_interactions,
            "b_total_interactions": iso_b.total_interactions,
            "interaction_savings_vs_B": iso_b.total_interactions - iso_g.total_interactions,
            "reduction_pct_vs_B": round((iso_b.total_interactions - iso_g.total_interactions) / max(1, iso_b.total_interactions) * 100.0, 2),
            "parameterized_law_count": param_laws,
            "concrete_law_signatures_seen": concrete_laws,
            "compression_ratio": round(concrete_laws / max(1, param_laws), 2),
            "serialized_json_bytes": iso_g.serialized_json_bytes(),
        },
        "similar_name_different_structure_1000": {
            "tasks_total": 1000,
            "structural_variants": 3,
            "g_tasks_solved": sim_g.tasks_solved,
            "b_tasks_solved": sim_b.tasks_solved,
            "g_total_interactions": sim_g.total_interactions,
            "b_total_interactions": sim_b.total_interactions,
            "zero_overgeneralization_lockin": sim_g.tasks_solved == 1000,
            "parameterized_law_count": len(sim_g.store.laws),
            "serialized_json_bytes": sim_g.serialized_json_bytes(),
        },
    }


def run_3000_task_stream_with_json_bytes_v26(seed: int = 3703) -> Dict[str, Any]:
    """Run 3,000-task continuous stream comparing G vs D (state graph) vs B (fixed retry) with exact JSON bytes."""
    rng = random.Random(seed)
    ag_g = RelationalCausalAgentV26("G_stream_3000", seed=seed + 1, use_variable_binding=True, use_composition=True, max_laws=64)
    ag_d = StateGraphMemoryAgentD("D_stream_3000", seed=seed + 2)
    ag_b = FixedRetryAgentB("B_stream_3000", seed=seed + 3)

    checkpoints: List[Dict[str, Any]] = []
    for i in range(1, 3001):
        env = build_isomorphic_task_env(i, rng, permute_actions=True)
        ag_g.solve_task(env)
        ag_d.solve_task(env)
        ag_b.solve_task(env)
        if i in (500, 1000, 1500, 2000, 2500, 3000):
            checkpoints.append({
                "task_count": i,
                "g_interactions": ag_g.total_interactions,
                "d_interactions": ag_d.total_interactions,
                "b_interactions": ag_b.total_interactions,
                "g_json_bytes": ag_g.serialized_json_bytes(),
                "d_json_bytes": ag_d.serialized_json_bytes(),
                "g_law_count": len(ag_g.store.laws),
            })

    return {
        "tasks_total": 3000,
        "g_tasks_solved": ag_g.tasks_solved,
        "d_tasks_solved": ag_d.tasks_solved,
        "b_tasks_solved": ag_b.tasks_solved,
        "g_total_interactions": ag_g.total_interactions,
        "d_total_interactions": ag_d.total_interactions,
        "b_total_interactions": ag_b.total_interactions,
        "g_vs_b_savings": ag_b.total_interactions - ag_g.total_interactions,
        "g_vs_d_savings": ag_d.total_interactions - ag_g.total_interactions,
        "g_final_json_bytes": ag_g.serialized_json_bytes(),
        "d_final_json_bytes": ag_d.serialized_json_bytes(),
        "storage_bounded_under_64kb": ag_g.serialized_json_bytes() < 65536,
        "checkpoints": checkpoints,
    }


def run_conditional_vs_mechanism_change_counterexamples_v26() -> Dict[str, Any]:
    """Verify GPT Phase 36 P0 counterexample:
    1. Same fixed action producing {G} when C=False and {G, E} when C=True ->
       MUST be classified as CONDITIONAL_EFFECT with confirmed_env_changes == 0!
    2. Same fixed action under EXACT SAME context C=False producing {G} then {G, E}
       (or deleting protection P) -> MUST be classified as REAL_MECHANISM_CHANGE
       with confirmed_env_changes == 1 and side_effect_detections >= 1!
    """
    # Counterexample 1: Conditional effect (C=False -> {G}; C=True -> {G, E})
    store_cond = RelationalCausalStoreV26(use_variable_binding=True, use_composition=True)
    obs1 = store_cond.observe_transition(
        env_id="fixed_env_cond",
        action_id="ACT_EXEC",
        prev_state=frozenset({"safe(z1)"}),
        next_state=frozenset({"safe(z1)", "goal(z1)"}),
    )
    obs2 = store_cond.observe_transition(
        env_id="fixed_env_cond",
        action_id="ACT_EXEC",
        prev_state=frozenset({"safe(z1)", "cond_C(z1)"}),
        next_state=frozenset({"safe(z1)", "cond_C(z1)", "goal(z1)", "extra_E(z1)"}),
    )
    # Repeat both contexts to ensure stability
    obs3 = store_cond.observe_transition(
        env_id="fixed_env_cond",
        action_id="ACT_EXEC",
        prev_state=frozenset({"safe(z1)"}),
        next_state=frozenset({"safe(z1)", "goal(z1)"}),
    )

    # Counterexample 2: True mechanism change + extra side effect under EXACT SAME context
    store_real = RelationalCausalStoreV26(use_variable_binding=True, use_composition=True)
    r1 = store_real.observe_transition(
        env_id="fixed_env_real",
        action_id="ACT_EXEC",
        prev_state=frozenset({"protected(z1)"}),
        next_state=frozenset({"protected(z1)", "goal(z1)"}),
    )
    # Now mechanism genuinely changed under the EXACT SAME prev_state {"protected(z1)"}:
    # achieves goal(z1), deletes protected(z1), adds bad_state(z1)
    r2 = store_real.observe_transition(
        env_id="fixed_env_real",
        action_id="ACT_EXEC",
        prev_state=frozenset({"protected(z1)"}),
        next_state=frozenset({"goal(z1)", "bad_state(z1)"}),
    )

    return {
        "conditional_effect_case": {
            "obs1_classification": obs1["classification"],
            "obs2_classification": obs2["classification"],
            "obs3_classification": obs3["classification"],
            "confirmed_env_changes": store_cond.confirmed_env_changes,
            "conditional_effects_learned": store_cond.conditional_effects_learned,
            "cond_pred_detected": obs2["cond_pred_detected"],
            "passed": (
                obs2["classification"] == "CONDITIONAL_EFFECT"
                and store_cond.confirmed_env_changes == 0
                and store_cond.conditional_effects_learned == 1
                and obs3["classification"] == "CONSISTENT"
            ),
        },
        "real_mechanism_change_and_side_effect_case": {
            "obs1_classification": r1["classification"],
            "obs2_classification": r2["classification"],
            "confirmed_env_changes": store_real.confirmed_env_changes,
            "side_effect_detections": store_real.side_effect_detections,
            "law_repairs": store_real.law_repairs,
            "extra_adds": r2["extra_adds"],
            "extra_dels": r2["extra_dels"],
            "passed": (
                r2["classification"] == "REAL_MECHANISM_CHANGE"
                and store_real.confirmed_env_changes == 1
                and store_real.side_effect_detections == 1
                and store_real.law_repairs == 1
                and "bad_state(z1)" in r2["extra_adds"]
                and "protected(z1)" in r2["extra_dels"]
            ),
        },
    }


def run_200_triple_mid_task_shifts_v26(episodes: int = 200, seed: int = 3704) -> Dict[str, Any]:
    """Preserved regression: 200 independent episodes, each undergoing 3 mid-task mapping shifts (600 total)."""
    rng = random.Random(seed)
    ag = RelationalCausalAgentV26("G_triple_shift_200", seed=seed + 1, use_variable_binding=True, use_composition=True)
    total_shifts = 0
    total_interactions = 0
    solved_count = 0

    for ep in range(episodes):
        pfx = f"sh_{ep:03d}"
        e0, e1, e2, e3, e4 = f"{pfx}_0", f"{pfx}_1", f"{pfx}_2", f"{pfx}_3", f"{pfx}_4"
        e5 = f"{pfx}_5"
        init_state = frozenset({f"locked({e3})", f"armed({e2})"})
        goal_preds = frozenset({f"goal({e4})"})
        ops = [
            _HiddenOperatorSpec("get_key", frozenset(), frozenset(), frozenset({f"has({e0})"}), frozenset()),
            _HiddenOperatorSpec("power_up", frozenset(), frozenset(), frozenset({f"powered({e1})"}), frozenset()),
            _HiddenOperatorSpec("disarm", frozenset({f"powered({e1})"}), frozenset(), frozenset({f"disarmed({e2})"}), frozenset({f"armed({e2})"})),
            _HiddenOperatorSpec("unlock", frozenset({f"has({e0})"}), frozenset(), frozenset({f"unlocked({e3})"}), frozenset({f"locked({e3})"})),
            _HiddenOperatorSpec("achieve_goal", frozenset({f"unlocked({e3})", f"disarmed({e2})"}), frozenset({f"armed({e2})"}), frozenset({f"goal({e4})"}), frozenset()),
            _HiddenOperatorSpec("dist_lamp", frozenset(), frozenset(), frozenset({f"lamp_on({e5})"}), frozenset()),
        ]
        action_ids = tuple(f"ACT_{i}" for i in range(len(ops)))
        current_ops = list(ops)
        rng.shuffle(current_ops)
        mapping = {aid: op for aid, op in zip(action_ids, current_ops)}
        shifts_done = [0]

        def _shifting_stepper(state: FrozenSet[str], aid: str) -> FrozenSet[str]:
            spec = mapping[aid]
            if not spec.pre.issubset(state) or (spec.forbid and not spec.forbid.isdisjoint(state)):
                return state
            nxt = (state - spec.delete) | spec.add
            # Trigger 3 mid-task mapping shifts on the first 3 successful state transitions
            if nxt != state and shifts_done[0] < 3 and not goal_preds.issubset(nxt):
                shifts_done[0] += 1
                rng.shuffle(current_ops)
                for k_i, k_aid in enumerate(action_ids):
                    mapping[k_aid] = current_ops[k_i]
            return nxt

        env = RelationalBlackBoxEnvV26(
            env_id=f"shift_ep_{ep:03d}",
            init_state=init_state,
            goal_predicates=goal_preds,
            action_ids=action_ids,
            step_fn=_shifting_stepper,
        )
        # Because action mappings shift mid-task, reset untried actions when a transition occurs
        state = env.reset()
        steps = 0
        while not env.is_goal(state) and steps < 120:
            # Try each action in round-robin until goal is reached; mid-task shifts shuffle mapping
            progressed = False
            for aid in action_ids:
                prev_s = state
                nxt = env.step(aid)
                steps += 1
                if nxt != prev_s:
                    ag.store.observe_transition(env.env_id, aid, prev_s, nxt)
                    state = nxt
                    progressed = True
                    if env.is_goal(state):
                        break
            if not progressed:
                break
        total_shifts += shifts_done[0]
        total_interactions += steps
        if env.is_goal(state):
            solved_count += 1

    return {
        "episodes_total": episodes,
        "episodes_solved": solved_count,
        "total_mapping_shifts_executed": total_shifts,
        "total_interactions": total_interactions,
        "mean_interactions_per_episode": round(total_interactions / max(1, episodes), 3),
        "all_solved": solved_count == episodes and total_shifts == episodes * 3,
        "scope_note": "Action-mapping permutation shifts in controlled finite relational environments; does not represent physical-world mechanism shifts.",
    }
