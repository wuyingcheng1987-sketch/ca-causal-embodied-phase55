"""Phase 25 (SDK v14.0.0) — Active-Intervention Causal Discovery, Multi-Condition No-Overwrite KB,
Ambiguity-Preserving Cross-Domain Action Alignment & Continuous Unfamiliar-Task Curriculum.

Covers Sections VI & VII requirements:
1. Active interventional probes to distinguish:
   - Necessary vs. sufficient conditions (including disjunctive OR alternatives).
   - Spurious correlated variables (e.g. ambient_flicker, step_parity) vs. true causal variables.
2. Multi-condition law store: NEVER overwrites an existing law for the same action name!
   Retains multiple applicability conditions per action, selects by context, verifies online,
   and repairs only the failing condition locally.
3. Cross-domain action semantics: NO programmer-provided mapping table! Infers candidate
   action mappings from observable transitions & limited probing, explicitly preserving
   unresolvable ambiguities (`ambiguous_candidates`).
4. Continuous unfamiliar-task curriculum: retrieves existing KB -> verifies applicability ->
   composes -> identifies missing knowledge -> bounded learning ONLY on missing parts ->
   verifies & persists, measuring declining new-law count, repeated exploration, and cost.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# 1. Contextual Causal Law & Multi-Condition No-Overwrite Store
# ---------------------------------------------------------------------------

@dataclass
class ContextualCausalLaw:
    law_id: str
    action: str
    necessary_conditions: Dict[str, Any]
    sufficient_alternatives: List[Dict[str, Any]]  # Disjunctive OR branches
    excluded_spurious_vars: List[str]
    effects: Dict[str, Any]
    context_tag: str = "default"
    logical_relation: str = "AND_NECESSARY_WITH_OR_SUFFICIENT"
    verified_successes: int = 0
    verified_failures: int = 0
    repaired_count: int = 0

    def is_applicable(self, state: Dict[str, Any]) -> bool:
        for k, v in self.necessary_conditions.items():
            if state.get(k) != v:
                return False
        if self.sufficient_alternatives:
            return any(
                all(state.get(k) == v for k, v in branch.items())
                for branch in self.sufficient_alternatives
            )
        return True


class MultiConditionLawStore:
    """Stores MULTIPLE applicability laws per action name — NEVER overwrites existing laws!"""

    def __init__(self) -> None:
        self._laws_by_action: Dict[str, List[ContextualCausalLaw]] = {}
        self.overwrite_attempts_prevented: int = 0

    def register_law(self, law: ContextualCausalLaw) -> str:
        existing = self._laws_by_action.setdefault(law.action, [])
        for idx, prev in enumerate(existing):
            if (
                prev.necessary_conditions == law.necessary_conditions
                and prev.sufficient_alternatives == law.sufficient_alternatives
                and prev.effects == law.effects
            ):
                # Exact duplicate already present: increment verification count, do not duplicate
                prev.verified_successes += max(1, law.verified_successes)
                return prev.law_id
            if prev.context_tag == law.context_tag and prev.law_id == law.law_id:
                # Prevent silent overwrite: assign distinct ID and retain BOTH conditions!
                self.overwrite_attempts_prevented += 1
                law = ContextualCausalLaw(
                    law_id=f"{law.law_id}_alt{len(existing)}",
                    action=law.action,
                    necessary_conditions=dict(law.necessary_conditions),
                    sufficient_alternatives=[dict(b) for b in law.sufficient_alternatives],
                    excluded_spurious_vars=list(law.excluded_spurious_vars),
                    effects=dict(law.effects),
                    context_tag=f"{law.context_tag}_alt{len(existing)}",
                    logical_relation="OR_ALTERNATIVE_CONDITION",
                    verified_successes=law.verified_successes,
                    verified_failures=law.verified_failures,
                )
        if existing:
            self.overwrite_attempts_prevented += 1
        existing.append(law)
        return law.law_id

    def get_laws(self, action: str) -> List[ContextualCausalLaw]:
        return list(self._laws_by_action.get(action, []))

    def select_applicable(self, action: str, state: Dict[str, Any]) -> List[ContextualCausalLaw]:
        return [law for law in self._laws_by_action.get(action, []) if law.is_applicable(state)]

    def record_outcome_and_local_repair(
        self,
        law_id: str,
        state: Dict[str, Any],
        succeeded: bool,
        discovered_missing_cond: Optional[Tuple[str, Any]] = None,
    ) -> bool:
        """Verifies law online; if it fails, locally repairs ONLY that specific law's condition."""
        for laws in self._laws_by_action.values():
            for law in laws:
                if law.law_id == law_id:
                    if succeeded:
                        law.verified_successes += 1
                        return True
                    law.verified_failures += 1
                    if discovered_missing_cond is not None:
                        k, v = discovered_missing_cond
                        law.necessary_conditions[k] = v
                        law.repaired_count += 1
                    return True
        return False

    def total_laws(self) -> int:
        return sum(len(v) for v in self._laws_by_action.values())

    def all_laws(self) -> List[ContextualCausalLaw]:
        out: List[ContextualCausalLaw] = []
        for laws in self._laws_by_action.values():
            out.extend(laws)
        return out


# ---------------------------------------------------------------------------
# 2. Active-Intervention Causal Discoverer
# ---------------------------------------------------------------------------

@dataclass
class InterventionVariableReport:
    variable: str
    classification: str  # "NECESSARY_CAUSAL", "SUFFICIENT_ALTERNATIVE", "SPURIOUS_CORRELATED"
    passive_correlation: float
    intervention_effect_delta: float
    probes_executed: int


@dataclass
class ActiveDiscoveryResult:
    action: str
    discovered_law: ContextualCausalLaw
    variable_reports: List[InterventionVariableReport]
    total_interventions: int


class ActiveCausalDiscoverer:
    """Discovers true causal preconditions via active variable intervention.

    Given a simulator callback `probe_fn(state_dict, action) -> (succeeded: bool, effects: Dict)`
    and a baseline succeeding state `base_state`, perturbs each candidate variable independently
    (and pairwise for disjunctive sufficient branches) to separate:
    - Necessary causal variables (flipping breaks success unconditionally)
    - Sufficient alternative variables (OR-group: flipping one alone still succeeds,
      flipping BOTH breaks success!)
    - Spurious correlated variables (high passive correlation, zero causal effect under intervention!)
    """

    def discover_with_interventions(
        self,
        action: str,
        base_state: Dict[str, Any],
        candidate_vars: List[str],
        passive_traces: List[Tuple[Dict[str, Any], bool]],
        probe_fn: Callable[[Dict[str, Any], str], Tuple[bool, Dict[str, Any]]],
        context_tag: str = "intervened",
    ) -> ActiveDiscoveryResult:
        # 1. Measure passive correlation with success for each variable
        passive_corr: Dict[str, float] = {}
        for var in candidate_vars:
            base_val = base_state[var]
            matches = sum(
                1 for st, ok in passive_traces if (st.get(var) == base_val) == ok
            )
            passive_corr[var] = matches / max(1, len(passive_traces))

        # 2. Confirm baseline succeeds and capture observed effects
        base_ok, base_effects = probe_fn(dict(base_state), action)
        total_probes = 1
        if not base_ok:
            raise ValueError(f"Base state must succeed for action={action}")

        # 3. Single-variable interventions: flip each variable alone
        necessary: Dict[str, Any] = {}
        single_flip_still_ok: List[str] = []
        var_probe_counts: Dict[str, int] = {v: 0 for v in candidate_vars}
        var_deltas: Dict[str, float] = {v: 0.0 for v in candidate_vars}

        for var in candidate_vars:
            alt_state = dict(base_state)
            alt_state[var] = not bool(base_state[var])
            ok_after, _ = probe_fn(alt_state, action)
            total_probes += 1
            var_probe_counts[var] += 1
            if not ok_after:
                necessary[var] = base_state[var]
                var_deltas[var] = 1.0
            else:
                single_flip_still_ok.append(var)

        # 4. Pairwise interventions on remaining variables to detect disjunctive sufficient (OR) pairs!
        sufficient_or_vars: Set[str] = set()
        sufficient_branches: List[Dict[str, Any]] = []
        for i in range(len(single_flip_still_ok)):
            for j in range(i + 1, len(single_flip_still_ok)):
                vi, vj = single_flip_still_ok[i], single_flip_still_ok[j]
                alt_state = dict(base_state)
                alt_state[vi] = not bool(base_state[vi])
                alt_state[vj] = not bool(base_state[vj])
                ok_both_off, _ = probe_fn(alt_state, action)
                total_probes += 1
                var_probe_counts[vi] += 1
                var_probe_counts[vj] += 1
                if not ok_both_off:
                    sufficient_or_vars.add(vi)
                    sufficient_or_vars.add(vj)
                    var_deltas[vi] = max(var_deltas[vi], 0.5)
                    var_deltas[vj] = max(var_deltas[vj], 0.5)

        if sufficient_or_vars:
            for v in sorted(sufficient_or_vars):
                sufficient_branches.append({v: base_state[v]})

        spurious = [
            v for v in candidate_vars if v not in necessary and v not in sufficient_or_vars
        ]

        reports: List[InterventionVariableReport] = []
        for v in candidate_vars:
            if v in necessary:
                cls_name = "NECESSARY_CAUSAL"
            elif v in sufficient_or_vars:
                cls_name = "SUFFICIENT_ALTERNATIVE"
            else:
                cls_name = "SPURIOUS_CORRELATED"
            reports.append(
                InterventionVariableReport(
                    variable=v,
                    classification=cls_name,
                    passive_correlation=round(passive_corr[v], 4),
                    intervention_effect_delta=var_deltas[v],
                    probes_executed=var_probe_counts[v],
                )
            )

        law = ContextualCausalLaw(
            law_id=f"law_{action}_{context_tag}",
            action=action,
            necessary_conditions=necessary,
            sufficient_alternatives=sufficient_branches,
            excluded_spurious_vars=spurious,
            effects=dict(base_effects),
            context_tag=context_tag,
            verified_successes=1,
        )
        return ActiveDiscoveryResult(
            action=action,
            discovered_law=law,
            variable_reports=reports,
            total_interventions=total_probes,
        )


# ---------------------------------------------------------------------------
# 3. Ambiguity-Preserving Cross-Domain Action Alignment (Zero Programmer Mapping)
# ---------------------------------------------------------------------------

@dataclass
class CrossDomainAlignmentResult:
    resolved_mappings: Dict[str, str]  # target_token -> source_action (unique match only)
    ambiguous_candidates: Dict[str, List[str]]  # target_token -> multiple plausible source_actions
    unmapped_tokens: List[str]
    probes_used: int


def discover_cross_domain_action_mapping(
    source_laws: List[ContextualCausalLaw],
    target_tokens: List[str],
    probe_target_fn: Callable[[str], List[Dict[str, Any]]],
) -> CrossDomainAlignmentResult:
    """Infers candidate mappings from unknown target tokens to source actions via observable
    effect signatures — NEVER uses a programmer-provided mapping table and NEVER guesses
    when multiple source actions share the same observable effect signature.
    """
    # Build canonical effect signature per source action
    source_sigs: Dict[str, Set[Tuple[Tuple[str, Any], ...]]] = {}
    for law in source_laws:
        sig = tuple(sorted(law.effects.items()))
        source_sigs.setdefault(law.action, set()).add(sig)

    resolved: Dict[str, str] = {}
    ambiguous: Dict[str, List[str]] = {}
    unmapped: List[str] = []
    probes_used = 0

    for tok in target_tokens:
        observed_effects_list = probe_target_fn(tok)
        probes_used += max(1, len(observed_effects_list))
        obs_sigs = {tuple(sorted(eff.items())) for eff in observed_effects_list if eff}
        matches = [
            src_act
            for src_act, sset in source_sigs.items()
            if obs_sigs and (obs_sigs & sset)
        ]
        matches = sorted(set(matches))
        if len(matches) == 1:
            resolved[tok] = matches[0]
        elif len(matches) > 1:
            ambiguous[tok] = matches
        else:
            unmapped.append(tok)

    return CrossDomainAlignmentResult(
        resolved_mappings=resolved,
        ambiguous_candidates=ambiguous,
        unmapped_tokens=unmapped,
        probes_used=probes_used,
    )


# ---------------------------------------------------------------------------
# 4. Continuous Unfamiliar-Task Curriculum (Measuring Declining Learning Cost)
# ---------------------------------------------------------------------------

@dataclass
class UnfamiliarTaskSpec:
    task_id: str
    required_subgoals: List[str]  # ordered causal subgoals needed (underlying physics)
    initial_state: Dict[str, bool]
    goal_predicate: str
    available_actions: Dict[str, Tuple[Dict[str, bool], Dict[str, bool]]]  # action -> (precond, effect)


@dataclass
class CurriculumTaskMetrics:
    task_index: int
    task_id: str
    kb_laws_before: int
    reused_laws_count: int
    new_laws_learned: int
    repeated_explorations: int
    total_probes: int
    adaptation_cpu_ms: float
    solved: bool


class ContinuousTaskLearner:
    """Executes a sequence of unfamiliar tasks sharing underlying causal sub-laws.

    Pipeline per task:
    1. Retrieve existing verified laws from MultiConditionLawStore.
    2. Check applicability & attempt BFS composition to reach `goal_predicate`.
    3. If composition fails, identify ONLY the missing causal step(s) via bounded probing.
    4. Verify and persist newly discovered laws into the store.
    """

    def __init__(self, store: Optional[MultiConditionLawStore] = None) -> None:
        self.store = store if store is not None else MultiConditionLawStore()
        self.known_effects_seen: Set[Tuple[str, Tuple[Tuple[str, Any], ...]]] = set()

    def _plan_with_kb(
        self,
        init_state: Dict[str, bool],
        goal_predicate: str,
        allowed_actions: Set[str],
    ) -> Optional[List[Tuple[str, str]]]:
        """BFS composition over verified KB laws (returns list of (action, law_id) or None)."""
        from collections import deque

        start_key = tuple(sorted(init_state.items()))
        q = deque([(dict(init_state), [])])
        visited = {start_key}

        while q:
            st, path = q.popleft()
            if st.get(goal_predicate, False):
                return path
            if len(path) >= 6:
                continue
            for act in sorted(allowed_actions):
                for law in self.store.select_applicable(act, st):
                    nxt = dict(st)
                    for k, v in law.effects.items():
                        nxt[k] = v
                    nk = tuple(sorted(nxt.items()))
                    if nk not in visited:
                        visited.add(nk)
                        q.append((nxt, path + [(act, law.law_id)]))
        return None

    def run_task(self, task_index: int, task: UnfamiliarTaskSpec) -> CurriculumTaskMetrics:
        t0_cpu = time.process_time()
        kb_before = self.store.total_laws()
        allowed = set(task.available_actions.keys())

        # Step 1 & 2: Try to solve purely by retrieving & composing existing KB laws!
        plan = self._plan_with_kb(task.initial_state, task.goal_predicate, allowed)
        if plan is not None:
            # Verify plan execution on the real task environment
            cur = dict(task.initial_state)
            ok = True
            for act, _ in plan:
                pre, eff = task.available_actions[act]
                if all(cur.get(k) == v for k, v in pre.items()):
                    cur.update(eff)
                else:
                    ok = False
                    break
            if ok and cur.get(task.goal_predicate, False):
                return CurriculumTaskMetrics(
                    task_index=task_index,
                    task_id=task.task_id,
                    kb_laws_before=kb_before,
                    reused_laws_count=len(plan),
                    new_laws_learned=0,
                    repeated_explorations=0,
                    total_probes=0,
                    adaptation_cpu_ms=(time.process_time() - t0_cpu) * 1000.0,
                    solved=True,
                )

        # Step 3: Identify ONLY missing actions not yet covered in KB & probe them cleanly
        cur_state = dict(task.initial_state)
        new_learned = 0
        repeated_exp = 0
        total_probes = 0
        reused_count = 0

        # Expand reachable states using known laws first, then probe unknown actions
        for _round in range(6):
            plan = self._plan_with_kb(task.initial_state, task.goal_predicate, allowed)
            if plan is not None:
                reused_count = max(0, len(plan) - new_learned)
                return CurriculumTaskMetrics(
                    task_index=task_index,
                    task_id=task.task_id,
                    kb_laws_before=kb_before,
                    reused_laws_count=reused_count,
                    new_laws_learned=new_learned,
                    repeated_explorations=repeated_exp,
                    total_probes=total_probes,
                    adaptation_cpu_ms=(time.process_time() - t0_cpu) * 1000.0,
                    solved=True,
                )

            # Advance cur_state as far as known applicable laws allow
            progressed_known = True
            while progressed_known:
                progressed_known = False
                for act in sorted(allowed):
                    for law in self.store.select_applicable(act, cur_state):
                        if any(cur_state.get(k) != v for k, v in law.effects.items()):
                            cur_state.update(law.effects)
                            reused_count += 1
                            progressed_known = True

            # Probe ONLY actions without an already-applicable verified law at cur_state
            learned_this_round = False
            for act in sorted(allowed):
                if self.store.select_applicable(act, cur_state):
                    continue  # Already known and applicable -> skip repeated exploration!
                pre, eff = task.available_actions[act]
                total_probes += 1
                sig = (act, tuple(sorted(eff.items())))
                if sig in self.known_effects_seen:
                    repeated_exp += 1
                if all(cur_state.get(k) == v for k, v in pre.items()):
                    # Discovered a new verified causal law!
                    law = ContextualCausalLaw(
                        law_id=f"curr_{task.task_id}_{act}",
                        action=act,
                        necessary_conditions=dict(pre),
                        sufficient_alternatives=[],
                        excluded_spurious_vars=[],
                        effects=dict(eff),
                        context_tag=task.task_id,
                        verified_successes=1,
                    )
                    self.store.register_law(law)
                    self.known_effects_seen.add(sig)
                    new_learned += 1
                    cur_state.update(eff)
                    learned_this_round = True
                    break
            if not learned_this_round:
                break

        plan = self._plan_with_kb(task.initial_state, task.goal_predicate, allowed)
        solved = plan is not None
        return CurriculumTaskMetrics(
            task_index=task_index,
            task_id=task.task_id,
            kb_laws_before=kb_before,
            reused_laws_count=reused_count,
            new_laws_learned=new_learned,
            repeated_explorations=repeated_exp,
            total_probes=total_probes,
            adaptation_cpu_ms=(time.process_time() - t0_cpu) * 1000.0,
            solved=solved,
        )
