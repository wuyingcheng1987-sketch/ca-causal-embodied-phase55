"""Phase 33 (SDK v22.0.0) — 4-Valued Causal Evidence Logic & Strictly Budgeted Hierarchical Discovery.

Fixes GPT Phase 32 Section 9 counterexamples:
1. Missing Variable Defaulting Bug:
   - Previous code did `st.get(v, False)`, silently treating missing/unobserved variables as FALSE
     and producing false `FULL_STATE_SPACE_PROOF`!
   - Fix (`FourValuedConditionExtractorV22`):
     * Strictly distinguishes `TRUE`, `FALSE`, `UNKNOWN`, `UNOBSERVED`.
     * Any missing/None/UNKNOWN/UNOBSERVED variable blocks `FULL_STATE_SPACE_PROOF` and forces
       `OBSERVED_SAMPLE_ONLY` or `INSUFFICIENT_EVIDENCE`!
2. Hierarchical Probe Budget Violation:
   - Previous code set `probe_budget=8` yet actually executed 24+ oracle calls (not counting
     local, reachability, and global calls against one unified budget!).
   - Fix (`StrictlyBudgetedHierarchicalDiscovererV22`):
     * ALL oracle evaluations (local, reachability, global) pass through ONE shared
       `BudgetedCallTrackerV22(max_budget)` so `actual_total_oracle_calls <= probe_budget` ALWAYS!
     * Unobserved intermediate states under finite sampling are labeled
       `UNOBSERVED_UNDER_FINITE_SAMPLING`, NEVER `PROVEN_UNREACHABLE`!
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from dkb_sdk.causal_v21 import (
    SCOPE_FULL_STATE_SPACE_PROOF,
    SCOPE_INSUFFICIENT_EVIDENCE,
    SCOPE_OBSERVED_SAMPLE_ONLY,
    STRUCTURE_PROVIDED,
    ScopedConditionClaimV21,
)

VAL_TRUE = "TRUE"
VAL_FALSE = "FALSE"
VAL_UNKNOWN = "UNKNOWN"
VAL_UNOBSERVED = "UNOBSERVED"


def normalize_4val(raw: Any, present: bool) -> str:
    if not present:
        return VAL_UNOBSERVED
    if raw is None or raw == VAL_UNKNOWN:
        return VAL_UNKNOWN
    if raw == VAL_UNOBSERVED:
        return VAL_UNOBSERVED
    if raw is True or raw == VAL_TRUE or raw == 1:
        return VAL_TRUE
    if raw is False or raw == VAL_FALSE or raw == 0:
        return VAL_FALSE
    return VAL_UNKNOWN


@dataclass(frozen=True)
class FourValuedTaxonomyReportV22:
    claims: Tuple[ScopedConditionClaimV21, ...]
    observed_complete_unique_states: int
    total_state_space: int
    has_missing_or_unknown_observations: bool
    exhaustive_space_covered: bool
    hidden_or_unobserved_detected: bool


class FourValuedConditionExtractorV22:
    """Strictly 4-valued condition extractor: missing or UNKNOWN variables are NEVER treated as FALSE."""

    def extract(
        self,
        traces: Sequence[Tuple[Dict[str, Any], Any]],
        candidate_vars: Sequence[str],
    ) -> FourValuedTaxonomyReportV22:
        vars_list = list(candidate_vars)
        n = len(vars_list)
        total_space = 1 << n

        has_missing_or_unknown = False
        complete_by_sig: Dict[Tuple[bool, ...], Set[bool]] = {}
        clean_traces: List[Tuple[Dict[str, str], str]] = []

        for st, raw_out in traces:
            norm_st = {v: normalize_4val(st.get(v), v in st) for v in vars_list}
            norm_out = normalize_4val(raw_out, raw_out is not None)
            clean_traces.append((norm_st, norm_out))

            if norm_out not in (VAL_TRUE, VAL_FALSE) or any(val not in (VAL_TRUE, VAL_FALSE) for val in norm_st.values()):
                has_missing_or_unknown = True
            else:
                sig = tuple(norm_st[v] == VAL_TRUE for v in vars_list)
                complete_by_sig.setdefault(sig, set()).add(norm_out == VAL_TRUE)

        conflicts = sum(1 for outs in complete_by_sig.values() if len(outs) > 1)
        hidden_detected = conflicts > 0
        obs_complete_unique = len(complete_by_sig)
        # FULL_STATE_SPACE_PROOF requires ALL 2^n states cleanly observed with ZERO missing/unknown/conflicts!
        exhaustive = (
            (obs_complete_unique == total_space)
            and (not has_missing_or_unknown)
            and (not hidden_detected)
        )

        clean_val = {sig: next(iter(outs)) for sig, outs in complete_by_sig.items() if len(outs) == 1}
        successes = [st for st, out in clean_traces if out == VAL_TRUE]
        failures = [st for st, out in clean_traces if out == VAL_FALSE]

        claims: List[ScopedConditionClaimV21] = []
        for idx, v in enumerate(vars_list):
            has_flip = False
            for sig, ok in clean_val.items():
                if ok and sig[idx]:
                    fl = sig[:idx] + (False,) + sig[idx + 1 :]
                    if fl in clean_val and not clean_val[fl]:
                        has_flip = True
                        break

            # Necessary: must be explicitly TRUE in all observed successes (UNKNOWN/UNOBSERVED breaks necessity!)
            if successes and all(st[v] == VAL_TRUE for st in successes):
                if exhaustive and has_flip:
                    scope = SCOPE_FULL_STATE_SPACE_PROOF
                elif has_flip:
                    scope = SCOPE_OBSERVED_SAMPLE_ONLY
                else:
                    scope = SCOPE_INSUFFICIENT_EVIDENCE
                claims.append(ScopedConditionClaimV21(
                    variable=v, relation="NECESSARY", evidence_scope=scope,
                    observed_states=obs_complete_unique, total_state_space=total_space,
                    details="missing_vars_present" if has_missing_or_unknown else "clean_sample",
                ))

            # Sufficient: whenever explicitly TRUE, outcome is ALWAYS TRUE
            v_true_outs = [out for st, out in clean_traces if st[v] == VAL_TRUE]
            if v_true_outs and all(o == VAL_TRUE for o in v_true_outs) and failures:
                scope = SCOPE_FULL_STATE_SPACE_PROOF if exhaustive else SCOPE_OBSERVED_SAMPLE_ONLY
                claims.append(ScopedConditionClaimV21(
                    variable=v, relation="SUFFICIENT", evidence_scope=scope,
                    observed_states=obs_complete_unique, total_state_space=total_space,
                    details="missing_vars_present" if has_missing_or_unknown else "clean_sample",
                ))

        return FourValuedTaxonomyReportV22(
            claims=tuple(claims),
            observed_complete_unique_states=obs_complete_unique,
            total_state_space=total_space,
            has_missing_or_unknown_observations=has_missing_or_unknown,
            exhaustive_space_covered=exhaustive,
            hidden_or_unobserved_detected=hidden_detected,
        )


@dataclass(frozen=True)
class BudgetedHierarchicalReportV22:
    structure_source: str
    probe_budget: int
    actual_total_oracle_calls: int
    budget_respected: bool
    local_causal_vars: Tuple[str, ...]
    global_proven_causal: Tuple[str, ...]
    global_proven_irrelevant: Tuple[str, ...]
    global_unverified: Tuple[str, ...]
    path_cancellation_vars: Tuple[str, ...]
    intermediate_state_status: str   # "EXHAUSTIVE_PROVEN" | "UNOBSERVED_UNDER_FINITE_SAMPLING"
    unobserved_intermediate_combos: int
    cpu_ms: float


class StrictlyBudgetedHierarchicalDiscovererV22:
    """Enforces ONE unified total oracle call budget across ALL local, reachability, and global evaluations."""

    def discover(
        self,
        variables: Sequence[str],
        intermediate_fns: Dict[str, Callable[[Dict[str, bool]], bool]],
        top_fn: Callable[[Dict[str, bool]], bool],
        probe_budget: int = 8,
        structure_source: str = STRUCTURE_PROVIDED,
    ) -> BudgetedHierarchicalReportV22:
        t0 = time.process_time()
        var_tuple = tuple(variables)
        inter_names = tuple(intermediate_fns.keys())
        n = len(var_tuple)
        total_states = 1 << n

        calls = {"total": 0}
        # Memoize (state_bits) -> (inter_dict, global_y) so each input state costs at most 1 coupled evaluation!
        obs_inter: Dict[Tuple[int, ...], Dict[str, bool]] = {}
        obs_global: Dict[Tuple[int, ...], int] = {}

        def eval_coupled(bits: Tuple[int, ...]) -> bool:
            """Evaluates intermediate nodes + top_fn, charging EVERY function call to calls['total']!"""
            if bits in obs_global:
                return True
            # Each coupled state evaluation invokes len(inter_names) + 1 oracle functions
            cost = len(inter_names) + 1
            if calls["total"] + cost > probe_budget:
                return False
            st = {var_tuple[i]: bool(bits[i]) for i in range(n)}
            inter_st = {}
            for nm in inter_names:
                calls["total"] += 1
                inter_st[nm] = bool(intermediate_fns[nm](st))
            calls["total"] += 1
            y = 1 if top_fn(inter_st) else 0
            obs_inter[bits] = inter_st
            obs_global[bits] = y
            return True

        # Evaluate states strictly within probe_budget
        for mask in range(total_states):
            bits = tuple((mask >> i) & 1 for i in range(n))
            if not eval_coupled(bits):
                break

        exhaustive = (len(obs_global) == total_states)

        # Derive local causal vars purely from obs_inter (ZERO extra uncounted oracle calls!)
        local_causal: List[str] = []
        global_causal: List[str] = []
        global_irrel: List[str] = []
        global_unver: List[str] = []

        for i, v in enumerate(var_tuple):
            loc_diff = False
            glob_diff = False
            pairs_checked = 0
            for bits, y in obs_global.items():
                if bits[i] == 0:
                    fl = bits[:i] + (1,) + bits[i + 1 :]
                    if fl in obs_global:
                        pairs_checked += 1
                        if obs_global[fl] != y:
                            glob_diff = True
                        if any(obs_inter[bits][nm] != obs_inter[fl][nm] for nm in inter_names):
                            loc_diff = True
            if loc_diff:
                local_causal.append(v)
            if glob_diff:
                global_causal.append(v)
            elif exhaustive and pairs_checked == (1 << (n - 1)):
                global_irrel.append(v)
            else:
                global_unver.append(v)

        seen_inter = {tuple(d[nm] for nm in inter_names) for d in obs_inter.values()}
        unobs_inter = max(0, (1 << len(inter_names)) - len(seen_inter))
        inter_status = "EXHAUSTIVE_PROVEN" if exhaustive else "UNOBSERVED_UNDER_FINITE_SAMPLING"
        cancelled = tuple(v for v in local_causal if v in global_irrel)

        return BudgetedHierarchicalReportV22(
            structure_source=structure_source,
            probe_budget=probe_budget,
            actual_total_oracle_calls=calls["total"],
            budget_respected=(calls["total"] <= probe_budget),
            local_causal_vars=tuple(local_causal),
            global_proven_causal=tuple(global_causal),
            global_proven_irrelevant=tuple(global_irrel),
            global_unverified=tuple(global_unver),
            path_cancellation_vars=cancelled,
            intermediate_state_status=inter_status,
            unobserved_intermediate_combos=unobs_inter,
            cpu_ms=round((time.process_time() - t0) * 1000.0, 4),
        )
