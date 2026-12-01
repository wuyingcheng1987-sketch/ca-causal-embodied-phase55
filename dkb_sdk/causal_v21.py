"""Phase 32 (SDK v21.0.0) — Global-Verified Hierarchical Causal Discovery & Evidence-Scoped Condition Taxonomy.

Fixes GPT Phase 31 causal counterexamples:
1. Hierarchical path cancellation & unreachable intermediate states:
   - Counterexample: B = A, C = A, Y = B XOR C (identically 0).
   - Previous layer-by-layer discoverer treated B and C as independent inputs to Y and
     falsely concluded A is globally causal for Y!
   - Fix (`GlobalVerifiedHierarchicalDiscovererV21`):
     * Separates `LOCAL_CAUSAL_ONLY` (variable affects an intermediate node) from
       `GLOBAL_PROVEN_CAUSAL` (verified end-to-end flip on Y(x) through the real coupled system!).
     * Detects `PATH_CANCELLATION_DETECTED` and unreachable intermediate combinations.
     * Explicitly tags every run with `structure_source = "STRUCTURE_PROVIDED"` vs `"STRUCTURE_DISCOVERED"`.
2. Evidence-scoped condition classification (`EvidenceScopedConditionExtractorV21`):
   - Counterexample: Y = A OR B under partial observations (missing A=0, B=1) falsely labeled A
     as globally both necessary and sufficient.
   - Fix: Every condition classification carries an explicit `evidence_scope`:
     `OBSERVED_SAMPLE_ONLY` | `LOCAL_CAUSAL_WITNESS` | `STATISTICAL_HYPOTHESIS` |
     `FULL_STATE_SPACE_PROOF` | `INSUFFICIENT_EVIDENCE`.
     A condition is NEVER labeled `FULL_STATE_SPACE_PROOF` unless all 2^n states were observed!
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from dkb_sdk.causal_discovery_v20 import (
    ExactSafeCausalDiscovererV20,
    STATUS_INSUFFICIENT_EVIDENCE,
    STATUS_NO_EFFECT_OBSERVED_YET,
    STATUS_PROVEN_CAUSAL,
    STATUS_PROVEN_IRRELEVANT,
)

SCOPE_OBSERVED_SAMPLE_ONLY = "OBSERVED_SAMPLE_ONLY"
SCOPE_LOCAL_CAUSAL_WITNESS = "LOCAL_CAUSAL_WITNESS"
SCOPE_STATISTICAL_HYPOTHESIS = "STATISTICAL_HYPOTHESIS"
SCOPE_FULL_STATE_SPACE_PROOF = "FULL_STATE_SPACE_PROOF"
SCOPE_INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"

STRUCTURE_PROVIDED = "STRUCTURE_PROVIDED"
STRUCTURE_DISCOVERED = "STRUCTURE_DISCOVERED"


@dataclass(frozen=True)
class HierarchicalCausalReportV21:
    structure_source: str
    variables: Tuple[str, ...]
    local_causal_vars: Tuple[str, ...]
    global_proven_causal: Tuple[str, ...]
    global_proven_irrelevant: Tuple[str, ...]
    global_unverified: Tuple[str, ...]
    path_cancellation_vars: Tuple[str, ...]
    unreachable_intermediate_states: int
    total_probes: int
    cpu_ms: float


class GlobalVerifiedHierarchicalDiscovererV21:
    """Hierarchical causal discoverer that ALWAYS verifies global end-to-end causal effect
    on the coupled system Y(x), preventing path-cancellation and unreachable-state false positives."""

    def __init__(self) -> None:
        self._base = ExactSafeCausalDiscovererV20()

    def discover_with_global_verification(
        self,
        variables: Sequence[str],
        intermediate_fns: Dict[str, Callable[[Dict[str, bool]], bool]],
        top_fn: Callable[[Dict[str, bool]], bool],
        structure_source: str = STRUCTURE_PROVIDED,
        probe_budget: int = 64,
        seed: int = 0,
    ) -> HierarchicalCausalReportV21:
        t0 = time.process_time()
        var_tuple = tuple(variables)
        inter_names = tuple(intermediate_fns.keys())

        # 1. Local layer sensitivity: which inputs locally affect at least one intermediate node?
        local_causal: Set[str] = set()
        probes_used = 0
        sub_budget = max(8, probe_budget // (len(inter_names) + 2))
        for iname, ifn in intermediate_fns.items():
            res_i = self._base.discover(var_tuple, ifn, probe_budget=sub_budget, seed=seed)
            local_causal.update(res_i.proven_causal)
            probes_used += res_i.probes_used

        # 2. Check reachability of intermediate states on observed/exhaustive input states
        reachable_inter: Set[Tuple[bool, ...]] = set()
        n = len(var_tuple)
        sample_count = min(1 << n, max(16, sub_budget))
        for mask in range(sample_count):
            st = {var_tuple[i]: bool((mask >> i) & 1) for i in range(n)}
            reachable_inter.add(tuple(bool(intermediate_fns[nm](st)) for nm in inter_names))
        total_inter_combos = 1 << len(inter_names)
        unreachable_count = max(0, total_inter_combos - len(reachable_inter))

        # 3. MANDATORY global end-to-end verification on coupled oracle Y(x) = top_fn(inter(x))!
        def global_oracle(st: Dict[str, bool]) -> bool:
            inter_st = {nm: bool(intermediate_fns[nm](st)) for nm in inter_names}
            return bool(top_fn(inter_st))

        rem_budget = max(1 << n if (1 << n) <= probe_budget else probe_budget // 2, 16)
        global_res = self._base.discover(var_tuple, global_oracle, probe_budget=rem_budget, seed=seed + 99)
        probes_used += global_res.probes_used

        # Variables that were locally causal on intermediate nodes, yet PROVEN IRRELEVANT globally -> PATH CANCELLATION!
        path_cancelled = tuple(
            v for v in var_tuple
            if (v in local_causal) and (v in global_res.proven_irrelevant)
        )
        unverified = tuple(
            v for v in var_tuple
            if v not in global_res.proven_causal and v not in global_res.proven_irrelevant
        )

        return HierarchicalCausalReportV21(
            structure_source=structure_source,
            variables=var_tuple,
            local_causal_vars=tuple(v for v in var_tuple if v in local_causal),
            global_proven_causal=global_res.proven_causal,
            global_proven_irrelevant=global_res.proven_irrelevant,
            global_unverified=unverified,
            path_cancellation_vars=path_cancelled,
            unreachable_intermediate_states=unreachable_count,
            total_probes=probes_used,
            cpu_ms=round((time.process_time() - t0) * 1000.0, 4),
        )


@dataclass(frozen=True)
class ScopedConditionClaimV21:
    variable: str
    relation: str          # NECESSARY | SUFFICIENT | COINCIDENTAL | ALTERNATIVE | SCOPED
    evidence_scope: str    # FULL_STATE_SPACE_PROOF | LOCAL_CAUSAL_WITNESS | OBSERVED_SAMPLE_ONLY | INSUFFICIENT_EVIDENCE
    observed_states: int
    total_state_space: int
    details: str = ""


@dataclass(frozen=True)
class EvidenceScopedTaxonomyV21:
    claims: Tuple[ScopedConditionClaimV21, ...]
    observed_unique_states: int
    total_state_space: int
    exhaustive_space_covered: bool
    hidden_or_unobserved_detected: bool


class EvidenceScopedConditionExtractorV21:
    """Classifies conditions with explicit evidence boundaries so partial observations
    (e.g. Y = A OR B missing (A=0, B=1)) are NEVER over-claimed as global proofs."""

    def extract(
        self,
        traces: Sequence[Tuple[Dict[str, bool], bool]],
        candidate_vars: Optional[Sequence[str]] = None,
    ) -> EvidenceScopedTaxonomyV21:
        if not traces:
            return EvidenceScopedTaxonomyV21((), 0, 0, False, False)
        vars_list = list(candidate_vars) if candidate_vars is not None else sorted(traces[0][0].keys())
        n = len(vars_list)
        total_space = 1 << n

        by_sig: Dict[Tuple[bool, ...], Set[bool]] = {}
        for st, ok in traces:
            sig = tuple(bool(st.get(v, False)) for v in vars_list)
            by_sig.setdefault(sig, set()).add(bool(ok))

        conflicts = sum(1 for outs in by_sig.values() if len(outs) > 1)
        hidden_detected = conflicts > 0
        obs_unique = len(by_sig)
        exhaustive = (obs_unique == total_space) and (not hidden_detected)

        clean_val = {sig: next(iter(outs)) for sig, outs in by_sig.items() if len(outs) == 1}
        successes = [st for st, ok in traces if ok]
        failures = [st for st, ok in traces if not ok]

        claims: List[ScopedConditionClaimV21] = []
        for idx, v in enumerate(vars_list):
            # Check for counterfactual flip witness (s with v=True -> True, s with v=False -> False)
            has_nec_witness = False
            for sig, ok in clean_val.items():
                if ok and sig[idx]:
                    flipped = sig[:idx] + (False,) + sig[idx + 1 :]
                    if flipped in clean_val and not clean_val[flipped]:
                        has_nec_witness = True
                        break

            # Necessary check
            if successes and all(bool(st.get(v, False)) for st in successes):
                if exhaustive and has_nec_witness:
                    scope = SCOPE_FULL_STATE_SPACE_PROOF
                elif has_nec_witness:
                    # Observed in sample + local flip witness, NOT full state-space proof!
                    scope = SCOPE_OBSERVED_SAMPLE_ONLY
                else:
                    scope = SCOPE_INSUFFICIENT_EVIDENCE
                claims.append(ScopedConditionClaimV21(
                    variable=v, relation="NECESSARY", evidence_scope=scope,
                    observed_states=obs_unique, total_state_space=total_space,
                    details="holds_in_observed_successes" + ("_with_local_flip" if has_nec_witness else "_no_flip_witness"),
                ))

            # Sufficient check
            v_true_obs = [ok for st, ok in traces if bool(st.get(v, False))]
            if v_true_obs and all(v_true_obs) and failures:
                scope = SCOPE_FULL_STATE_SPACE_PROOF if exhaustive else SCOPE_OBSERVED_SAMPLE_ONLY
                claims.append(ScopedConditionClaimV21(
                    variable=v, relation="SUFFICIENT", evidence_scope=scope,
                    observed_states=obs_unique, total_state_space=total_space,
                    details="all_observed_v_true_succeeded",
                ))

            # Coincidental check (never flips outcome on any observed pair, and sometimes False in successes)
            if successes and any(not bool(st.get(v, False)) for st in successes):
                any_flip = False
                for sig, ok in clean_val.items():
                    if sig[idx]:
                        flipped = sig[:idx] + (False,) + sig[idx + 1 :]
                        if flipped in clean_val and clean_val[flipped] != ok:
                            any_flip = True
                            break
                if not any_flip:
                    scope = SCOPE_FULL_STATE_SPACE_PROOF if exhaustive else SCOPE_OBSERVED_SAMPLE_ONLY
                    claims.append(ScopedConditionClaimV21(
                        variable=v, relation="COINCIDENTAL", evidence_scope=scope,
                        observed_states=obs_unique, total_state_space=total_space,
                        details="no_flip_difference_observed",
                    ))

        return EvidenceScopedTaxonomyV21(
            claims=tuple(claims),
            observed_unique_states=obs_unique,
            total_state_space=total_space,
            exhaustive_space_covered=exhaustive,
            hidden_or_unobserved_detected=hidden_detected,
        )
