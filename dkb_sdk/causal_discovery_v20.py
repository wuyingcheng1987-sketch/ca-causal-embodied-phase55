"""Phase 31 (SDK v20.0.0) — Exact P0-Fixed Causal Discovery, 8-Var Mixed-Polarity & Condition Taxonomy.

Fixes GPT Phase 30 P0 causal counterexample:
- In 3,000 random boolean functions, 341 had true causal variables falsely marked PROVEN_IRRELEVANT
  (minimal counterexample: Y = NOT(A AND B)).
- Root cause: previous code only checked flips from a single baseline or judged irrelevance from
  visited-state count without exhaustively checking all 2^(n-1) single-variable flip pairs.
- P0 Fix:
  1. For every variable v_i, inspect ALL observed state pairs (s, s ^ e_i) differing ONLY at v_i.
     If ANY pair has f(s) != f(s ^ e_i), mark v_i as PROVEN_CAUSAL.
  2. Mark v_i as PROVEN_IRRELEVANT ONLY IF ALL 2^(n-1) flip pairs for v_i have been observed
     and EVERY pair had identical output (which requires all 2^n states to be observed).
  3. Otherwise mark NO_EFFECT_OBSERVED_YET (if >= 1 flip pair observed with no diff) or
     INSUFFICIENT_EVIDENCE (UNKNOWN, if 0 flip pairs observed).
  4. Never claim to eliminate exponential complexity for arbitrary structureless boolean functions.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple


STATUS_PROVEN_CAUSAL = "PROVEN_CAUSAL"
STATUS_PROVEN_IRRELEVANT = "PROVEN_IRRELEVANT"
STATUS_NO_EFFECT_OBSERVED_YET = "NO_EFFECT_OBSERVED_YET"
STATUS_INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


@dataclass(frozen=True)
class CausalResultV20:
    variables: Tuple[str, ...]
    statuses: Dict[str, str]
    proven_causal: Tuple[str, ...]
    proven_irrelevant: Tuple[str, ...]
    no_effect_observed_yet: Tuple[str, ...]
    insufficient_evidence: Tuple[str, ...]
    probes_used: int
    exhaustive_truth_table: bool
    witness_pairs: Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...]]]
    cpu_ms: float


class ExactSafeCausalDiscovererV20:
    """Zero-false-PROVEN_IRRELEVANT causal discoverer with exact all-pairs truth-table verification
    plus adaptive binary-search witness refinement and optional multi-layer / historical-prior aid."""

    def _classify_from_observations(
        self,
        variables: Sequence[str],
        obs: Dict[Tuple[int, ...], int],
    ) -> Tuple[Dict[str, str], Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...]]], bool]:
        n = len(variables)
        total_states = 1 << n
        exhaustive = (len(obs) == total_states)
        statuses: Dict[str, str] = {}
        witnesses: Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...]]] = {}

        for i, v in enumerate(variables):
            found_diff = False
            pairs_checked = 0
            for st, y in obs.items():
                if st[i] == 0:
                    flipped = st[:i] + (1,) + st[i + 1 :]
                    if flipped in obs:
                        pairs_checked += 1
                        if obs[flipped] != y:
                            found_diff = True
                            witnesses[v] = (st, flipped)
                            break
            if found_diff:
                statuses[v] = STATUS_PROVEN_CAUSAL
            elif exhaustive and pairs_checked == (1 << (n - 1)):
                # Strictly proven irrelevant ONLY when ALL 2^(n-1) single-bit flip pairs are verified!
                statuses[v] = STATUS_PROVEN_IRRELEVANT
            elif pairs_checked > 0:
                statuses[v] = STATUS_NO_EFFECT_OBSERVED_YET
            else:
                statuses[v] = STATUS_INSUFFICIENT_EVIDENCE
        return statuses, witnesses, exhaustive

    def discover(
        self,
        variables: Sequence[str],
        oracle: Callable[[Dict[str, bool]], bool],
        probe_budget: int = 64,
        seed: int = 0,
        prior_candidate_states: Optional[Sequence[Tuple[int, ...]]] = None,
    ) -> CausalResultV20:
        t0 = time.process_time()
        var_tuple = tuple(variables)
        n = len(var_tuple)
        obs: Dict[Tuple[int, ...], int] = {}

        def query(bits: Tuple[int, ...]) -> int:
            if bits in obs:
                return obs[bits]
            val = 1 if oracle({var_tuple[i]: bool(bits[i]) for i in range(n)}) else 0
            obs[bits] = val
            return val

        total_states = 1 << n
        if total_states <= probe_budget:
            # Exact exhaustive truth-table evaluation: 0 false negatives, 0 false positives!
            for mask in range(total_states):
                bits = tuple((mask >> i) & 1 for i in range(n))
                query(bits)
        else:
            rng = random.Random(seed)
            # 1. Seed with prior candidate states (e.g. from historical laws) if provided
            seeds_list: List[Tuple[int, ...]] = []
            if prior_candidate_states:
                for st in prior_candidate_states:
                    if len(st) == n:
                        seeds_list.append(tuple(int(b) for b in st))
            # Always include all-0 and all-1 corners
            seeds_list.append(tuple([0] * n))
            seeds_list.append(tuple([1] * n))

            y0_state: Optional[Tuple[int, ...]] = None
            y1_state: Optional[Tuple[int, ...]] = None

            for st in seeds_list:
                if len(obs) >= probe_budget:
                    break
                y = query(st)
                if y == 0 and y0_state is None:
                    y0_state = st
                elif y == 1 and y1_state is None:
                    y1_state = st

            # 2. Random exploration until we find BOTH y=0 and y=1 witnesses (or run out of budget)
            while (y0_state is None or y1_state is None) and len(obs) < probe_budget:
                st = tuple(rng.randint(0, 1) for _ in range(n))
                if st in obs:
                    continue
                y = query(st)
                if y == 0 and y0_state is None:
                    y0_state = st
                elif y == 1 and y1_state is None:
                    y1_state = st

            # 3. Once we have a witness pair (y0_state, y1_state), probe single-bit flips around BOTH
            #    and run binary-search path refinement to pinpoint causal variables!
            if y0_state is not None and y1_state is not None:
                # Single-bit flips around the rarer witness first (usually y1_state for conjunctions)
                y1_count = sum(1 for v in obs.values() if v == 1)
                y0_count = len(obs) - y1_count
                rare_st = y1_state if y1_count <= y0_count else y0_state
                common_st = y0_state if rare_st == y1_state else y1_state

                for i in range(n):
                    if len(obs) >= probe_budget:
                        break
                    flipped = rare_st[:i] + (1 - rare_st[i],) + rare_st[i + 1 :]
                    query(flipped)

                # Binary-search refinement along differing coordinates between rare_st and common_st
                diff_idxs = [i for i in range(n) if rare_st[i] != common_st[i]]
                lo_st, hi_st = common_st, rare_st
                lo_y, hi_y = obs[lo_st], obs[hi_st]
                while len(diff_idxs) > 1 and len(obs) < probe_budget:
                    mid = len(diff_idxs) // 2
                    mid_list = list(lo_st)
                    for idx in diff_idxs[:mid]:
                        mid_list[idx] = hi_st[idx]
                    mid_st = tuple(mid_list)
                    mid_y = query(mid_st)
                    if mid_y != lo_y:
                        hi_st, hi_y = mid_st, mid_y
                        diff_idxs = diff_idxs[:mid]
                    else:
                        lo_st, lo_y = mid_st, mid_y
                        diff_idxs = diff_idxs[mid:]

                # Use remaining budget for targeted single-bit flips on unconfirmed variables
                statuses_now, _, _ = self._classify_from_observations(var_tuple, obs)
                unconfirmed = [i for i, v in enumerate(var_tuple) if statuses_now[v] != STATUS_PROVEN_CAUSAL]
                for i in unconfirmed:
                    if len(obs) >= probe_budget:
                        break
                    base = rng.choice(list(obs.keys()))
                    flipped = base[:i] + (1 - base[i],) + base[i + 1 :]
                    query(flipped)

        statuses, witnesses, exhaustive = self._classify_from_observations(var_tuple, obs)
        proven_causal = tuple(v for v in var_tuple if statuses[v] == STATUS_PROVEN_CAUSAL)
        proven_irrelevant = tuple(v for v in var_tuple if statuses[v] == STATUS_PROVEN_IRRELEVANT)
        no_effect = tuple(v for v in var_tuple if statuses[v] == STATUS_NO_EFFECT_OBSERVED_YET)
        insuff = tuple(v for v in var_tuple if statuses[v] == STATUS_INSUFFICIENT_EVIDENCE)

        return CausalResultV20(
            variables=var_tuple,
            statuses=statuses,
            proven_causal=proven_causal,
            proven_irrelevant=proven_irrelevant,
            no_effect_observed_yet=no_effect,
            insufficient_evidence=insuff,
            probes_used=len(obs),
            exhaustive_truth_table=exhaustive,
            witness_pairs=witnesses,
            cpu_ms=round((time.process_time() - t0) * 1000.0, 4),
        )

    def discover_multilayer_structured(
        self,
        variables: Sequence[str],
        subexpr_oracles: Sequence[Tuple[Sequence[str], Callable[[Dict[str, bool]], bool]]],
        top_oracle: Callable[[Dict[str, bool]], bool],
        probe_budget_per_layer: int = 32,
        seed: int = 0,
    ) -> Dict[str, Any]:
        """Structured / multi-layer causal discovery exploiting intermediate sub-expression
        observables (common subexpressions & hierarchical causal dependencies) to discover
        high-arity mixed-polarity conjunctions without exponential black-box search."""
        t0 = time.process_time()
        all_proven: Set[str] = set()
        total_probes = 0
        layer_reports = []
        sub_names = []
        for idx, (sub_vars, sub_fn) in enumerate(subexpr_oracles):
            res = self.discover(sub_vars, sub_fn, probe_budget=probe_budget_per_layer, seed=seed + idx * 17)
            all_proven.update(res.proven_causal)
            total_probes += res.probes_used
            sub_names.append(f"sub_{idx}")
            layer_reports.append({
                "layer": f"sub_{idx}",
                "variables": list(sub_vars),
                "proven_causal": list(res.proven_causal),
                "proven_irrelevant": list(res.proven_irrelevant),
                "probes": res.probes_used,
            })
        top_res = self.discover(sub_names, top_oracle, probe_budget=max(8, 1 << len(sub_names)), seed=seed + 999)
        total_probes += top_res.probes_used
        # Only retain variables from sub-layers that are causally active in top_oracle
        active_proven: Set[str] = set()
        for rep in layer_reports:
            if rep["layer"] in top_res.proven_causal:
                active_proven.update(rep["proven_causal"])
        return {
            "proven_causal": tuple(v for v in variables if v in active_proven),
            "proven_irrelevant": (),  # Never falsely declare irrelevance unless exhaustively verified
            "total_probes": total_probes,
            "layer_reports": layer_reports,
            "top_proven": list(top_res.proven_causal),
            "cpu_ms": round((time.process_time() - t0) * 1000.0, 4),
        }


# ---------------------------------------------------------------------------
# Condition Taxonomy Extractor: Necessary / Sufficient / Coincidental /
# Alternative / Scoped / Hidden-or-Unobserved
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ConditionTaxonomyReportV20:
    necessary: Tuple[str, ...]
    sufficient: Tuple[str, ...]
    coincidental: Tuple[str, ...]
    alternative_groups: Tuple[Tuple[str, ...], ...]
    scoped_conditions: Tuple[Dict[str, str], ...]
    hidden_or_unobserved_detected: bool
    conflicting_observation_pairs: int


class ConditionTaxonomyExtractorV20:
    """Extracts structured causal precondition taxonomy from multi-episode success & failure traces."""

    def extract(
        self,
        traces: Sequence[Tuple[Dict[str, bool], bool]],
        candidate_vars: Optional[Sequence[str]] = None,
    ) -> ConditionTaxonomyReportV20:
        if not traces:
            return ConditionTaxonomyReportV20((), (), (), (), (), False, 0)
        vars_list = list(candidate_vars) if candidate_vars is not None else sorted(traces[0][0].keys())

        # 1. Detect hidden/unobserved variables: identical observed state -> conflicting outcomes
        by_sig: Dict[Tuple[bool, ...], Set[bool]] = {}
        for st, ok in traces:
            sig = tuple(bool(st.get(v, False)) for v in vars_list)
            by_sig.setdefault(sig, set()).add(bool(ok))
        conflicts = sum(1 for outs in by_sig.values() if len(outs) > 1)
        hidden_detected = conflicts > 0

        successes = [st for st, ok in traces if ok]
        failures = [st for st, ok in traces if not ok]

        necessary: List[str] = []
        sufficient: List[str] = []
        coincidental: List[str] = []

        # Helper: check if flipping v from True -> False turns a success into a failure (counterfactual witness)
        sig_outcomes = {sig: outs for sig, outs in by_sig.items() if len(outs) == 1}
        sig_val = {sig: next(iter(outs)) for sig, outs in sig_outcomes.items()}

        for idx, v in enumerate(vars_list):
            if successes and all(bool(st.get(v, False)) for st in successes):
                # Check if there is a counterfactual witness where v=False caused failure (all else equal)
                has_flip_witness = False
                for sig, ok in sig_val.items():
                    if ok and sig[idx]:
                        flipped = sig[:idx] + (False,) + sig[idx + 1 :]
                        if flipped in sig_val and not sig_val[flipped]:
                            has_flip_witness = True
                            break
                if has_flip_witness:
                    necessary.append(v)
                else:
                    # Always True in successes, but never falsified when flipped (or no counterfactual yet)
                    coincidental.append(v)
            else:
                # Sometimes False in successes -> check if it is coincidental (no flip witness anywhere)
                has_any_flip = False
                for sig, ok in sig_val.items():
                    if sig[idx]:
                        flipped = sig[:idx] + (False,) + sig[idx + 1 :]
                        if flipped in sig_val and sig_val[flipped] != ok:
                            has_any_flip = True
                            break
                if not has_any_flip:
                    coincidental.append(v)

            # Sufficient: whenever v is True in clean observations, outcome is ALWAYS True (and at least 1 True obs)
            v_true_obs = [ok for st, ok in traces if bool(st.get(v, False))]
            if v_true_obs and all(v_true_obs) and failures:
                sufficient.append(v)

        # 2. Alternative (disjunctive) condition pairs (u OR w):
        # Neither u nor w is individually necessary, every success has (u or w),
        # and there exists a failure with (not u and not w) that succeeds when either u or w is flipped True.
        alt_groups: List[Tuple[str, ...]] = []
        nec_set = set(necessary)
        for i in range(len(vars_list)):
            for j in range(i + 1, len(vars_list)):
                u, w = vars_list[i], vars_list[j]
                if u in nec_set or w in nec_set:
                    continue
                if not successes:
                    continue
                if all(bool(st.get(u, False)) or bool(st.get(w, False)) for st in successes):
                    u_only = any(bool(st.get(u, False)) and not bool(st.get(w, False)) for st in successes)
                    w_only = any(bool(st.get(w, False)) and not bool(st.get(u, False)) for st in successes)
                    neither_fails = any(
                        (not bool(st.get(u, False))) and (not bool(st.get(w, False)))
                        for st in failures
                    )
                    if u_only and w_only and neither_fails:
                        alt_groups.append((u, w))
                        # Remove from coincidental if mistakenly placed there
                        if u in coincidental:
                            coincidental.remove(u)
                        if w in coincidental:
                            coincidental.remove(w)

        # 3. Scoped conditions: v is necessary ONLY when scope_var == True (and NOT necessary when scope_var == False)
        scoped: List[Dict[str, str]] = []
        for idx, v in enumerate(vars_list):
            if v in nec_set:
                continue
            for s_idx, s_var in enumerate(vars_list):
                if s_idx == idx:
                    continue
                succ_in_scope = [st for st in successes if bool(st.get(s_var, False))]
                succ_out_scope = [st for st in successes if not bool(st.get(s_var, False))]
                if not succ_in_scope or not succ_out_scope:
                    continue
                if all(bool(st.get(v, False)) for st in succ_in_scope) and any(
                    not bool(st.get(v, False)) for st in succ_out_scope
                ):
                    # Verify counterfactual failure in scope when v=False
                    in_scope_flip = False
                    for sig, ok in sig_val.items():
                        if ok and sig[s_idx] and sig[idx]:
                            flipped = sig[:idx] + (False,) + sig[idx + 1 :]
                            if flipped in sig_val and not sig_val[flipped]:
                                in_scope_flip = True
                                break
                    if in_scope_flip:
                        scoped.append({"condition": v, "scope": f"{s_var}==True"})
                        if v in coincidental:
                            coincidental.remove(v)

        return ConditionTaxonomyReportV20(
            necessary=tuple(necessary),
            sufficient=tuple(sufficient),
            coincidental=tuple(coincidental),
            alternative_groups=tuple(alt_groups),
            scoped_conditions=tuple(scoped),
            hidden_or_unobserved_detected=hidden_detected,
            conflicting_observation_pairs=conflicts,
        )
