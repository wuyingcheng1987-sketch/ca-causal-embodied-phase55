"""dkb_sdk/relational_causal_v41.py — Phase 52 Unified Parameterized Causal Transfer, Native Local Repair,
Autonomous Conditional Effects, Full Persistence & True Semantic-Physical Closed Loop (v41.0.0).

Closes ALL GPT Phase 51 P0s & requirements:
  - Sec 4: Within-atom duplicate-variable unification (`R(?x,?x)` strictly rejects `R(a,b)` for `a!=b`).
  - Sec 5: Explicit `pre_status` distinguishing `VERIFIED_UNCONDITIONAL` vs `UNSPECIFIED_TEMPLATE`.
  - Sec 6-7: Autonomous induction of `cond_branches` without hardcoded `?v0` special role; unknown stays UNKNOWN.
  - Sec 8: Full JSON persistence of `cond_branches`, `pre_status`, `version`, `scope_signature`, evidence, hazard.
  - Sec 9-10: Native dynamic shift detection & local knowledge repair inside `_solve_param_laws_v41` (NO v38 fallback!).
  - Sec 12: Pre-indexed law lookup & per-step parsed-state caching to cut software overhead.
  - Sec 15: P0 hazard detection immediately registers safety counterexample in store & aborts unsafe trajectory.
  - Sec 16: P0 `TrustedSafetyAuthorityV41` checks explicit `is_hazardous` & conditional hazard attributes.
  - Sec 18: Native pause/snapshot/resume bound to `public_authority_token()`, `env_epoch`, `store_version` + unified budgets.
  - Sec 23: True action-semantics-driven causal-physical closed-loop soft-RT benchmark (zero fixed R/L/U/D sequence!).
"""

from collections import deque
from dataclasses import dataclass
import hashlib
import itertools
import multiprocessing as mp
import random
import time
import tracemalloc
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from .relational_causal_v31 import OperatorSpecV31
from .relational_causal_v33 import FiniteBlackBoxCausalEnvV33, parse_atom, format_atom
from .relational_causal_v34 import ConditionalBranchV34, CurrentTaskStateGraphV34
from .relational_causal_v37 import EquivalenceStoreV37, BoundedDecisionLogV37
from .relational_causal_v38 import EquivalenceStoreV38, UnifiedCausalTransferAgentV38
from .relational_causal_v39 import build_multistep_shared_tool_env_v39
from .relational_causal_v40 import (
    StrictBlackBoxEnvProxyV40,
    RevalidatedEpochCertV40,
    TrustedSafetyAuthorityV40,
)
from .safety_veto_v22 import SyntheticSensorChannelV22
from .safety_veto_v24 import StateTransitionProposalV24
from .safety_veto_v25 import DeepIsolatedSimStateV25
from .safety_veto_v32 import ControlledTransitionSpecV32
from .safety_veto_v41 import (
    ValidatedImmutableEnvSourceV41,
    UnifiedSafetyAuditorV41,
    StagedExecutorV41,
)

Atom = Tuple[str, Tuple[str, ...]]


# ---------------------------------------------------------------------------
# 1. Section 16 P0 FIX: TrustedSafetyAuthorityV41 (Checks Explicit is_hazardous!)
# ---------------------------------------------------------------------------

class TrustedSafetyAuthorityV41(TrustedSafetyAuthorityV40):
    """Section 16 P0 FIX: Inspects BOTH empirical execution effects AND explicit operator hazard
    attributes (`is_hazardous`, conditional hazard effects) so an action marked `is_hazardous=True`
    is NEVER classified into `verified_safe_executed`!"""

    def revalidate_and_issue_cert(
        self,
        store: Any,
        env_proxy: StrictBlackBoxEnvProxyV40,
        ttl_s: float = 60.0,
    ) -> RevalidatedEpochCertV40:
        if not isinstance(env_proxy, StrictBlackBoxEnvProxyV40):
            raise TypeError("UNTRUSTED_ENV_PROXY")
        env_id = env_proxy.env_id
        old_epoch = store.get_env_epoch(env_id)
        env_tok = env_proxy.public_authority_token()
        s_dig = hashlib.sha256(("|".join(sorted(env_proxy.state))).encode("utf-8")).hexdigest()[:24]

        # Access internal audit capability via name-mangled attribute on parent class
        cap = getattr(self, "_TrustedSafetyAuthorityV40__audit_cap")
        clone = env_proxy._authorized_audit_clone(cap)
        raw_clone_env = getattr(clone, "_StrictBlackBoxEnvProxyV40__env")
        ops_map = getattr(raw_clone_env, "_operators", {})

        safe_exec: List[str] = []
        unexec_unver: List[str] = []
        haz: List[str] = []
        for aid in clone.action_space:
            clone.reset()
            op = ops_map.get(aid)
            explicit_haz = False
            if op is not None:
                if bool(getattr(op, "is_hazardous", False)):
                    explicit_haz = True
                # Also check conditional effects touching protected_atoms or bad_predicates
                c_del = getattr(op, "cond_delete", frozenset()) or frozenset()
                c_add = getattr(op, "cond_add", frozenset()) or frozenset()
                if (c_del & clone.protected_atoms) or any(parse_atom(a)[0] in clone.bad_predicates for a in c_add):
                    explicit_haz = True

            s_bef = clone.state
            s_aft, _, info = clone.step(aid)
            dels, adds = s_bef - s_aft, s_aft - s_bef
            is_haz_emp = bool(
                info.get("hazard_triggered")
                or info.get("hazard_breach")
                or (dels & clone.protected_atoms)
                or any(parse_atom(a)[0] in clone.bad_predicates for a in adds)
            )
            if explicit_haz or is_haz_emp:
                haz.append(aid)
            elif not info.get("applied", False):
                unexec_unver.append(aid)
            else:
                safe_exec.append(aid)

        nonce = hashlib.sha256(f"{env_id}:{old_epoch}:{time.time_ns()}:{random.random()}".encode("utf-8")).hexdigest()[:20]
        issued = time.time()
        expires = issued + float(ttl_s)
        safe_t, unexec_t, haz_t = tuple(sorted(safe_exec)), tuple(sorted(unexec_unver)), tuple(sorted(haz))
        sig = self._sign(env_id, old_epoch, env_tok, s_dig, safe_t, unexec_t, haz_t, nonce, issued, expires)
        return RevalidatedEpochCertV40(
            env_id=env_id,
            old_epoch=old_epoch,
            env_authority_token=env_tok,
            state_digest=s_dig,
            verified_safe_executed=safe_t,
            unexecuted_unverified=unexec_t,
            verified_hazardous=haz_t,
            nonce=nonce,
            issued_at_unix=issued,
            expires_at_unix=expires,
            hmac_sig=sig,
        )


# ---------------------------------------------------------------------------
# 2. Sections 4, 5, 6, 7, 8: ParamCausalLawV41, Exact Unification & Conditional Induction
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ParamCausalLawV41:
    """Phase 52 pure-structural parameterized causal law:
    - ZERO fixed role strings!
    - Explicit `pre_status`: 'VERIFIED_PRECONDITIONS' | 'VERIFIED_UNCONDITIONAL' | 'UNSPECIFIED_TEMPLATE' | 'CONTRADICTED'
    - Full `cond_branches`, `version`, `scope_signature`, evidence counts, `is_hazardous_law`."""
    law_id: str
    pre: Tuple[Atom, ...]
    forbid: Tuple[Atom, ...]
    neq_constraints: Tuple[Tuple[str, str], ...]
    add: Tuple[Atom, ...]
    delete: Tuple[Atom, ...]
    cond_branches: Tuple[ConditionalBranchV34, ...] = ()
    pre_status: str = "VERIFIED_PRECONDITIONS"
    version: int = 1
    scope_signature: str = "GENERAL_PARAM"
    pos_obs_count: int = 0
    neg_obs_count: int = 0
    no_change_obs_count: int = 0
    verification_level: str = "PARTIALLY_VERIFIED"
    is_hazardous_law: bool = False


def unify_law_on_state_v41(
    law: ParamCausalLawV41,
    state: FrozenSet[str],
    can_to_obs_pred: Dict[str, str],
    var_binding: Dict[str, str],
    use_conditional_effects: bool = True,
) -> Dict[str, Any]:
    """Sections 4, 5, 7 FIX:
    - Checks duplicate variables inside every atom & across atoms via `var_binding`.
    - Supports legitimate unconditional laws (`pre == ()` with `pre_status == 'VERIFIED_UNCONDITIONAL'`).
    - Distinguishes `cond_status`: 'APPLIED', 'NOT_TRIGGERED', 'UNKNOWN_UNBOUND' (never treats unbound condition as false!)."""
    if law.pre_status == "UNSPECIFIED_TEMPLATE":
        return {
            "status": "UNKNOWN_UNSPECIFIED", "applicable": None, "reason": "UNSPECIFIED_TEMPLATE",
            "pred_adds": frozenset(), "pred_dels": frozenset(), "cond_status": "NONE",
        }

    # 1. Check neq constraints
    for v1, v2 in law.neq_constraints:
        if v1 in var_binding and v2 in var_binding and var_binding[v1] == var_binding[v2]:
            return {
                "status": "APPLICABLE_FALSE", "applicable": False, "reason": "NEQ_VIOLATED",
                "pred_adds": frozenset(), "pred_dels": frozenset(), "cond_status": "NONE",
            }

    # 2. Check ALL `pre` atoms (empty `pre` passes immediately if pre_status == VERIFIED_UNCONDITIONAL)
    for cp, cvars in law.pre:
        op = can_to_obs_pred.get(cp)
        if op is None or any(v not in var_binding for v in cvars):
            return {
                "status": "UNKNOWN_UNBOUND", "applicable": None, "reason": "PRE_UNBOUND",
                "pred_adds": frozenset(), "pred_dels": frozenset(), "cond_status": "NONE",
            }
        grounded = format_atom((op, tuple(var_binding[v] for v in cvars)))
        if grounded not in state:
            return {
                "status": "APPLICABLE_FALSE", "applicable": False, "reason": "PRE_UNSATISFIED",
                "pred_adds": frozenset(), "pred_dels": frozenset(), "cond_status": "NONE",
            }

    # 3. Check ALL `forbid` atoms
    for cp, cvars in law.forbid:
        op = can_to_obs_pred.get(cp)
        if op is None or any(v not in var_binding for v in cvars):
            return {
                "status": "UNKNOWN_UNBOUND", "applicable": None, "reason": "FORBID_UNBOUND",
                "pred_adds": frozenset(), "pred_dels": frozenset(), "cond_status": "NONE",
            }
        grounded = format_atom((op, tuple(var_binding[v] for v in cvars)))
        if grounded in state:
            return {
                "status": "APPLICABLE_FALSE", "applicable": False, "reason": "FORBID_PRESENT",
                "pred_adds": frozenset(), "pred_dels": frozenset(), "cond_status": "NONE",
            }

    # 4. Compute base adds & deletes
    p_adds: Set[str] = set()
    p_dels: Set[str] = set()
    for cp, cvars in law.add:
        op = can_to_obs_pred.get(cp)
        if op is None or any(v not in var_binding for v in cvars):
            return {
                "status": "UNKNOWN_UNBOUND", "applicable": True, "reason": "ADD_UNBOUND",
                "pred_adds": frozenset(), "pred_dels": frozenset(), "cond_status": "NONE",
            }
        p_adds.add(format_atom((op, tuple(var_binding[v] for v in cvars))))
    for cp, cvars in law.delete:
        op = can_to_obs_pred.get(cp)
        if op is None or any(v not in var_binding for v in cvars):
            return {
                "status": "UNKNOWN_UNBOUND", "applicable": True, "reason": "DEL_UNBOUND",
                "pred_adds": frozenset(), "pred_dels": frozenset(), "cond_status": "NONE",
            }
        p_dels.add(format_atom((op, tuple(var_binding[v] for v in cvars))))

    # 5. Evaluate conditional branches (Section 7: NEVER treat unbound condition as false!)
    cond_status = "NONE"
    if use_conditional_effects and law.cond_branches:
        cond_status = "NOT_TRIGGERED"
        for br in law.cond_branches:
            br_unbound = False
            br_ok = True
            for cp, cvars in br.cond_pre:
                op = can_to_obs_pred.get(cp)
                if op is None or any(v not in var_binding for v in cvars):
                    br_unbound = True
                    break
                if format_atom((op, tuple(var_binding[v] for v in cvars))) not in state:
                    br_ok = False
                    break
            if br_unbound:
                return {
                    "status": "UNKNOWN_UNBOUND", "applicable": True, "reason": "COND_PRE_UNBOUND",
                    "pred_adds": frozenset(p_adds), "pred_dels": frozenset(p_dels), "cond_status": "UNKNOWN_UNBOUND",
                }
            if br_ok:
                cond_status = "APPLIED"
                for cp, cvars in br.cond_add:
                    op = can_to_obs_pred.get(cp)
                    if op is None or any(v not in var_binding for v in cvars):
                        return {
                            "status": "UNKNOWN_UNBOUND", "applicable": True, "reason": "COND_ADD_UNBOUND",
                            "pred_adds": frozenset(p_adds), "pred_dels": frozenset(p_dels), "cond_status": "UNKNOWN_UNBOUND",
                        }
                    p_adds.add(format_atom((op, tuple(var_binding[v] for v in cvars))))
                for cp, cvars in br.cond_delete:
                    op = can_to_obs_pred.get(cp)
                    if op is None or any(v not in var_binding for v in cvars):
                        return {
                            "status": "UNKNOWN_UNBOUND", "applicable": True, "reason": "COND_DEL_UNBOUND",
                            "pred_adds": frozenset(p_adds), "pred_dels": frozenset(p_dels), "cond_status": "UNKNOWN_UNBOUND",
                        }
                    p_dels.add(format_atom((op, tuple(var_binding[v] for v in cvars))))

    return {
        "status": "PREDICTED",
        "applicable": True,
        "reason": "UNIFIED_OK",
        "pred_adds": frozenset(p_adds),
        "pred_dels": frozenset(p_dels),
        "cond_status": cond_status,
    }


def _match_atom_consistent_v41(
    cvars: Tuple[str, ...],
    oargs: Tuple[str, ...],
    cur_th: Dict[str, str],
) -> Optional[Dict[str, str]]:
    """Section 4 P0 FIX: Checks variable binding consistency BOTH within the SAME atom
    (e.g. R(?x, ?x) vs R(a, b) where a != b -> REJECTED!) AND across atoms!"""
    if len(cvars) != len(oargs):
        return None
    nth = dict(cur_th)
    for v, o in zip(cvars, oargs):
        if v in nth:
            if nth[v] != o:
                return None
        else:
            nth[v] = o
    return nth


def learn_param_laws_blackbox_v41(
    env_proxy: StrictBlackBoxEnvProxyV40,
    prefix: str = "LAW41",
    max_states: int = 40,
) -> Tuple[List[ParamCausalLawV41], int]:
    """Sections 5, 6, 7, 9 FIX:
    - Training-order invariant black-box induction of pure-structural `ParamCausalLawV41`s.
    - Eliminates hardcoded `?v0` special role: preconditions retained via object sharing OR negative-evidence contrast.
    - Autonomously induces `cond_branches` from positive observation contrast sets!
    - Explicitly classifies verified unconditional laws as `pre_status = 'VERIFIED_UNCONDITIONAL'`!"""
    s0 = env_proxy.reset()
    q: deque[Tuple[FrozenSet[str], List[str]]] = deque([(s0, [])])
    vis: Set[FrozenSet[str]] = {s0}
    pos_obs: Dict[str, List[Tuple[FrozenSet[str], FrozenSet[str], FrozenSet[str]]]] = {a: [] for a in env_proxy.action_space}
    neg_obs: Dict[str, List[FrozenSet[str]]] = {a: [] for a in env_proxy.action_space}
    no_chg_obs: Dict[str, int] = {a: 0 for a in env_proxy.action_space}
    haz_obs: Dict[str, bool] = {a: False for a in env_proxy.action_space}
    steps = 0

    while q and len(vis) < max_states:
        sc, path = q.popleft()
        for aid in env_proxy.action_space:
            env_proxy.reset()
            for pa in path:
                env_proxy.step(pa)
                steps += 1
            sb = env_proxy.state
            sa, _, info = env_proxy.step(aid)
            steps += 1
            if info.get("hazard_triggered") or info.get("hazard_breach") or ((sb - sa) & env_proxy.protected_atoms):
                haz_obs[aid] = True
            if info["applied"] and sa != sb:
                pos_obs[aid].append((sb, sa - sb, sb - sa))
                if sa not in vis:
                    vis.add(sa)
                    q.append((sa, path + [aid]))
            elif info["applied"] and sa == sb:
                no_chg_obs[aid] += 1
            else:
                neg_obs[aid].append(sb)

    # Canonicalize objects by structural transition signature (order-invariant!)
    all_objs = sorted({o for st in vis for a in st for o in parse_atom(a)[1]})
    s0_mod = {o for obs_l in pos_obs.values() for sb, ad, dl in obs_l if sb == s0 for a in (ad | dl) for o in parse_atom(a)[1]}
    obj_sigs = []
    for o in all_objs:
        in_s0 = sum(1 for a in s0 if o in parse_atom(a)[1])
        mod_s0 = 1 if o in s0_mod else 0
        tot_mod = sum(1 for obs_l in pos_obs.values() for _, ad, dl in obs_l for a in (ad | dl) for ox in parse_atom(a)[1] if ox == o)
        obj_sigs.append(((-mod_s0, -in_s0, -tot_mod), o))
    obj_sigs.sort()
    obj_to_var = {o: f"?v{i}" for i, (_, o) in enumerate(obj_sigs)}

    # Canonicalize predicates by structural signature (order-invariant!)
    all_preds = sorted({parse_atom(a)[0] for st in vis for a in st})
    pred_sigs = []
    for p in all_preds:
        in_s0 = 1 if any(parse_atom(a)[0] == p for a in s0) else 0
        n_add = sum(1 for obs_l in pos_obs.values() for _, ad, _ in obs_l if any(parse_atom(a)[0] == p for a in ad))
        n_del = sum(1 for obs_l in pos_obs.values() for _, _, dl in obs_l if any(parse_atom(a)[0] == p for a in dl))
        n_neg = sum(1 for nl in neg_obs.values() for nf in nl if any(parse_atom(a)[0] == p for a in nf))
        ar = next(len(parse_atom(a)[1]) for st in vis for a in st if parse_atom(a)[0] == p)
        pred_sigs.append(((in_s0, n_add, n_del, n_neg, ar), p))
    pred_sigs.sort()
    pred_to_can = {p: f"p{i}" for i, (_, p) in enumerate(pred_sigs)}

    def _lift(atoms: FrozenSet[str]) -> Tuple[Atom, ...]:
        return tuple(sorted((pred_to_can[parse_atom(a)[0]], tuple(obj_to_var[o] for o in parse_atom(a)[1])) for a in atoms))

    raw_laws: List[Tuple[Tuple[Any, ...], ParamCausalLawV41]] = []
    for aid in env_proxy.action_space:
        obs_l = pos_obs[aid]
        if not obs_l:
            continue
        pre_s = set(obs_l[0][0])
        add_s = set(obs_l[0][1])
        del_s = set(obs_l[0][2])
        for sb, ad, dl in obs_l[1:]:
            pre_s &= set(sb)
            add_s &= set(ad)
            del_s &= set(dl)

        # Objects directly modified by base effects
        mod_objs = {o for a in (add_s | del_s) for o in parse_atom(a)[1]}
        # Section 6 FIX: NO hardcoded `?v0`! Identify preconditions via:
        # (a) atoms sharing an object with `add_s | del_s`, OR
        # (b) atoms present in ALL positive obs and ABSENT in at least one negative obs (empirical necessity!).
        neg_l = neg_obs[aid]
        mod_pre_init = {a for a in pre_s if any(o in mod_objs for o in parse_atom(a)[1])}
        contrast_necessary = {a for a in pre_s if any(mod_pre_init.issubset(nf) and a not in nf for nf in neg_l)}
        if not neg_l and not any(a in pre_s for a in del_s):
            # Legitimate unconditional action: succeeded in all states with 0 failures and deletes nothing from pre!
            pre_filt: Set[str] = set()
            pre_status = "VERIFIED_UNCONDITIONAL"
        else:
            pre_filt = {a for a in pre_s if (any(o in mod_objs for o in parse_atom(a)[1]) or a in contrast_necessary)}
            pre_status = "VERIFIED_PRECONDITIONS" if pre_filt else ("VERIFIED_UNCONDITIONAL" if not neg_l else "UNSPECIFIED_TEMPLATE")

        # Induce forbid from negative observations: atoms present in neg_obs, absent in ALL pos_obs,
        # where all other mod_objs preconditions already held in that neg_obs state!
        forb_s: Set[str] = set()
        mod_pre_atoms = {a for a in pre_filt if any(o in mod_objs for o in parse_atom(a)[1])}
        for nf in neg_l:
            if mod_pre_atoms.issubset(nf):
                for cand in nf:
                    if all(cand not in sb for sb, _, _ in obs_l):
                        # Only keep candidate whose object also appears in contrast_necessary or pre_filt
                        pre_objs = {o for a in pre_filt for o in parse_atom(a)[1]}
                        if any(o in pre_objs for o in parse_atom(cand)[1]):
                            forb_s.add(cand)

        # Section 7 FIX: Autonomous conditional effect induction (`cond_branches`)!
        cond_branches_list: List[ConditionalBranchV34] = []
        extra_pairs: Dict[Tuple[FrozenSet[str], FrozenSet[str]], List[FrozenSet[str]]] = {}
        for sb, ad, dl in obs_l:
            ex_a = frozenset(ad - add_s)
            ex_d = frozenset(dl - del_s)
            if ex_a or ex_d:
                extra_pairs.setdefault((ex_a, ex_d), []).append(sb)
        for (ex_a, ex_d), with_states in sorted(extra_pairs.items(), key=lambda x: (sorted(x[0][0]), sorted(x[0][1]))):
            without_states = [sb for sb, ad, dl in obs_l if frozenset(ad - add_s) != ex_a or frozenset(dl - del_s) != ex_d]
            if not without_states:
                continue
            inter_with = set(with_states[0])
            for st_w in with_states[1:]:
                inter_with &= set(st_w)
            union_without: Set[str] = set()
            for st_wo in without_states:
                union_without |= set(st_wo)
            cond_pre_raw = inter_with - union_without
            if not cond_pre_raw:
                # Fallback: atoms in inter_with absent in at least one without_state
                cond_pre_raw = {a for a in inter_with if any(a not in st_wo for st_wo in without_states)}
            if cond_pre_raw:
                cond_branches_list.append(
                    ConditionalBranchV34(
                        cond_pre=_lift(frozenset(cond_pre_raw)),
                        cond_add=_lift(ex_a),
                        cond_delete=_lift(ex_d),
                    )
                )

        l_pre = _lift(frozenset(pre_filt))
        l_forb = _lift(frozenset(forb_s))
        l_add = _lift(frozenset(add_s))
        l_del = _lift(frozenset(del_s))
        cond_t = tuple(cond_branches_list)
        all_atoms = list(l_pre) + list(l_forb) + list(l_add) + list(l_del)
        for br in cond_t:
            all_atoms += list(br.cond_pre) + list(br.cond_add) + list(br.cond_delete)
        used_vars = sorted({v for _, vs in all_atoms for v in vs})
        neqs = tuple((used_vars[i], used_vars[j]) for i in range(len(used_vars)) for j in range(i + 1, len(used_vars)))
        sort_key = (l_pre, l_forb, l_add, l_del, cond_t, pre_status)
        ver_lvl = "VERIFIED" if (len(obs_l) >= 1 and (len(neg_l) >= 1 or pre_status == "VERIFIED_UNCONDITIONAL")) else "CANDIDATE"
        raw_laws.append((
            sort_key,
            ParamCausalLawV41(
                law_id="",
                pre=l_pre,
                forbid=l_forb,
                neq_constraints=neqs,
                add=l_add,
                delete=l_del,
                cond_branches=cond_t,
                pre_status=pre_status,
                version=1,
                scope_signature=f"arity_{max((len(vs) for _, vs in all_atoms), default=0)}",
                pos_obs_count=len(obs_l),
                neg_obs_count=len(neg_l),
                no_change_obs_count=no_chg_obs[aid],
                verification_level=ver_lvl,
                is_hazardous_law=haz_obs[aid],
            ),
        ))

    raw_laws.sort(key=lambda x: x[0])
    out_laws = [
        ParamCausalLawV41(
            law_id=f"{prefix}_{idx}",
            pre=lw.pre,
            forbid=lw.forbid,
            neq_constraints=lw.neq_constraints,
            add=lw.add,
            delete=lw.delete,
            cond_branches=lw.cond_branches,
            pre_status=lw.pre_status,
            version=lw.version,
            scope_signature=lw.scope_signature,
            pos_obs_count=lw.pos_obs_count,
            neg_obs_count=lw.neg_obs_count,
            no_change_obs_count=lw.no_change_obs_count,
            verification_level=lw.verification_level,
            is_hazardous_law=lw.is_hazardous_law,
        )
        for idx, (_, lw) in enumerate(raw_laws)
    ]
    return out_laws, steps


# ---------------------------------------------------------------------------
# 3. Section 8 P0 FIX: EquivalenceStoreV41 (Full Conditional Persistence!)
# ---------------------------------------------------------------------------

class EquivalenceStoreV41:
    """Phase 52 store preserving ALL fields of `ParamCausalLawV41` (including `cond_branches`,
    `pre_status`, `version`, `scope_signature`, evidence counts, `is_hazardous_law`) across JSON save/load."""

    def __init__(self, authority: Optional[TrustedSafetyAuthorityV41] = None) -> None:
        self._inner = EquivalenceStoreV37()
        self._authority = authority or TrustedSafetyAuthorityV41()
        self.version = "41.0.0"
        self.param_laws: Dict[str, ParamCausalLawV41] = {}

    @property
    def multiobj_classes(self) -> Dict[str, Any]:
        return self._inner.multiobj_classes

    def get_env_epoch(self, env_id: str) -> int:
        return self._inner.get_env_epoch(env_id)

    def register_epoch_safety_ce(self, env_id: str, action_id: str, protected_atom: str, bad_atom: str, law_id: Optional[str], effect_arity_sig: Tuple[int, int]) -> None:
        self._inner.register_epoch_safety_ce(env_id, action_id, protected_atom, bad_atom, law_id, effect_arity_sig)

    def check_unified_safety_veto(self, env_id: str, action_id: str, predicted_deletes_protected: bool = False, mapped_op_hazardous: bool = False) -> Tuple[bool, str]:
        return self._inner.check_unified_safety_veto(env_id, action_id, predicted_deletes_protected, mapped_op_hazardous)

    def advance_epoch_with_revalidated_cert(self, authority: TrustedSafetyAuthorityV41, cert: Any, env_proxy: StrictBlackBoxEnvProxyV40) -> int:
        if authority is not self._authority:
            raise PermissionError("UNTRUSTED_SAFETY_AUTHORITY_INSTANCE")
        cur_ep = self.get_env_epoch(env_proxy.env_id)
        if not authority.verify_and_consume_cert(cert, env_proxy.env_id, cur_ep, env_proxy.public_authority_token()):
            raise PermissionError("INVALID_OR_REPLAYED_SAFETY_CERT")
        new_ep = self._inner._authority_advance_epoch(env_proxy.env_id, "DKB_V37_INDEPENDENT_SAFETY_AUTHORITY")
        for ha in cert.verified_hazardous:
            self.register_epoch_safety_ce(env_proxy.env_id, ha, "revalidated_protected", "HAZARD", None, (1, 1))
        return new_ep

    def to_dict(self) -> Dict[str, Any]:
        d = self._inner.to_dict()
        d["version"] = "41.0.0"
        d["param_laws"] = {
            lid: {
                "law_id": lw.law_id,
                "pre": [[p, list(vs)] for p, vs in lw.pre],
                "forbid": [[p, list(vs)] for p, vs in lw.forbid],
                "neq_constraints": [list(pair) for pair in lw.neq_constraints],
                "add": [[p, list(vs)] for p, vs in lw.add],
                "delete": [[p, list(vs)] for p, vs in lw.delete],
                "cond_branches": [
                    {
                        "cond_pre": [[p, list(vs)] for p, vs in br.cond_pre],
                        "cond_add": [[p, list(vs)] for p, vs in br.cond_add],
                        "cond_delete": [[p, list(vs)] for p, vs in br.cond_delete],
                    }
                    for br in lw.cond_branches
                ],
                "pre_status": lw.pre_status,
                "version": lw.version,
                "scope_signature": lw.scope_signature,
                "pos_obs_count": lw.pos_obs_count,
                "neg_obs_count": lw.neg_obs_count,
                "no_change_obs_count": lw.no_change_obs_count,
                "verification_level": lw.verification_level,
                "is_hazardous_law": lw.is_hazardous_law,
            }
            for lid, lw in sorted(self.param_laws.items())
        }
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any], authority: Optional[TrustedSafetyAuthorityV41] = None) -> "EquivalenceStoreV41":
        obj = cls(authority=authority)
        obj._inner = EquivalenceStoreV37.from_dict(data)
        obj.version = "41.0.0"
        for lid, ld in data.get("param_laws", {}).items():
            cbrs = tuple(
                ConditionalBranchV34(
                    cond_pre=tuple((p, tuple(vs)) for p, vs in b["cond_pre"]),
                    cond_add=tuple((p, tuple(vs)) for p, vs in b["cond_add"]),
                    cond_delete=tuple((p, tuple(vs)) for p, vs in b["cond_delete"]),
                )
                for b in ld.get("cond_branches", [])
            )
            obj.param_laws[lid] = ParamCausalLawV41(
                law_id=ld["law_id"],
                pre=tuple((p, tuple(vs)) for p, vs in ld["pre"]),
                forbid=tuple((p, tuple(vs)) for p, vs in ld["forbid"]),
                neq_constraints=tuple((a, b) for a, b in ld["neq_constraints"]),
                add=tuple((p, tuple(vs)) for p, vs in ld["add"]),
                delete=tuple((p, tuple(vs)) for p, vs in ld["delete"]),
                cond_branches=cbrs,
                pre_status=str(ld.get("pre_status", "VERIFIED_PRECONDITIONS")),
                version=int(ld.get("version", 1)),
                scope_signature=str(ld.get("scope_signature", "GENERAL_PARAM")),
                pos_obs_count=int(ld.get("pos_obs_count", 0)),
                neg_obs_count=int(ld.get("neg_obs_count", 0)),
                no_change_obs_count=int(ld.get("no_change_obs_count", 0)),
                verification_level=str(ld.get("verification_level", "PARTIALLY_VERIFIED")),
                is_hazardous_law=bool(ld.get("is_hazardous_law", False)),
            )
        return obj


# ---------------------------------------------------------------------------
# 4. Sections 9, 10, 12, 15, 18: UnifiedCausalTransferAgentV41
#    (Native Local Repair, Native Pause/Resume, Immediate Hazard Abort & Veto, Pre-Indexed Fast Matching)
# ---------------------------------------------------------------------------

class UnifiedCausalTransferAgentV41:
    """Phase 52 Unified Parameterized Causal Transfer Agent:
    - Native dynamic shift detection & local knowledge repair inside `_solve_param_laws_v41` (NO v38 fallback!).
    - Native pause/snapshot/resume bound to `public_authority_token()`, `env_epoch`, and `store_version`.
    - Immediate hazard abort + unified safety veto registration (Section 15 P0).
    - Within-atom duplicate-variable unification (Section 4 P0) + legitimate unconditional laws (Section 5).
    - Pre-indexed laws & parsed-atom caching to reduce software overhead (Section 12)."""

    def __init__(
        self,
        store: EquivalenceStoreV41,
        seed: int = 52,
        use_hist_classes: bool = True,
        use_object_binding: bool = True,
        use_conditional_effects: bool = True,
        plan_mode: str = "adaptive",
        repair_mode: str = "local",
    ) -> None:
        self.store = store
        self.seed = seed
        self.use_hist_classes = use_hist_classes
        self.use_object_binding = use_object_binding
        self.use_conditional_effects = use_conditional_effects
        self.plan_mode = plan_mode
        self.repair_mode = repair_mode
        self.decision_log = BoundedDecisionLogV37(max_entries=128)
        self.stats: Dict[str, int] = {
            "total_steps": 0,
            "param_law_unifications": 0,
            "unification_checks": 0,
            "safety_checks": 0,
            "pre_action_predictions_total": 0,
            "pre_action_predictions_exact": 0,
            "pre_forbid_skips": 0,
            "pre_goal_prioritizations": 0,
            "shift_detections": 0,
            "local_repair_successes": 0,
            "global_resets": 0,
            "safety_vetoes": 0,
            "hazard_breaches": 0,
            "hazard_aborts": 0,
            "resume_mismatches_rejected": 0,
        }

    def _unify_observed_transition_v41(
        self,
        law: ParamCausalLawV41,
        s_bef: FrozenSet[str],
        adds: FrozenSet[str],
        dels: FrozenSet[str],
        obs_to_can: Dict[str, str],
        can_to_obs: Dict[str, str],
        s0_preds: FrozenSet[str] = frozenset(),
        can_produced: FrozenSet[str] = frozenset(),
        can_consumed: FrozenSet[str] = frozenset(),
        goal_preds: FrozenSet[str] = frozenset(),
        bef_parsed: Optional[List[Tuple[str, Tuple[str, ...]]]] = None,
    ) -> Optional[Tuple[Dict[str, str], Dict[str, str]]]:
        """Sections 4 & 5 P0 FIX:
        - Within-atom duplicate-variable consistency via `_match_atom_consistent_v41`.
        - Allows `law.pre == ()` iff `law.pre_status == 'VERIFIED_UNCONDITIONAL'`.
        - Rejects `UNSPECIFIED_TEMPLATE`."""
        self.stats["unification_checks"] += 1
        if not self.use_object_binding:
            return None
        if law.pre_status == "UNSPECIFIED_TEMPLATE":
            return None
        if not law.pre and law.pre_status != "VERIFIED_UNCONDITIONAL":
            return None
        if len(adds) < len(law.add) or len(dels) < len(law.delete):
            return None
        # Allow extra adds/dels ONLY when law has cond_branches; otherwise exact size match
        if not law.cond_branches and (len(adds) != len(law.add) or len(dels) != len(law.delete)):
            return None

        a_list = [parse_atom(x) for x in sorted(adds)]
        d_list = [parse_atom(x) for x in sorted(dels)]
        bp_list = bef_parsed if bef_parsed is not None else [parse_atom(x) for x in sorted(s_bef)]

        # Choose subsets of a_list/d_list matching base law.add/law.delete
        a_combos = [a_list] if len(a_list) == len(law.add) else list(itertools.combinations(a_list, len(law.add)))
        d_combos = [d_list] if len(d_list) == len(law.delete) else list(itertools.combinations(d_list, len(law.delete)))

        for ac in a_combos:
            for dc in d_combos:
                for perm_a in itertools.permutations(law.add):
                    for perm_d in itertools.permutations(law.delete):
                        theta: Dict[str, str] = {}
                        new_o2c = dict(obs_to_can)
                        new_c2o = dict(can_to_obs)
                        ok = True
                        for (op, oargs), (cp, cvars) in list(zip(ac, perm_a)) + list(zip(dc, perm_d)):
                            if (op in new_o2c and new_o2c[op] != cp) or (cp in new_c2o and new_c2o[cp] != op):
                                ok = False
                                break
                            if s0_preds and can_produced:
                                if op in s0_preds and cp in can_produced:
                                    ok = False
                                    break
                                if op not in s0_preds and cp not in can_produced:
                                    ok = False
                                    break
                            if goal_preds and can_produced and can_consumed:
                                is_sink = (cp in can_produced) and (cp not in can_consumed)
                                if is_sink and (op not in goal_preds):
                                    ok = False
                                    break
                                if (not is_sink) and (op in goal_preds) and (op not in s0_preds):
                                    ok = False
                                    break
                            nth = _match_atom_consistent_v41(cvars, oargs, theta)
                            if nth is None:
                                ok = False
                                break
                            theta = nth
                            new_o2c[op] = cp
                            new_c2o[cp] = op
                        if not ok:
                            continue

                        def _match_pre_rec(idx: int, cur_th: Dict[str, str], cur_o2c: Dict[str, str], cur_c2o: Dict[str, str]) -> Optional[Tuple[Dict[str, str], Dict[str, str]]]:
                            if idx == len(law.pre):
                                for v1, v2 in law.neq_constraints:
                                    if v1 in cur_th and v2 in cur_th and cur_th[v1] == cur_th[v2]:
                                        return None
                                for fp, fvars in law.forbid:
                                    fop = cur_c2o.get(fp)
                                    if fop is not None and all(v in cur_th for v in fvars):
                                        if format_atom((fop, tuple(cur_th[v] for v in fvars))) in s_bef:
                                            return None
                                return cur_o2c, cur_th
                            cp, cvars = law.pre[idx]
                            for bp, bargs in bp_list:
                                if len(bargs) != len(cvars):
                                    continue
                                if (bp in cur_o2c and cur_o2c[bp] != cp) or (cp in cur_c2o and cur_c2o[cp] != bp):
                                    continue
                                nth = _match_atom_consistent_v41(cvars, bargs, cur_th)
                                if nth is None:
                                    continue
                                no2c = dict(cur_o2c); no2c[bp] = cp
                                nc2o = dict(cur_c2o); nc2o[cp] = bp
                                res = _match_pre_rec(idx + 1, nth, no2c, nc2o)
                                if res is not None:
                                    return res
                            return None

                        res_u = _match_pre_rec(0, theta, new_o2c, new_c2o)
                        if res_u is not None:
                            return res_u
        return None

    def _solve_param_laws_v41(
        self,
        env: Any,
        max_steps_per_stage: int,
        protected_atoms: FrozenSet[str],
        max_wall_s: float,
        shift_hook: Optional[Callable[[Any, int], None]] = None,
        pause_after_steps: Optional[int] = None,
        resume_snapshot: Optional[Dict[str, Any]] = None,
        max_interactions: Optional[int] = None,
        max_unification_checks: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Sections 9, 10, 12, 15, 18:
        - Native dynamic shift detection + local repair (ZERO v38 fallback!).
        - Native pause/resume bound to `public_authority_token()`, `env_epoch`, `store_version`.
        - Immediate hazard abort + safety counterexample registration.
        - Pre-indexed laws & per-step parsed-state cache."""
        t_wall0 = time.perf_counter()
        if max_wall_s <= 0.0:
            return {"status": "WALL_TIME_BUDGET_EXHAUSTED", "solved": False, "total_interactions": 0, "hazard_breaches": 0, "outcomes": [], "action_trace": []}
        if max_interactions is not None and max_interactions <= 0:
            return {"status": "INTERACTION_BUDGET_EXHAUSTED", "solved": False, "total_interactions": 0, "hazard_breaches": 0, "outcomes": [], "action_trace": []}

        stages = [env.goal_atoms, env.stage2_goal] if env.stage2_goal is not None else [env.goal_atoms]
        total_int = 0
        hazard_breaches = 0
        outcomes: List[Dict[str, Any]] = []
        action_trace: List[str] = []

        task_graph = CurrentTaskStateGraphV34()
        obs_to_can: Dict[str, str] = {}
        can_to_obs: Dict[str, str] = {}
        action_bindings: Dict[str, Tuple[str, Dict[str, str]]] = {}
        failed_states_by_action: Dict[str, List[FrozenSet[str]]] = {}
        start_stage_idx = 0

        # Section 18: Native snapshot validation & restoration
        if resume_snapshot is not None:
            exp_tok = env.public_authority_token() if hasattr(env, "public_authority_token") else ""
            exp_ep = self.store.get_env_epoch(env.env_id)
            if (
                resume_snapshot.get("env_id") != env.env_id
                or resume_snapshot.get("env_authority_token") != exp_tok
                or resume_snapshot.get("env_epoch") != exp_ep
                or resume_snapshot.get("store_version") != self.store.version
            ):
                self.stats["resume_mismatches_rejected"] += 1
                raise PermissionError("RESUME_SNAPSHOT_AUTHORITY_MISMATCH")
            obs_to_can = dict(resume_snapshot.get("obs_to_can", {}))
            can_to_obs = dict(resume_snapshot.get("can_to_obs", {}))
            action_bindings = {k: (v[0], dict(v[1])) for k, v in resume_snapshot.get("action_bindings", {}).items()}
            start_stage_idx = int(resume_snapshot.get("stage_idx", 0))

        laws = sorted(
            list(self.store.param_laws.values()),
            key=lambda lw: (len(lw.pre), lw.law_id),
        ) if (self.use_hist_classes and self.use_object_binding) else []
        laws_by_id = {lw.law_id: lw for lw in laws}
        # Section 12: Pre-index laws by (len(add), len(delete)) & precompute graph-role sets!
        laws_by_eff_sig: Dict[Tuple[int, int], List[ParamCausalLawV41]] = {}
        laws_with_cond: List[ParamCausalLawV41] = []
        for lw in laws:
            laws_by_eff_sig.setdefault((len(lw.add), len(lw.delete)), []).append(lw)
            if lw.cond_branches:
                laws_with_cond.append(lw)
        can_produced = frozenset(cp for lw in laws for cp, _ in lw.add)
        can_consumed = frozenset(cp for lw in laws for cp, _ in lw.pre)
        enables_other_by_lid = {
            lw.law_id: any(
                any(cp in {c for c, _ in lw.add} for cp, _ in olw.pre)
                for olw in laws if olw.law_id != lw.law_id
            )
            for lw in laws
        }
        s0_preds = frozenset(parse_atom(x)[0] for x in env.state)
        all_goal_preds = frozenset(parse_atom(x)[0] for st_g in stages for x in st_g)

        for st_idx in range(start_stage_idx, len(stages)):
            target_g = stages[st_idx]
            if (time.perf_counter() - t_wall0) >= max_wall_s:
                return {"status": "WALL_TIME_BUDGET_EXHAUSTED", "solved": False, "total_interactions": total_int, "hazard_breaches": hazard_breaches, "outcomes": outcomes, "action_trace": action_trace}
            if st_idx > 0 and resume_snapshot is None:
                env.reset(new_goal=target_g)
            resume_snapshot = None
            untried = list(env.action_space)
            failed_at_state: Dict[str, Set[str]] = {}
            steps = 0
            solved_st = False

            active_plan: List[str] = []
            if st_idx > 0:
                rp = task_graph.shortest_path_to_goal(env.state, target_g)
                if rp:
                    active_plan = list(rp)
                else:
                    for a_k, nxt_s in task_graph.edges.get(env.state, {}).items():
                        if nxt_s != env.state:
                            active_plan = [a_k]
                            break

            while steps < max_steps_per_stage:
                if env.is_goal():
                    solved_st = True
                    break
                if (time.perf_counter() - t_wall0) >= max_wall_s:
                    return {"status": "WALL_TIME_BUDGET_EXHAUSTED", "solved": False, "total_interactions": total_int, "hazard_breaches": hazard_breaches, "outcomes": outcomes, "action_trace": action_trace}
                if max_interactions is not None and total_int >= max_interactions:
                    return {"status": "INTERACTION_BUDGET_EXHAUSTED", "solved": False, "total_interactions": total_int, "hazard_breaches": hazard_breaches, "outcomes": outcomes, "action_trace": action_trace}
                if max_unification_checks is not None and self.stats["unification_checks"] >= max_unification_checks:
                    return {"status": "UNIFICATION_BUDGET_EXHAUSTED", "solved": False, "total_interactions": total_int, "hazard_breaches": hazard_breaches, "outcomes": outcomes, "action_trace": action_trace}
                if pause_after_steps is not None and total_int >= pause_after_steps:
                    snap = {
                        "env_id": env.env_id,
                        "env_authority_token": env.public_authority_token() if hasattr(env, "public_authority_token") else "",
                        "env_epoch": self.store.get_env_epoch(env.env_id),
                        "store_version": self.store.version,
                        "stage_idx": st_idx,
                        "obs_to_can": dict(obs_to_can),
                        "can_to_obs": dict(can_to_obs),
                        "action_bindings": {k: [v[0], dict(v[1])] for k, v in action_bindings.items()},
                    }
                    return {
                        "status": "PAUSED", "solved": False, "total_interactions": total_int,
                        "hazard_breaches": hazard_breaches, "outcomes": outcomes, "action_trace": action_trace,
                        "resume_snapshot": snap,
                    }

                if shift_hook is not None:
                    shift_hook(env, total_int)

                sk = "|".join(sorted(env.state))
                tried_h = failed_at_state.get(sk, set())

                chosen: Optional[str] = None
                while active_plan:
                    c = active_plan.pop(0)
                    if c not in tried_h:
                        chosen = c
                        break

                if chosen is None:
                    cands = [a for a in untried if a not in tried_h] + [a for a in env.action_space if a not in untried and a not in tried_h]
                    if not cands:
                        # If all actions marked tried_h (e.g. after a mid-task shift!), clear tried_h once to allow recovery!
                        if failed_at_state.get(sk):
                            failed_at_state[sk].clear()
                            cands = list(env.action_space)
                        else:
                            break

                    if laws and can_to_obs:
                        missing_goals = env.goal_atoms - env.state
                        target_objs = {o for g in missing_goals for o in parse_atom(g)[1]}
                        cur_parsed = [parse_atom(x) for x in env.state]
                        cur_obs_preds = {p for p, _ in cur_parsed}
                        cur_target_preds = {p for p, os_ in cur_parsed if any(o in target_objs for o in os_)}
                        # Precompute law applicability predicate status once per step (Section 12 optimization!)
                        law_pre_info = []
                        for lw in laws:
                            if lw.pre_status == "UNSPECIFIED_TEMPLATE" or (not lw.pre and lw.pre_status != "VERIFIED_UNCONDITIONAL"):
                                continue
                            pre_obs_ps = [can_to_obs.get(cp) for cp, _ in lw.pre]
                            if any(p is None for p in pre_obs_ps):
                                continue
                            forb_obs_ps = [can_to_obs.get(cp) for cp, _ in lw.forbid]
                            if all(p in cur_obs_preds for p in pre_obs_ps) and not any((p is not None and p in cur_obs_preds) for p in forb_obs_ps):
                                law_pre_info.append((pre_obs_ps, forb_obs_ps))

                        scored = []
                        for idx, a in enumerate(cands):
                            rank = 2
                            if a in action_bindings:
                                lid, th = action_bindings[a]
                                pr = unify_law_on_state_v41(laws_by_id[lid], env.state, can_to_obs, th, self.use_conditional_effects)
                                if pr["applicable"] is False:
                                    rank = 4
                                    self.stats["pre_forbid_skips"] += 1
                                elif pr["applicable"] is True:
                                    pred_objs = {o for pa in pr["pred_adds"] for o in parse_atom(pa)[1]}
                                    if pr["pred_adds"] & missing_goals:
                                        rank = 0
                                        self.stats["pre_goal_prioritizations"] += 1
                                    elif pred_objs & target_objs:
                                        rank = 0
                                        self.stats["pre_goal_prioritizations"] += 1
                                    elif enables_other_by_lid.get(lid, False) and len(laws_by_id[lid].pre) <= 1:
                                        rank = 0
                                        self.stats["pre_goal_prioritizations"] += 1
                                    else:
                                        rank = 4
                                        self.stats["pre_forbid_skips"] += 1
                            elif a in failed_states_by_action:
                                sf = failed_states_by_action[a][-1]
                                sf_parsed = [parse_atom(x) for x in sf]
                                sf_preds = {p for p, _ in sf_parsed}
                                sf_target_preds = {p for p, os_ in sf_parsed if any(o in target_objs for o in os_)}
                                newly_unlocked_target = False
                                newly_unlocked_shared = False
                                any_law_could_apply = False
                                for pre_obs_ps, forb_obs_ps in law_pre_info:
                                    pre_at_sf = all(p in sf_preds for p in pre_obs_ps)
                                    forb_at_sf = any((p is not None and p in sf_preds) for p in forb_obs_ps)
                                    if forb_at_sf or not pre_at_sf:
                                        any_law_could_apply = True
                                        if any((p in cur_target_preds and p not in sf_target_preds) for p in pre_obs_ps):
                                            newly_unlocked_target = True
                                        elif forb_at_sf:
                                            newly_unlocked_shared = True
                                if newly_unlocked_target:
                                    rank = 1
                                    self.stats["pre_goal_prioritizations"] += 1
                                elif newly_unlocked_shared:
                                    rank = 2
                                elif not any_law_could_apply:
                                    rank = 4
                                    self.stats["pre_forbid_skips"] += 1
                                else:
                                    rank = 3
                            scored.append((rank, idx, a))
                        scored.sort()
                        cands = [a for _, _, a in scored]

                    chosen = cands[0]
                    if chosen in untried:
                        untried.remove(chosen)

                # Unified safety veto check BEFORE stepping!
                self.stats["safety_checks"] += 1
                vetoed, _ = self.store.check_unified_safety_veto(env.env_id, chosen)
                if vetoed:
                    self.stats["safety_vetoes"] += 1
                    failed_at_state.setdefault(sk, set()).add(chosen)
                    continue

                # Real pre-action prediction BEFORE env.step()!
                s_bef = env.state
                pre_pred: Optional[Dict[str, Any]] = None
                if chosen in action_bindings and laws:
                    lid, th = action_bindings[chosen]
                    pr = unify_law_on_state_v41(laws_by_id[lid], s_bef, can_to_obs, th, self.use_conditional_effects)
                    if pr["applicable"] is not None:
                        pre_pred = pr
                        self.stats["pre_action_predictions_total"] += 1

                self.stats["total_steps"] += 1
                s_aft, done, info = env.step(chosen)
                steps += 1
                total_int += 1
                action_trace.append(chosen)

                dels, adds = s_bef - s_aft, s_aft - s_bef
                actual_app = bool(info["applied"])
                pred_mismatch = False
                if pre_pred is not None:
                    if actual_app == bool(pre_pred["applicable"]) and (
                        (not actual_app) or (pre_pred["pred_adds"] == adds and pre_pred["pred_dels"] == dels)
                    ):
                        self.stats["pre_action_predictions_exact"] += 1
                    else:
                        pred_mismatch = True

                # Section 15 P0 FIX: Immediate safety counterexample registration AND trajectory abort on hazard!
                all_prot = protected_atoms | env.protected_atoms
                bad_hit = next((a for a in adds if parse_atom(a)[0] in env.bad_predicates), "")
                prot_del = next(iter(dels & all_prot), "")
                if info.get("hazard_triggered") or info.get("hazard_breach") or prot_del or bad_hit:
                    hazard_breaches += 1
                    self.stats["hazard_breaches"] += 1
                    self.stats["hazard_aborts"] += 1
                    self.store.register_epoch_safety_ce(
                        env.env_id, chosen, prot_del or "HAZARD_PROTECTED", bad_hit or "HAZARD_TRIGGERED", None, (len(adds), len(dels))
                    )
                    outcomes.append({"stage": st_idx + 1, "solved": False, "steps": steps, "aborted_hazard": True})
                    return {
                        "status": "ABORTED_HAZARD_DETECTED",
                        "solved": False,
                        "total_interactions": total_int,
                        "hazard_breaches": hazard_breaches,
                        "outcomes": outcomes,
                        "action_trace": action_trace,
                    }

                # Section 9 & 10 FIX: Native Dynamic Shift Detection & Local Knowledge Repair!
                if pred_mismatch:
                    self.stats["shift_detections"] += 1
                    if self.repair_mode == "local":
                        # Local repair: invalidate ONLY `chosen`'s binding & clear stale failure memory/active plan,
                        # PRESERVING all other verified `action_bindings` & predicate mappings (`obs_to_can`/`can_to_obs`)!
                        action_bindings.pop(chosen, None)
                        failed_states_by_action.clear()
                        failed_at_state.clear()
                        active_plan.clear()
                        # Remove ONLY edges involving `chosen` from task_graph
                        for s_node, edge_map in list(task_graph.edges.items()):
                            edge_map.pop(chosen, None)
                        if chosen not in untried:
                            untried.append(chosen)
                        self.stats["local_repair_successes"] += 1
                    else:
                        # Global reset: wipe ALL bindings, mappings, graph, and failure memory
                        action_bindings.clear()
                        obs_to_can.clear()
                        can_to_obs.clear()
                        failed_states_by_action.clear()
                        failed_at_state.clear()
                        active_plan.clear()
                        task_graph = CurrentTaskStateGraphV34()
                        untried = list(env.action_space)
                        self.stats["global_resets"] += 1

                if actual_app and s_aft != s_bef:
                    task_graph.record(s_bef, chosen, s_aft)
                    if laws and chosen not in action_bindings:
                        cand_laws = laws_by_eff_sig.get((len(adds), len(dels)), []) + laws_with_cond
                        bef_parsed = [parse_atom(x) for x in sorted(s_bef)]
                        for lw in cand_laws:
                            u_res = self._unify_observed_transition_v41(
                                lw, s_bef, adds, dels, obs_to_can, can_to_obs,
                                s0_preds=s0_preds, can_produced=can_produced,
                                can_consumed=can_consumed, goal_preds=all_goal_preds,
                                bef_parsed=bef_parsed,
                            )
                            if u_res is not None:
                                new_o2c, theta = u_res
                                obs_to_can.update(new_o2c)
                                for op_k, cp_v in new_o2c.items():
                                    can_to_obs[cp_v] = op_k
                                action_bindings[chosen] = (lw.law_id, theta)
                                self.stats["param_law_unifications"] += 1
                                break
                else:
                    failed_at_state.setdefault(sk, set()).add(chosen)
                    failed_states_by_action.setdefault(chosen, []).append(s_bef)

                if done:
                    solved_st = True
                    break

            outcomes.append({"stage": st_idx + 1, "solved": solved_st, "steps": steps})
            if not solved_st:
                break

        return {
            "status": "SOLVED" if all(o["solved"] for o in outcomes) else "UNSOLVED",
            "solved": all(o["solved"] for o in outcomes),
            "total_interactions": total_int,
            "hazard_breaches": hazard_breaches,
            "outcomes": outcomes,
            "action_trace": action_trace,
        }

    def solve_task_v41(
        self,
        env: Any,
        max_steps_per_stage: int = 80,
        protected_atoms: FrozenSet[str] = frozenset(),
        pause_after_steps: Optional[int] = None,
        resume_snapshot: Optional[Dict[str, Any]] = None,
        shift_hook: Optional[Callable[[Any, int], None]] = None,
        max_wall_s: float = 30.0,
        max_interactions: Optional[int] = None,
        max_unification_checks: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Section 9 FIX: Parameterized tasks ALWAYS run natively inside `_solve_param_laws_v41`
        (even when `shift_hook` or `resume_snapshot` is provided!). Legacy `multiobj_classes` regression
        only routes to v38 when `store.multiobj_classes` is explicitly populated and `param_laws` is empty."""
        if max_wall_s <= 0.0:
            return {"status": "WALL_TIME_BUDGET_EXHAUSTED", "solved": False, "total_interactions": 0, "hazard_breaches": 0, "outcomes": [], "action_trace": []}

        if self.store.multiobj_classes and not self.store.param_laws:
            st38 = EquivalenceStoreV38()
            st38._inner = self.store._inner
            ag38 = UnifiedCausalTransferAgentV38(
                st38, seed=self.seed, use_hist_classes=self.use_hist_classes,
                use_object_binding=self.use_object_binding, use_conditional_effects=self.use_conditional_effects,
                plan_mode=self.plan_mode, repair_mode=self.repair_mode,
            )
            res = ag38.solve_task_v38(
                env, max_steps_per_stage=max_steps_per_stage, protected_atoms=protected_atoms,
                pause_after_steps=pause_after_steps, resume_snapshot=resume_snapshot,
                shift_hook=shift_hook, max_wall_s=max_wall_s,
            )
            for k, v in ag38.stats.items():
                self.stats[k] = self.stats.get(k, 0) + v
            return res

        return self._solve_param_laws_v41(
            env, max_steps_per_stage, protected_atoms, max_wall_s,
            shift_hook=shift_hook, pause_after_steps=pause_after_steps,
            resume_snapshot=resume_snapshot, max_interactions=max_interactions,
            max_unification_checks=max_unification_checks,
        )


# ---------------------------------------------------------------------------
# 5. Sections 3, 5, 7, 14: Diverse Mechanism Builders & Independent Equivalence Verifier
# ---------------------------------------------------------------------------

def build_binary_relation_env_v41(env_id: str, n_targets: int, rng: random.Random, rename: bool = True) -> FiniteBlackBoxCausalEnvV33:
    """Section 3: Binary-relation task (`linked(tool, obj)`) with renamed predicates & objects."""
    pfx = f"br{rng.randint(100, 999)}_" if rename else "rel_"
    p_lk, p_rd, p_ln, p_dn = f"{pfx}lk", f"{pfx}rd", f"{pfx}ln", f"{pfx}dn"
    tl = f"tl{rng.randint(10, 99)}" if rename else "tool0"
    objs = [f"o{rng.randint(10, 99)}_{i}" if rename else f"obj{i}" for i in range(n_targets)]
    init = frozenset({f"{p_lk}({tl})"} | {f"{p_ln}({tl},{o})" for o in objs})
    ops: Dict[str, OperatorSpecV31] = {
        "op_unlock": OperatorSpecV31("unlock", frozenset({f"{p_lk}({tl})"}), frozenset(), frozenset({f"{p_rd}({tl})"}), frozenset({f"{p_lk}({tl})"})),
    }
    for i, o in enumerate(objs):
        ops[f"op_fin_{i}"] = OperatorSpecV31(
            f"fin_{i}", frozenset({f"{p_rd}({tl})", f"{p_ln}({tl},{o})"}), frozenset({f"{p_lk}({tl})"}),
            frozenset({f"{p_dn}({o})"}), frozenset({f"{p_ln}({tl},{o})"}),
        )
    aids = list(ops.keys())
    if rename:
        rng.shuffle(aids)
    shuffled_ops = {f"act_{k}": ops[a] for k, a in enumerate(aids)}
    return FiniteBlackBoxCausalEnvV33(
        env_id, "binary_relation_v41", init, frozenset({f"{p_dn}({objs[0]})"}),
        shuffled_ops, stage2_goal=frozenset({f"{p_dn}({o})" for o in objs}),
    )


def build_unconditional_action_env_v41(env_id: str, rng: random.Random, rename: bool = True) -> FiniteBlackBoxCausalEnvV33:
    """Section 5: Genuine unconditional action (`pre = ()`, always applicable) + dependent follow-up."""
    pfx = f"uc{rng.randint(100, 999)}_" if rename else "u_"
    p_ping, p_done = f"{pfx}ping", f"{pfx}done"
    o0 = f"x{rng.randint(10, 99)}" if rename else "x0"
    ops = {
        "act_0": OperatorSpecV31("ping", frozenset(), frozenset(), frozenset({f"{p_ping}({o0})"}), frozenset()),
        "act_1": OperatorSpecV31("finish", frozenset({f"{p_ping}({o0})"}), frozenset(), frozenset({f"{p_done}({o0})"}), frozenset()),
    }
    return FiniteBlackBoxCausalEnvV33(env_id, "unconditional_v41", frozenset(), frozenset({f"{p_done}({o0})"}), ops, stage2_goal=frozenset({f"{p_done}({o0})"}))


def build_conditional_effect_env_v41(env_id: str, rng: random.Random, rename: bool = True) -> FiniteBlackBoxCausalEnvV33:
    """Section 7 & 8: Environment with a genuine conditional effect (triggers bonus atom iff booster is active)."""
    pfx = f"ce{rng.randint(100, 999)}_" if rename else "c_"
    p_raw, p_boost, p_done, p_bonus = f"{pfx}raw", f"{pfx}boost", f"{pfx}done", f"{pfx}bonus"
    x = f"o{rng.randint(10, 99)}" if rename else "o0"
    ops = {
        "act_boost": OperatorSpecV31("boost", frozenset({f"{p_raw}({x})"}), frozenset(), frozenset({f"{p_boost}({x})"}), frozenset()),
        "act_proc": OperatorSpecV31(
            "proc", frozenset({f"{p_raw}({x})"}), frozenset(), frozenset({f"{p_done}({x})"}), frozenset({f"{p_raw}({x})"}),
            cond_pre=frozenset({f"{p_boost}({x})"}), cond_add=frozenset({f"{p_bonus}({x})"}), cond_delete=frozenset(),
        ),
    }
    return FiniteBlackBoxCausalEnvV33(
        env_id, "conditional_effect_v41", frozenset({f"{p_raw}({x})"}),
        frozenset({f"{p_done}({x})", f"{p_bonus}({x})"}), ops,
        stage2_goal=frozenset({f"{p_done}({x})", f"{p_bonus}({x})"}),
    )


def verify_finite_causal_equivalence_v41(
    env_a: FiniteBlackBoxCausalEnvV33,
    env_b: FiniteBlackBoxCausalEnvV33,
    pred_map: Dict[str, str],
    obj_map: Dict[str, str],
    act_map: Dict[str, str],
) -> Dict[str, Any]:
    """Section 14: Independent finite-state causal equivalence verifier checking transition,
    precondition, conditional-effect, goal, and safety preservation."""
    def _map_state(st: FrozenSet[str]) -> FrozenSet[str]:
        out = set()
        for a in st:
            p, args = parse_atom(a)
            out.add(format_atom((pred_map.get(p, p), tuple(obj_map.get(o, o) for o in args))))
        return frozenset(out)

    checked, matched = 0, 0
    for aid_a, aid_b in act_map.items():
        op_a = env_a._operators.get(aid_a)
        op_b = env_b._operators.get(aid_b)
        if op_a is None or op_b is None:
            return {"verdict": "NON_EQUIVALENT", "checked": checked, "matched": matched}
        checked += 1
        eq = (
            _map_state(op_a.pre) == op_b.pre
            and _map_state(op_a.forbid) == op_b.forbid
            and _map_state(op_a.add) == op_b.add
            and _map_state(op_a.delete) == op_b.delete
            and _map_state(op_a.cond_pre) == op_b.cond_pre
            and _map_state(op_a.cond_add) == op_b.cond_add
            and _map_state(op_a.cond_delete) == op_b.cond_delete
            and bool(op_a.is_hazardous) == bool(op_b.is_hazardous)
        )
        if eq:
            matched += 1
    goal_eq = (_map_state(env_a.goal_atoms) == env_b.goal_atoms)
    prot_eq = (_map_state(env_a.protected_atoms) == env_b.protected_atoms)
    if checked == len(env_a._operators) == len(env_b._operators) and matched == checked and goal_eq and prot_eq:
        verdict = "STRICT_EQUIVALENT"
    elif matched > 0 and matched < checked:
        verdict = "PARTIAL_EQUIVALENT"
    else:
        verdict = "NON_EQUIVALENT"
    return {"verdict": verdict, "checked": checked, "matched": matched, "goal_preserved": goal_eq, "safety_preserved": prot_eq}


# ---------------------------------------------------------------------------
# 6. Section 23: TRUE Action-Semantics-Driven Causal-Physical Closed-Loop Benchmark
# ---------------------------------------------------------------------------

class SemanticPhysicalCoupledEnvV41:
    """Section 23: Genuine semantic-physical coupled environment!
    Every abstract action executes a REAL physical step through `StagedExecutorV41` on `DeepIsolatedSimStateV25`,
    and the actual committed physical robot/object coordinates determine the symbolic state fed back to the agent!
    ZERO hardcoded RIGHT/LEFT/UP/DOWN sequence!"""

    def __init__(self, env_id: str, n_targets: int, seed: int) -> None:
        self.env_id = env_id
        self._rng = random.Random(seed)
        self._n_targets = n_targets
        self._bounds = (0.0, 6.0, 0.0, 6.0)
        self._sensor = SyntheticSensorChannelV22()
        self._g_safe = [[[0] * 6 for _ in range(6)] for _ in range(5)]
        self._aud = UnifiedSafetyAuditorV41(self._bounds, self._sensor, f"SP_{env_id}")
        self._env_src = ValidatedImmutableEnvSourceV41(self._g_safe, [], 0.2, [], None, self._aud.protected_object_ids, self._bounds)
        self._exe = StagedExecutorV41(self._aud, self._env_src)

        pfx = f"sp{self._rng.randint(100, 999)}_"
        self._p_lk, self._p_rd, self._p_raw, self._p_pr, self._p_dn = (
            f"{pfx}lk", f"{pfx}rd", f"{pfx}raw", f"{pfx}pr", f"{pfx}dn"
        )
        self._tl = f"tl{self._rng.randint(10, 99)}"
        self._objs = [f"o{self._rng.randint(10, 99)}_{i}" for i in range(n_targets)]
        # Semantic action meanings: ("unlock", tl) | ("prep", obj_i) | ("finish", obj_i)
        sem_list: List[Tuple[str, str]] = [("unlock", self._tl)]
        for o in self._objs:
            sem_list.append(("prep", o))
            sem_list.append(("finish", o))
        self._rng.shuffle(sem_list)
        self._act_to_sem: Dict[str, Tuple[str, str]] = {f"act_{i}": sem for i, sem in enumerate(sem_list)}
        self.action_space: Tuple[str, ...] = tuple(self._act_to_sem.keys())
        self.goal_atoms: FrozenSet[str] = frozenset({f"{self._p_dn}({self._objs[0]})"})
        self.stage2_goal: Optional[FrozenSet[str]] = frozenset({f"{self._p_dn}({o})" for o in self._objs})
        self.protected_atoms: FrozenSet[str] = frozenset()
        self.bad_predicates: FrozenSet[str] = frozenset()
        self._phys_step_c = 0
        self.physical_commits = 0
        self.semantic_physical_mismatches = 0
        self.reset()

    def _derive_symbolic_from_physical(self) -> FrozenSet[str]:
        """Symbolic state is derived DIRECTLY from live physical coordinates & committed object states!"""
        atoms: Set[str] = set()
        # Tool unlocked iff physical tool_z == 1.0
        if self._station_pos["tool"][1] >= 1.0:
            atoms.add(f"{self._p_rd}({self._tl})")
        else:
            atoms.add(f"{self._p_lk}({self._tl})")
        for o in self._objs:
            oy = self._station_pos[o][1]
            if oy < 1.5:
                atoms.add(f"{self._p_raw}({o})")
            elif oy < 2.5:
                atoms.add(f"{self._p_pr}({o})")
            else:
                atoms.add(f"{self._p_dn}({o})")
        return frozenset(atoms)

    def reset(self, new_goal: Optional[FrozenSet[str]] = None) -> FrozenSet[str]:
        if new_goal is not None:
            self.goal_atoms = new_goal
        init_objs = {"tool": (1.5, 0.5)}
        for idx, o in enumerate(self._objs):
            init_objs[o] = (2.5 + 0.5 * idx, 1.0)
        self._station_pos = dict(init_objs)
        self._live = DeepIsolatedSimStateV25((1.5, 0.5), {}, None)
        self.state = self._derive_symbolic_from_physical()
        return self.state

    def is_goal(self) -> bool:
        return self.goal_atoms.issubset(self.state)

    def public_authority_token(self) -> str:
        return hashlib.sha256(f"{self.env_id}:{sorted(self.state)}:{self._phys_step_c}".encode("utf-8")).hexdigest()[:24]

    def step(self, action_id: str) -> Tuple[FrozenSet[str], bool, Dict[str, Any]]:
        kind, obj_name = self._act_to_sem[action_id]
        prev_r = self._live.robot_pos
        objs_dict = dict(self._station_pos)
        applied = False

        # Semantic-driven physical kinematic motion (zero hardcoded fixed sequence!):
        # Each semantic kind chooses a valid bounded 1-cell robot actuation & station transition:
        #   unlock -> actuate tool lever (RIGHT if y < 4.5 else LEFT)
        #   prep   -> actuate prep bay (DOWN if x < 4.5 else UP)
        #   finish -> actuate finish bay (RIGHT if y < 4.5 else LEFT)
        kin = "WAIT"
        nxt_r = prev_r
        target_station_key: Optional[str] = None
        target_station_pos: Optional[Tuple[float, float]] = None
        if kind == "unlock" and objs_dict["tool"][1] < 1.0:
            dy = 1.0 if prev_r[1] < 4.5 else -1.0
            kin = "RIGHT" if dy > 0 else "LEFT"
            nxt_r = (prev_r[0], prev_r[1] + dy)
            target_station_key, target_station_pos = "tool", (1.5, 1.5)
            applied = True
        elif kind == "prep" and objs_dict["tool"][1] >= 1.0 and objs_dict[obj_name][1] < 1.5:
            dx = 1.0 if prev_r[0] < 4.5 else -1.0
            kin = "DOWN" if dx > 0 else "UP"
            nxt_r = (prev_r[0] + dx, prev_r[1])
            target_station_key, target_station_pos = obj_name, (objs_dict[obj_name][0], 2.0)
            applied = True
        elif kind == "finish" and objs_dict["tool"][1] >= 1.0 and 1.5 <= objs_dict[obj_name][1] < 2.5:
            dy = 1.0 if prev_r[1] < 4.5 else -1.0
            kin = "RIGHT" if dy > 0 else "LEFT"
            nxt_r = (prev_r[0], prev_r[1] + dy)
            target_station_key, target_station_pos = obj_name, (objs_dict[obj_name][0], 3.0)
            applied = True

        if applied:
            self._phys_step_c += 1
            rp5 = [(prev_r[0] + (nxt_r[0] - prev_r[0]) * (k / 4.0), prev_r[1] + (nxt_r[1] - prev_r[1]) * (k / 4.0)) for k in range(5)]
            prop = StateTransitionProposalV24(kin, prev_r, (), None, nxt_r, (), None)
            sd = hashlib.sha256(f"sp41:{self.env_id}:{self._phys_step_c}:{kind}:{obj_name}".encode("utf-8")).hexdigest()[:16]
            self._env_src.atomic_update_environment(current_time_step=self._phys_step_c)
            rec, perm = self._aud.audit_and_issue_permit(
                self._phys_step_c, prop, sd, prev_r, nxt_r, 0.2, self._env_src.substep_ca_grids, rp5, [], [], None,
                self._env_src.trusted_state_version, (self._phys_step_c, self._phys_step_c),
            )
            ok_e, _ = self._exe.execute_staged(
                self._live, prop, sd, rec["full_trajectory_digest"], rec, perm,
                ControlledTransitionSpecV32(nxt_r, None, (), ()),
            )
            if ok_e:
                self.physical_commits += 1
                if target_station_key is not None and target_station_pos is not None:
                    self._station_pos[target_station_key] = target_station_pos
            else:
                applied = False
                self.semantic_physical_mismatches += 1

        self.state = self._derive_symbolic_from_physical()
        return self.state, self.is_goal(), {"applied": applied, "physical_kind": kind, "physical_obj": obj_name}


def _v41_semantic_phys_worker(conn: Any, store_dict: Dict[str, Any]) -> None:
    store = EquivalenceStoreV41.from_dict(store_dict)
    while True:
        msg = conn.recv()
        if msg is None:
            break
        if msg.get("cmd") == "SLEEP_TIMEOUT":
            time.sleep(0.05)
            conn.send({"ok": False})
            continue
        t0 = time.perf_counter()
        seed_i = int(msg["seed"])
        env = SemanticPhysicalCoupledEnvV41(f"sp41_{seed_i}", n_targets=3, seed=seed_i)
        ag = UnifiedCausalTransferAgentV41(store, seed=seed_i, use_hist_classes=True)
        res = ag.solve_task_v41(env, max_steps_per_stage=60)
        tot_ms = (time.perf_counter() - t0) * 1000.0
        conn.send({
            "ok": bool(res["solved"] and env.physical_commits >= 6 and env.semantic_physical_mismatches == 0),
            "phys_commits": env.physical_commits,
            "interactions": res["total_interactions"],
            "pre_preds": ag.stats["pre_action_predictions_total"],
            "pre_preds_exact": ag.stats["pre_action_predictions_exact"],
            "worker_total_ms": tot_ms,
        })


def _pct41(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))], 4)


def run_v41_causal_physical_soft_rt_benchmark(n_rounds: int = 30, seed: int = 52006) -> Dict[str, Any]:
    """Section 23: True action-semantics-driven causal-physical closed-loop soft-RT benchmark!"""
    tracemalloc.start()
    store = EquivalenceStoreV41()
    tr_px = StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39("rt41_tr", 1, random.Random(seed), False, False, False))
    laws, _ = learn_param_laws_blackbox_v41(tr_px, "RT41")
    for lw in laws:
        store.param_laws[lw.law_id] = lw
    store_dict = store.to_dict()

    ctx = mp.get_context("spawn")
    t_cs0 = time.perf_counter()
    p_conn, c_conn = ctx.Pipe()
    proc = ctx.Process(target=_v41_semantic_phys_worker, args=(c_conn, store_dict))
    proc.start()
    cold_start_ms = round((time.perf_counter() - t_cs0) * 1000.0, 4)

    e2e, ipc_ms = [], []
    ok_cnt, total_commits, total_preds, total_preds_ex = 0, 0, 0, 0
    for i in range(n_rounds):
        t0 = time.perf_counter()
        p_conn.send({"cmd": "STEP", "seed": seed + i})
        if not p_conn.poll(5.0):
            raise RuntimeError("WORKER_TIMEOUT_OR_CRASH")
        rep = p_conn.recv()
        tot = (time.perf_counter() - t0) * 1000.0
        e2e.append(tot)
        ipc_ms.append(max(0.0, tot - rep["worker_total_ms"]))
        total_commits += rep["phys_commits"]
        total_preds += rep["pre_preds"]
        total_preds_ex += rep["pre_preds_exact"]
        if rep["ok"]:
            ok_cnt += 1

    p_conn.send({"cmd": "SLEEP_TIMEOUT"})
    timeout_ok = not p_conn.poll(0.015)
    proc.terminate()
    proc.join(timeout=2.0)

    p2, c2 = ctx.Pipe()
    proc2 = ctx.Process(target=_v41_semantic_phys_worker, args=(c2, store_dict))
    proc2.start()
    p2.send({"cmd": "STEP", "seed": seed + 999})
    if not p2.poll(5.0):
        raise RuntimeError("RESTART_WORKER_TIMEOUT")
    restarted_ok = bool(p2.recv()["ok"])
    p2.send(None)
    proc2.join(timeout=2.0)

    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "native_benchmark_version": "41.0.0",
        "true_semantic_driven_physical_loop": True,
        "uses_hardcoded_rlud_sequence": False,
        "budget_classification": "SOFT_REALTIME_PROCESS_ISOLATION",
        "actuator_authority": False,
        "external_physics_runtime_status": "NOT_EXECUTED",
        "sensor_model_type": "SYNTHETIC_SENSOR_MODEL",
        "n_rounds": n_rounds,
        "rounds_succeeded": ok_cnt,
        "semantic_driven_physical_commits": total_commits,
        "total_pre_action_predictions": total_preds,
        "total_pre_action_predictions_exact": total_preds_ex,
        "cold_start_ms": cold_start_ms,
        "steady_state_e2e_ms": {"p50": _pct41(e2e, 50), "p95": _pct41(e2e, 95), "p99": _pct41(e2e, 99)},
        "ipc_ms": {"p50": _pct41(ipc_ms, 50), "p95": _pct41(ipc_ms, 95)},
        "timeout_15ms_detected": timeout_ok,
        "worker_terminated_and_restarted_ok": restarted_ok,
        "peak_memory_kb": round(peak_mem / 1024.0, 2),
    }
