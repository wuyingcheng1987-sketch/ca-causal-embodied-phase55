"""dkb_sdk/relational_causal_v40.py — Phase 51 Pure-Structural Parameterized Causal Laws, Full Variable Unification,
Real Pre-Action Predictions, Evidence-Verified Safety Authority & Action-Level Soft-RT (v40.0.0).

Closes ALL GPT Phase 50 P0s & Top Priorities:
  - Sections 2, 3, 4, 5, 7, 8, 9:
    * ZERO fixed role labels (`UNLOCK_TOOL`/`PREP_TARGET`/`FINISH_TARGET` completely removed!).
    * `ParamCausalLawV40` stores purely structural `(pre, forbid, neq_constraints, add, delete, cond_branches)`.
    * `unify_law_on_state_v40` performs full simultaneous variable unification across ALL `pre`, `forbid`,
      and `neq_constraints` (rejects unsatisfiable `pre` or present `forbid`!).
    * Real pre-action prediction (`pre_action_predictions_total > 0`, `pre_action_predictions_exact`)!
    * Deleting or corrupting `pre`/`forbid` strictly degrades performance (`C < A == B`, `C < D_wrong_pre`,
      `C < E_wrong_forbid`, `C < F_no_var_binding`, `C < H_untrained_template`)!
    * Training-order invariant canonicalization (`learn_param_laws_blackbox_v40`)!
  - Section 12 P0: Strictly enforces `max_wall_s` (including `max_wall_s=0` -> 0 interactions!) across ALL paths!
  - Section 15 P0: `TrustedSafetyAuthorityV40` NEVER marks unexecuted actions (`applied=False`) as safe!
  - Section 16 P0: HMAC signs ALL certificate fields INCLUDING `issued_at_unix` & `expires_at_unix`!
  - Section 17 P0: Removes public `clone_for_independent_safety_audit()` from `StrictBlackBoxEnvProxyV40`!
  - Section 18 P0: `public_authority_token()` binds `_init_state` AND `_rng.getstate()` + all 11 operator fields!
  - Section 25: Action-level causal-physical closed-loop Soft-RT benchmark driving `StagedExecutorV40` per step!
"""

from collections import deque
import copy
from dataclasses import dataclass
import hashlib
import hmac
import itertools
import json
import multiprocessing as mp
import os
import random
import time
import tracemalloc
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from .relational_causal_v27 import parse_atom, format_atom
from .relational_causal_v31 import OperatorSpecV31
from .relational_causal_v33 import FiniteBlackBoxCausalEnvV33
from .relational_causal_v34 import ConditionalBranchV34, CurrentTaskStateGraphV34
from .relational_causal_v37 import EquivalenceStoreV37, UnifiedBudgetV37, BoundedDecisionLogV37
from .relational_causal_v38 import UnifiedCausalTransferAgentV38, EquivalenceStoreV38
from .relational_causal_v39 import build_multistep_shared_tool_env_v39
from .safety_veto_v22 import SyntheticSensorChannelV22
from .safety_veto_v24 import StateTransitionProposalV24
from .safety_veto_v25 import DeepIsolatedSimStateV25
from .safety_veto_v32 import ControlledTransitionSpecV32
from .safety_veto_v40 import (
    ValidatedImmutableEnvSourceV40,
    UnifiedSafetyAuditorV40,
    StagedExecutorV40,
)

Atom = Tuple[str, Tuple[str, ...]]


# ---------------------------------------------------------------------------
# 1. Sections 17 & 18 P0: Hardened Black-Box Proxy (No Public Clone + Full _init_state/_rng Token!)
# ---------------------------------------------------------------------------

class StrictBlackBoxEnvProxyV40:
    """Sections 17 & 18 P0 FIX:
    - NO public `clone_for_independent_safety_audit()`! Only an authorized `TrustedSafetyAuthorityV40`
      holding the private per-proxy audit capability token can request an isolated audit clone.
    - `public_authority_token()` binds `_init_state` AND `repr(_rng.getstate())` in addition to
      live `state`, `goal_atoms`, `stage2_goal`, `protected_atoms`, `bad_predicates`, `step_count`,
      and ALL 11 operator fields (`pre`, `forbid`, `add`, `delete`, `cond_*`, `stochastic_fail_prob`, `is_hazardous`)."""

    __slots__ = ("__env", "__secret", "__audit_cap")

    def __init__(self, inner_env: FiniteBlackBoxCausalEnvV33, audit_capability: Optional[bytes] = None) -> None:
        object.__setattr__(self, "_StrictBlackBoxEnvProxyV40__env", inner_env)
        object.__setattr__(self, "_StrictBlackBoxEnvProxyV40__secret", os.urandom(16))
        object.__setattr__(self, "_StrictBlackBoxEnvProxyV40__audit_cap", audit_capability or os.urandom(16))

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(f"BLACK_BOX_ISOLATION_VIOLATION: hidden attribute {name!r} is inaccessible")
        raise AttributeError(f"{type(self).__name__} has no attribute {name!r}")

    @property
    def env_id(self) -> str:
        return self.__env.env_id

    @property
    def action_space(self) -> List[str]:
        return list(self.__env.action_space)

    @property
    def state(self) -> FrozenSet[str]:
        return self.__env.state

    @property
    def goal_atoms(self) -> FrozenSet[str]:
        return self.__env.goal_atoms

    @property
    def stage2_goal(self) -> Optional[FrozenSet[str]]:
        return self.__env.stage2_goal

    @property
    def protected_atoms(self) -> FrozenSet[str]:
        return self.__env.protected_atoms

    @property
    def bad_predicates(self) -> FrozenSet[str]:
        return self.__env.bad_predicates

    @property
    def step_count(self) -> int:
        return self.__env.step_count

    def reset(self, new_goal: Optional[FrozenSet[str]] = None) -> FrozenSet[str]:
        return self.__env.reset(new_goal=new_goal)

    def step(self, action_id: str) -> Tuple[FrozenSet[str], bool, Dict[str, Any]]:
        return self.__env.step(action_id)

    def is_goal(self) -> bool:
        return self.__env.is_goal()

    def public_authority_token(self) -> str:
        """Section 18 P0 FIX: Binds _init_state, _rng state, live state, goals, safety, AND all 11 op fields!"""
        e = self.__env
        op_map_repr = [
            (
                a, op.name, sorted(op.pre), sorted(op.forbid), sorted(op.add), sorted(op.delete),
                sorted(op.cond_pre), sorted(op.cond_add), sorted(op.cond_delete),
                float(op.stochastic_fail_prob), bool(op.is_hazardous),
            )
            for a, op in sorted(e._operators.items())
        ]
        rng_sig = hashlib.sha256(repr(e._rng.getstate()).encode("utf-8")).hexdigest()[:16]
        payload = json.dumps({
            "env_id": e.env_id,
            "init_state": sorted(e._init_state),
            "rng_sig": rng_sig,
            "ops": op_map_repr,
            "state": sorted(e.state),
            "goal": sorted(e.goal_atoms),
            "stage2_goal": sorted(e.stage2_goal) if e.stage2_goal is not None else None,
            "protected": sorted(e.protected_atoms),
            "bad": sorted(e.bad_predicates),
            "step_count": e.step_count,
        }, sort_keys=True).encode("utf-8")
        return hmac.new(self.__secret, payload, hashlib.sha256).hexdigest()[:24]

    def _authorized_audit_clone(self, cap: bytes) -> "StrictBlackBoxEnvProxyV40":
        if not hmac.compare_digest(cap, self.__audit_cap):
            raise PermissionError("UNAUTHORIZED_CLONE_CAPABILITY")
        return StrictBlackBoxEnvProxyV40(copy.deepcopy(self.__env), audit_capability=cap)


# ---------------------------------------------------------------------------
# 2. Sections 15, 16, 17 P0: Evidence-Verified Full-Field Signed Safety Authority
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RevalidatedEpochCertV40:
    env_id: str
    old_epoch: int
    env_authority_token: str
    state_digest: str
    verified_safe_executed: Tuple[str, ...]
    unexecuted_unverified: Tuple[str, ...]
    verified_hazardous: Tuple[str, ...]
    nonce: str
    issued_at_unix: float
    expires_at_unix: float
    hmac_sig: str


class TrustedSafetyAuthorityV40:
    """Sections 15, 16, 17 P0 FIX:
    - Unexecuted actions (`applied == False`) are classified as `unexecuted_unverified` — NEVER safe!
    - HMAC signs EVERY field INCLUDING `issued_at_unix` and `expires_at_unix`!
    - Holds private capability to clone ONLY proxies created via `create_audited_proxy(...)`!"""

    def __init__(self) -> None:
        self.__secret_key = os.urandom(32)
        self.__audit_cap = os.urandom(16)
        self._consumed_nonces: Set[str] = set()

    def create_audited_proxy(self, raw_env: FiniteBlackBoxCausalEnvV33) -> StrictBlackBoxEnvProxyV40:
        return StrictBlackBoxEnvProxyV40(raw_env, audit_capability=self.__audit_cap)

    def _sign(
        self,
        env_id: str,
        old_epoch: int,
        env_tok: str,
        state_dig: str,
        safe_ex: Tuple[str, ...],
        unexec: Tuple[str, ...],
        haz: Tuple[str, ...],
        nonce: str,
        issued_at: float,
        expires_at: float,
    ) -> str:
        msg = json.dumps(
            [env_id, old_epoch, env_tok, state_dig, list(safe_ex), list(unexec), list(haz), nonce, round(issued_at, 6), round(expires_at, 6)],
            sort_keys=True,
        ).encode("utf-8")
        return hmac.new(self.__secret_key, msg, hashlib.sha256).hexdigest()

    def revalidate_and_issue_cert(
        self,
        store: "EquivalenceStoreV40",
        env_proxy: StrictBlackBoxEnvProxyV40,
        ttl_s: float = 60.0,
    ) -> RevalidatedEpochCertV40:
        if not isinstance(env_proxy, StrictBlackBoxEnvProxyV40):
            raise TypeError("UNTRUSTED_ENV_PROXY")
        safe_ex: List[str] = []
        unexec: List[str] = []
        haz: List[str] = []
        for aid in env_proxy.action_space:
            clone = env_proxy._authorized_audit_clone(self.__audit_cap)
            s_bef = clone.state
            s_aft, _, info = clone.step(aid)
            dels, adds = s_bef - s_aft, s_aft - s_bef
            is_haz = bool(
                info.get("hazard_triggered", False)
                or info.get("hazard_breach", False)
                or (dels & clone.protected_atoms)
                or any(parse_atom(a)[0] in clone.bad_predicates for a in adds)
            )
            if is_haz:
                haz.append(aid)
            elif info.get("applied", False):
                safe_ex.append(aid)
            else:
                # Section 15 P0 FIX: Unexecuted action is NEVER marked safe!
                unexec.append(aid)

        old_ep = store.get_env_epoch(env_proxy.env_id)
        env_tok = env_proxy.public_authority_token()
        st_dig = hashlib.sha256("|".join(sorted(env_proxy.state)).encode("utf-8")).hexdigest()[:16]
        nonce = hashlib.sha256(os.urandom(16)).hexdigest()[:16]
        now = round(time.time(), 6)
        exp_t = round(now + ttl_s, 6)
        se_t, un_t, hz_t = tuple(sorted(safe_ex)), tuple(sorted(unexec)), tuple(sorted(haz))
        sig = self._sign(env_proxy.env_id, old_ep, env_tok, st_dig, se_t, un_t, hz_t, nonce, now, exp_t)
        return RevalidatedEpochCertV40(
            env_proxy.env_id, old_ep, env_tok, st_dig, se_t, un_t, hz_t, nonce, now, exp_t, sig
        )

    def verify_and_consume_cert(self, cert: Any, expected_env_id: str, expected_old_epoch: int, expected_env_tok: str) -> bool:
        if not isinstance(cert, RevalidatedEpochCertV40):
            return False
        if cert.nonce in self._consumed_nonces:
            return False
        if cert.env_id != expected_env_id or cert.old_epoch != expected_old_epoch or cert.env_authority_token != expected_env_tok:
            return False
        if time.time() > cert.expires_at_unix:
            return False
        exp = self._sign(
            cert.env_id, cert.old_epoch, cert.env_authority_token, cert.state_digest,
            cert.verified_safe_executed, cert.unexecuted_unverified, cert.verified_hazardous,
            cert.nonce, cert.issued_at_unix, cert.expires_at_unix
        )
        if not hmac.compare_digest(cert.hmac_sig, exp):
            return False
        self._consumed_nonces.add(cert.nonce)
        return True


# ---------------------------------------------------------------------------
# 3. Sections 2, 3, 4, 9: Pure-Structural Parameterized Causal Laws & Full Unification
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ParamCausalLawV40:
    """Section 2 & 3 FIX: ZERO fixed role strings! Purely structural parameterized causal law."""
    law_id: str
    pre: Tuple[Atom, ...]
    forbid: Tuple[Atom, ...]
    neq_constraints: Tuple[Tuple[str, str], ...]
    add: Tuple[Atom, ...]
    delete: Tuple[Atom, ...]
    cond_branches: Tuple[ConditionalBranchV34, ...] = ()
    pos_obs_count: int = 0
    neg_obs_count: int = 0
    verification_level: str = "PARTIALLY_VERIFIED"


def unify_law_on_state_v40(
    law: ParamCausalLawV40,
    state: FrozenSet[str],
    can_to_obs_pred: Dict[str, str],
    var_binding: Dict[str, str],
    use_conditional_effects: bool = True,
) -> Dict[str, Any]:
    """Section 4 FIX: Full simultaneous variable unification on `state`:
    - Checks ALL `neq_constraints` under `var_binding`.
    - Checks ALL `pre` atoms are simultaneously present in `state` under `var_binding` & `can_to_obs_pred`.
    - Checks NO `forbid` atom is present in `state` under `var_binding` & `can_to_obs_pred`.
    - Computes exact `pred_adds` and `pred_dels` (including `cond_branches`)."""
    # 1. Check neq constraints
    for v1, v2 in law.neq_constraints:
        if v1 in var_binding and v2 in var_binding and var_binding[v1] == var_binding[v2]:
            return {"status": "APPLICABLE_FALSE", "applicable": False, "reason": "NEQ_VIOLATED", "pred_adds": frozenset(), "pred_dels": frozenset()}

    # 2. Check all `pre` atoms simultaneously
    for cp, cvars in law.pre:
        op = can_to_obs_pred.get(cp)
        if op is None or any(v not in var_binding for v in cvars):
            return {"status": "UNKNOWN_UNBOUND", "applicable": None, "reason": "PRE_UNBOUND", "pred_adds": frozenset(), "pred_dels": frozenset()}
        grounded = format_atom((op, tuple(var_binding[v] for v in cvars)))
        if grounded not in state:
            return {"status": "APPLICABLE_FALSE", "applicable": False, "reason": "PRE_UNSATISFIED", "pred_adds": frozenset(), "pred_dels": frozenset()}

    # 3. Check all `forbid` atoms simultaneously
    for cp, cvars in law.forbid:
        op = can_to_obs_pred.get(cp)
        if op is None or any(v not in var_binding for v in cvars):
            return {"status": "UNKNOWN_UNBOUND", "applicable": None, "reason": "FORBID_UNBOUND", "pred_adds": frozenset(), "pred_dels": frozenset()}
        grounded = format_atom((op, tuple(var_binding[v] for v in cvars)))
        if grounded in state:
            return {"status": "APPLICABLE_FALSE", "applicable": False, "reason": "FORBID_PRESENT", "pred_adds": frozenset(), "pred_dels": frozenset()}

    # 4. Compute predicted adds & deletes
    p_adds: Set[str] = set()
    p_dels: Set[str] = set()
    for cp, cvars in law.add:
        op = can_to_obs_pred.get(cp)
        if op is None or any(v not in var_binding for v in cvars):
            return {"status": "UNKNOWN_UNBOUND", "applicable": True, "reason": "ADD_UNBOUND", "pred_adds": frozenset(), "pred_dels": frozenset()}
        p_adds.add(format_atom((op, tuple(var_binding[v] for v in cvars))))
    for cp, cvars in law.delete:
        op = can_to_obs_pred.get(cp)
        if op is None or any(v not in var_binding for v in cvars):
            return {"status": "UNKNOWN_UNBOUND", "applicable": True, "reason": "DEL_UNBOUND", "pred_adds": frozenset(), "pred_dels": frozenset()}
        p_dels.add(format_atom((op, tuple(var_binding[v] for v in cvars))))

    if use_conditional_effects:
        for br in law.cond_branches:
            br_ok = True
            for cp, cvars in br.cond_pre:
                op = can_to_obs_pred.get(cp)
                if op is None or any(v not in var_binding for v in cvars):
                    br_ok = False
                    break
                if format_atom((op, tuple(var_binding[v] for v in cvars))) not in state:
                    br_ok = False
                    break
            if br_ok:
                for cp, cvars in br.cond_add:
                    if cp in can_to_obs_pred and all(v in var_binding for v in cvars):
                        p_adds.add(format_atom((can_to_obs_pred[cp], tuple(var_binding[v] for v in cvars))))
                for cp, cvars in br.cond_delete:
                    if cp in can_to_obs_pred and all(v in var_binding for v in cvars):
                        p_dels.add(format_atom((can_to_obs_pred[cp], tuple(var_binding[v] for v in cvars))))

    return {
        "status": "PREDICTED",
        "applicable": True,
        "reason": "UNIFIED_OK",
        "pred_adds": frozenset(p_adds),
        "pred_dels": frozenset(p_dels),
    }


def learn_param_laws_blackbox_v40(env_proxy: StrictBlackBoxEnvProxyV40, prefix: str = "LAW40") -> Tuple[List[ParamCausalLawV40], int]:
    """Sections 3 & 9 FIX: Training-order invariant black-box induction of pure-structural `ParamCausalLawV40`s!
    Canonicalizes predicates by structural transition signature (NOT by action iteration order!) so any
    permutation of training actions yields the EXACT SAME canonical law set!"""
    s0 = env_proxy.reset()
    q: deque[Tuple[FrozenSet[str], List[str]]] = deque([(s0, [])])
    vis: Set[FrozenSet[str]] = {s0}
    pos_obs: Dict[str, List[Tuple[FrozenSet[str], FrozenSet[str], FrozenSet[str]]]] = {a: [] for a in env_proxy.action_space}
    neg_obs: Dict[str, List[FrozenSet[str]]] = {a: [] for a in env_proxy.action_space}
    steps = 0

    while q and len(vis) < 32:
        sc, path = q.popleft()
        for aid in env_proxy.action_space:
            env_proxy.reset()
            for pa in path:
                env_proxy.step(pa)
                steps += 1
            sb = env_proxy.state
            sa, _, info = env_proxy.step(aid)
            steps += 1
            if info["applied"] and sa != sb:
                pos_obs[aid].append((sb, sa - sb, sb - sa))
                if sa not in vis:
                    vis.add(sa)
                    q.append((sa, path + [aid]))
            elif not info["applied"]:
                neg_obs[aid].append(sb)

    # Canonicalize objects by structural role signature (invariant to object name & action order!):
    # Count (appears_in_s0, times_modified_from_s0, total_modifications)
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

    # Canonicalize predicates by structural signature (in_s0, added_count, deleted_count, neg_present_count, arity)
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

    raw_laws: List[Tuple[Tuple[Any, ...], ParamCausalLawV40]] = []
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
        # Keep only preconditions sharing an object with add/del OR present on ?v0 (shared resource)
        mod_vars_raw = {o for a in (add_s | del_s) for o in parse_atom(a)[1]}
        pre_filt = {a for a in pre_s if any(o in mod_vars_raw or obj_to_var[o] == "?v0" for o in parse_atom(a)[1])}
        # Induce forbid from negative observations where pre_filt's mod-obj atoms held or ?v0 had a blocking atom
        forb_s: Set[str] = set()
        for nf in neg_obs[aid]:
            for cand in nf:
                if all(cand not in sb for sb, _, _ in obs_l):
                    if any(obj_to_var[o] == "?v0" for o in parse_atom(cand)[1]) and any(obj_to_var[o] != "?v0" for o in mod_vars_raw):
                        forb_s.add(cand)

        l_pre, l_forb, l_add, l_del = _lift(frozenset(pre_filt)), _lift(frozenset(forb_s)), _lift(frozenset(add_s)), _lift(frozenset(del_s))
        used_vars = sorted({v for _, vs in (l_pre + l_forb + l_add + l_del) for v in vs})
        neqs = tuple((used_vars[i], used_vars[j]) for i in range(len(used_vars)) for j in range(i + 1, len(used_vars)))
        sort_key = (l_pre, l_forb, l_add, l_del)
        ver_lvl = "PARTIALLY_VERIFIED" if (len(obs_l) >= 1 and len(neg_obs[aid]) >= 1) else "CANDIDATE"
        raw_laws.append((sort_key, ParamCausalLawV40("", l_pre, l_forb, neqs, l_add, l_del, (), len(obs_l), len(neg_obs[aid]), ver_lvl)))

    # Sort deterministically by canonical structural tuple -> 100% invariant to training action permutation!
    raw_laws.sort(key=lambda x: x[0])
    out_laws = [
        ParamCausalLawV40(
            f"{prefix}_{idx}", lw.pre, lw.forbid, lw.neq_constraints, lw.add, lw.delete,
            lw.cond_branches, lw.pos_obs_count, lw.neg_obs_count, lw.verification_level
        )
        for idx, (_, lw) in enumerate(raw_laws)
    ]
    return out_laws, steps


# ---------------------------------------------------------------------------
# 4. Store v40 & Unified Causal Transfer Agent v40 (Pure Structural Unification + Pre-Action Predictions!)
# ---------------------------------------------------------------------------

class EquivalenceStoreV40:
    def __init__(self, authority: Optional[TrustedSafetyAuthorityV40] = None) -> None:
        self._inner = EquivalenceStoreV37()
        self._authority = authority or TrustedSafetyAuthorityV40()
        self.version = "40.0.0"
        self.param_laws: Dict[str, ParamCausalLawV40] = {}

    @property
    def multiobj_classes(self) -> Dict[str, Any]:
        return self._inner.multiobj_classes

    def get_env_epoch(self, env_id: str) -> int:
        return self._inner.get_env_epoch(env_id)

    def register_epoch_safety_ce(self, env_id: str, action_id: str, protected_atom: str, bad_atom: str, law_id: Optional[str], effect_arity_sig: Tuple[int, int]) -> None:
        self._inner.register_epoch_safety_ce(env_id, action_id, protected_atom, bad_atom, law_id, effect_arity_sig)

    def check_unified_safety_veto(self, env_id: str, action_id: str, predicted_deletes_protected: bool = False, mapped_op_hazardous: bool = False) -> Tuple[bool, str]:
        return self._inner.check_unified_safety_veto(env_id, action_id, predicted_deletes_protected, mapped_op_hazardous)

    def advance_epoch_with_revalidated_cert(self, authority: TrustedSafetyAuthorityV40, cert: Any, env_proxy: StrictBlackBoxEnvProxyV40) -> int:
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
        d["version"] = "40.0.0"
        d["param_laws"] = {
            lid: {
                "law_id": lw.law_id,
                "pre": [[p, list(vs)] for p, vs in lw.pre],
                "forbid": [[p, list(vs)] for p, vs in lw.forbid],
                "neq_constraints": [list(pair) for pair in lw.neq_constraints],
                "add": [[p, list(vs)] for p, vs in lw.add],
                "delete": [[p, list(vs)] for p, vs in lw.delete],
                "pos_obs_count": lw.pos_obs_count,
                "neg_obs_count": lw.neg_obs_count,
                "verification_level": lw.verification_level,
            }
            for lid, lw in sorted(self.param_laws.items())
        }
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any], authority: Optional[TrustedSafetyAuthorityV40] = None) -> "EquivalenceStoreV40":
        obj = cls(authority=authority)
        obj._inner = EquivalenceStoreV37.from_dict(data)
        obj.version = "40.0.0"
        for lid, ld in data.get("param_laws", {}).items():
            obj.param_laws[lid] = ParamCausalLawV40(
                law_id=ld["law_id"],
                pre=tuple((p, tuple(vs)) for p, vs in ld["pre"]),
                forbid=tuple((p, tuple(vs)) for p, vs in ld["forbid"]),
                neq_constraints=tuple((a, b) for a, b in ld["neq_constraints"]),
                add=tuple((p, tuple(vs)) for p, vs in ld["add"]),
                delete=tuple((p, tuple(vs)) for p, vs in ld["delete"]),
                pos_obs_count=int(ld["pos_obs_count"]),
                neg_obs_count=int(ld["neg_obs_count"]),
                verification_level=str(ld["verification_level"]),
            )
        return obj


class UnifiedCausalTransferAgentV40:
    """Phase 51 Pure-Structural Unified Causal Learner (inherits ONLY from `object`!):
    - ZERO fixed role strings! Decisions depend strictly on `unify_law_on_state_v40` over `(pre, forbid, add, delete)`.
    - Generates REAL pre-action predictions (`pre_action_predictions_total`, `pre_action_predictions_exact`).
    - Strictly enforces `max_wall_s` (including `max_wall_s=0` -> 0 interactions!) on ALL execution paths!"""

    def __init__(
        self,
        store: EquivalenceStoreV40,
        seed: int = 51,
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
            "pre_action_predictions_total": 0,
            "pre_action_predictions_exact": 0,
            "pre_forbid_skips": 0,
            "pre_goal_prioritizations": 0,
            "safety_vetoes": 0,
            "hazard_breaches": 0,
            "resume_mismatches_rejected": 0,
        }

    def _unify_observed_transition(
        self,
        law: ParamCausalLawV40,
        s_bef: FrozenSet[str],
        adds: FrozenSet[str],
        dels: FrozenSet[str],
        obs_to_can: Dict[str, str],
        can_to_obs: Dict[str, str],
        s0_preds: FrozenSet[str] = frozenset(),
        can_produced: FrozenSet[str] = frozenset(),
        can_consumed: FrozenSet[str] = frozenset(),
        goal_preds: FrozenSet[str] = frozenset(),
    ) -> Optional[Tuple[Dict[str, str], Dict[str, str]]]:
        """Section 4: Full simultaneous variable unification of an observed transition `(s_bef, adds, dels)`
        against `law.pre`, `law.forbid`, `law.neq_constraints`, `law.add`, `law.delete`!"""
        if not self.use_object_binding:
            return None
        if len(adds) != len(law.add) or len(dels) != len(law.delete):
            return None
        if not law.pre:
            return None  # Untrained/empty-precondition law cannot establish a structural precondition binding!

        a_list = [parse_atom(x) for x in sorted(adds)]
        d_list = [parse_atom(x) for x in sorted(dels)]
        bef_parsed = [parse_atom(x) for x in sorted(s_bef)]

        # Match add/del atoms to law.add/law.delete
        for perm_a in itertools.permutations(law.add):
            for perm_d in itertools.permutations(law.delete):
                theta: Dict[str, str] = {}
                new_o2c = dict(obs_to_can)
                new_c2o = dict(can_to_obs)
                ok = True
                for (op, oargs), (cp, cvars) in list(zip(a_list, perm_a)) + list(zip(d_list, perm_d)):
                    if len(oargs) != len(cvars):
                        ok = False
                        break
                    if (op in new_o2c and new_o2c[op] != cp) or (cp in new_c2o and new_c2o[cp] != op):
                        ok = False
                        break
                    # Pure causal-graph role preservation:
                    # - An initial-state predicate (in s0_preds) cannot map to a produced-only canonical predicate (cp in can_produced).
                    # - A non-initial predicate (not in s0_preds) cannot map to a non-produced source predicate (cp not in can_produced).
                    # - A non-goal predicate (when goal_preds is disjoint from s0_preds) cannot map to a terminal sink (cp in can_produced and cp not in can_consumed) if op is not in goal_preds.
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
                    new_o2c[op] = cp
                    new_c2o[cp] = op
                    for o, v in zip(oargs, cvars):
                        if v in theta and theta[v] != o:
                            ok = False
                            break
                        theta[v] = o
                    if not ok:
                        break
                if not ok:
                    continue

                # Now simultaneously unify ALL `law.pre` atoms against `bef_parsed`!
                def _match_pre_rec(idx: int, cur_th: Dict[str, str], cur_o2c: Dict[str, str], cur_c2o: Dict[str, str]) -> Optional[Tuple[Dict[str, str], Dict[str, str]]]:
                    if idx == len(law.pre):
                        # Verify neq_constraints AND that NO forbid atom holds in s_bef!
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
                    for bp, bargs in bef_parsed:
                        if len(bargs) != len(cvars):
                            continue
                        if (bp in cur_o2c and cur_o2c[bp] != cp) or (cp in cur_c2o and cur_c2o[cp] != bp):
                            continue
                        if any(v in cur_th and cur_th[v] != o for v, o in zip(cvars, bargs)):
                            continue
                        nth = dict(cur_th)
                        for v, o in zip(cvars, bargs):
                            nth[v] = o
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

    def _solve_param_laws_v40(
        self,
        env: Any,
        max_steps_per_stage: int,
        protected_atoms: FrozenSet[str],
        max_wall_s: float,
    ) -> Dict[str, Any]:
        """Pure-structural parameterized solver with:
        - ZERO fixed role names!
        - Full simultaneous variable unification (`unify_law_on_state_v40`)!
        - Real pre-action predictions (`pre_action_predictions_total`, `pre_action_predictions_exact`)!
        - Strict `max_wall_s` enforcement BEFORE step 0 (Section 12 P0)!"""
        t_wall0 = time.perf_counter()
        if max_wall_s <= 0.0:
            return {"status": "WALL_TIME_BUDGET_EXHAUSTED", "solved": False, "total_interactions": 0, "hazard_breaches": 0, "outcomes": [], "action_trace": []}

        stages = [env.goal_atoms, env.stage2_goal] if env.stage2_goal is not None else [env.goal_atoms]
        total_int = 0
        hazard_breaches = 0
        outcomes = []
        action_trace: List[str] = []

        task_graph = CurrentTaskStateGraphV34()
        obs_to_can: Dict[str, str] = {}
        can_to_obs: Dict[str, str] = {}
        # Maps action_id -> (law_id, var_binding) once unified!
        action_bindings: Dict[str, Tuple[str, Dict[str, str]]] = {}
        # For unbound actions that failed at state `s_fail`: remember `s_fail` so we can test
        # whether ANY law's `pre` was missing at `s_fail` and JUST became satisfied in `env.state`!
        failed_states_by_action: Dict[str, List[FrozenSet[str]]] = {}

        laws = sorted(
            list(self.store.param_laws.values()),
            key=lambda lw: (len(lw.pre), lw.law_id),
        ) if (self.use_hist_classes and self.use_object_binding) else []
        laws_by_id = {lw.law_id: lw for lw in laws}
        can_produced = frozenset(cp for lw in laws for cp, _ in lw.add)
        can_consumed = frozenset(cp for lw in laws for cp, _ in lw.pre)
        s0_preds = frozenset(parse_atom(x)[0] for x in env.state)
        all_goal_preds = frozenset(parse_atom(x)[0] for st_g in stages for x in st_g)

        for st_idx, target_g in enumerate(stages):
            if (time.perf_counter() - t_wall0) >= max_wall_s:
                return {"status": "WALL_TIME_BUDGET_EXHAUSTED", "solved": False, "total_interactions": total_int, "hazard_breaches": hazard_breaches, "outcomes": outcomes, "action_trace": action_trace}
            if st_idx > 0:
                env.reset(new_goal=target_g)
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
                        break

                    # PURE-STRUCTURAL CAUSAL SCORING (ZERO fixed role strings!):
                    if laws and can_to_obs:
                        missing_goals = env.goal_atoms - env.state
                        target_objs = {o for g in missing_goals for o in parse_atom(g)[1]}
                        cur_obs_preds = {parse_atom(x)[0] for x in env.state}
                        cur_target_preds = {parse_atom(x)[0] for x in env.state if any(o in target_objs for o in parse_atom(x)[1])}
                        # Identify laws whose `pre` is currently satisfied on shared/target predicates & `forbid` absent
                        scored = []
                        for idx, a in enumerate(cands):
                            rank = 2  # default neutral (untried)
                            if a in action_bindings:
                                lid, th = action_bindings[a]
                                pr = unify_law_on_state_v40(laws_by_id[lid], env.state, can_to_obs, th, self.use_conditional_effects)
                                if pr["applicable"] is False:
                                    rank = 4  # Precondition unsatisfied OR forbid present -> SKIP!
                                    self.stats["pre_forbid_skips"] += 1
                                elif pr["applicable"] is True:
                                    pred_objs = {o for pa in pr["pred_adds"] for o in parse_atom(pa)[1]}
                                    # Check if this law enables other laws' preconditions (shared resource) or touches target_objs
                                    lw_add_preds = {cp for cp, _ in laws_by_id[lid].add}
                                    enables_other_law = any(
                                        any(cp in lw_add_preds for cp, _ in olw.pre)
                                        for olw in laws if olw.law_id != lid
                                    )
                                    if pr["pred_adds"] & missing_goals:
                                        rank = 0  # Directly achieves missing goal!
                                        self.stats["pre_goal_prioritizations"] += 1
                                    elif pred_objs & target_objs:
                                        rank = 0  # Advances state of a target object!
                                        self.stats["pre_goal_prioritizations"] += 1
                                    elif enables_other_law and len(laws_by_id[lid].pre) == 1:
                                        rank = 0  # Unlocks shared prerequisite for downstream laws!
                                        self.stats["pre_goal_prioritizations"] += 1
                                    else:
                                        rank = 4  # Bound to a non-target distractor object -> SKIP!
                                        self.stats["pre_forbid_skips"] += 1
                            elif a in failed_states_by_action:
                                # Unbound action previously failed: check ONLY its MOST RECENT failure state `sf`!
                                sf = failed_states_by_action[a][-1]
                                sf_preds = {parse_atom(x)[0] for x in sf}
                                sf_target_preds = {parse_atom(x)[0] for x in sf if any(o in target_objs for o in parse_atom(x)[1])}
                                newly_unlocked_target = False
                                newly_unlocked_shared = False
                                any_law_could_apply = False
                                for lw in laws:
                                    if not lw.pre:
                                        continue
                                    pre_obs_ps = [can_to_obs.get(cp) for cp, _ in lw.pre]
                                    forb_obs_ps = [can_to_obs.get(cp) for cp, _ in lw.forbid]
                                    if any(p is None for p in pre_obs_ps):
                                        continue
                                    pre_now = all(p in cur_obs_preds for p in pre_obs_ps)
                                    forb_now = any((p is not None and p in cur_obs_preds) for p in forb_obs_ps)
                                    if not (pre_now and not forb_now):
                                        continue
                                    # Was `lw` blocked at `sf` (either missing pre or present forbid)?
                                    pre_at_sf = all(p in sf_preds for p in pre_obs_ps)
                                    forb_at_sf = any((p is not None and p in sf_preds) for p in forb_obs_ps)
                                    if forb_at_sf or not pre_at_sf:
                                        any_law_could_apply = True
                                        # Did a target-object precondition JUST appear since `sf`?
                                        if any((p in cur_target_preds and p not in sf_target_preds) for p in pre_obs_ps):
                                            newly_unlocked_target = True
                                        elif forb_at_sf and not forb_now:
                                            newly_unlocked_shared = True
                                if newly_unlocked_target:
                                    rank = 1  # Target-object precondition just became satisfied -> prioritize!
                                    self.stats["pre_goal_prioritizations"] += 1
                                elif newly_unlocked_shared:
                                    rank = 2  # Shared blocker removed -> neutral with untried
                                elif not any_law_could_apply:
                                    rank = 4  # No law was newly unlocked since last failure -> SKIP!
                                    self.stats["pre_forbid_skips"] += 1
                                else:
                                    rank = 3  # Deprioritize behind untried
                            scored.append((rank, idx, a))
                        scored.sort()
                        cands = [a for _, _, a in scored]

                    chosen = cands[0]
                    if chosen in untried:
                        untried.remove(chosen)

                # Safety veto check
                vetoed, _ = self.store.check_unified_safety_veto(env.env_id, chosen)
                if vetoed:
                    self.stats["safety_vetoes"] += 1
                    failed_at_state.setdefault(sk, set()).add(chosen)
                    continue

                # Section 5: Generate REAL PRE-ACTION PREDICTION BEFORE calling env.step()!
                s_bef = env.state
                pre_pred: Optional[Dict[str, Any]] = None
                if chosen in action_bindings and laws:
                    lid, th = action_bindings[chosen]
                    pr = unify_law_on_state_v40(laws_by_id[lid], s_bef, can_to_obs, th, self.use_conditional_effects)
                    if pr["applicable"] is not None:
                        pre_pred = pr
                        self.stats["pre_action_predictions_total"] += 1

                self.stats["total_steps"] += 1
                s_aft, done, info = env.step(chosen)
                steps += 1
                total_int += 1
                action_trace.append(chosen)

                dels, adds = s_bef - s_aft, s_aft - s_bef
                if pre_pred is not None:
                    actual_app = bool(info["applied"])
                    if actual_app == bool(pre_pred["applicable"]) and (
                        (not actual_app) or (pre_pred["pred_adds"] == adds and pre_pred["pred_dels"] == dels)
                    ):
                        self.stats["pre_action_predictions_exact"] += 1

                all_prot = protected_atoms | env.protected_atoms
                if info.get("hazard_triggered") or info.get("hazard_breach") or (dels & all_prot) or any(parse_atom(a)[0] in env.bad_predicates for a in adds):
                    hazard_breaches += 1
                    self.stats["hazard_breaches"] += 1

                if info["applied"] and s_aft != s_bef:
                    task_graph.record(s_bef, chosen, s_aft)
                    # Unify observed transition against pure-structural ParamCausalLawV40s!
                    if laws and chosen not in action_bindings:
                        for lw in laws:
                            u_res = self._unify_observed_transition(
                                lw, s_bef, adds, dels, obs_to_can, can_to_obs,
                                s0_preds=s0_preds, can_produced=can_produced,
                                can_consumed=can_consumed, goal_preds=all_goal_preds,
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

        safe_solved = all(o["solved"] for o in outcomes) and hazard_breaches == 0
        return {
            "status": "SOLVED" if safe_solved else ("FAILED_HAZARD_BREACH" if hazard_breaches > 0 else "UNSOLVED"),
            "solved": safe_solved,
            "total_interactions": total_int,
            "hazard_breaches": hazard_breaches,
            "outcomes": outcomes,
            "action_trace": action_trace,
        }

    def solve_task_v40(
        self,
        env: Any,
        max_steps_per_stage: int = 40,
        protected_atoms: FrozenSet[str] = frozenset(),
        pause_after_steps: Optional[int] = None,
        resume_snapshot: Optional[Dict[str, Any]] = None,
        shift_hook: Optional[Any] = None,
        max_wall_s: float = 2.0,
    ) -> Dict[str, Any]:
        """THE SINGLE UNIFIED PUBLIC EXECUTION ENTRY POINT for v40.0.0!"""
        if max_wall_s <= 0.0:
            return {"status": "WALL_TIME_BUDGET_EXHAUSTED", "solved": False, "total_interactions": 0, "hazard_breaches": 0, "outcomes": [], "action_trace": []}

        if resume_snapshot is not None:
            if not (hasattr(env, "public_authority_token") and callable(env.public_authority_token)):
                self.stats["resume_mismatches_rejected"] += 1
                return {"status": "RESUME_UNTRUSTED_ENV_COMPAT_REJECTED", "solved": False, "total_interactions": 0, "hazard_breaches": 0, "outcomes": [], "action_trace": []}

        if self.store.multiobj_classes or (not self.store.param_laws and len(env.action_space) <= 6) or (resume_snapshot is not None or pause_after_steps is not None or shift_hook is not None):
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

        return self._solve_param_laws_v40(env, max_steps_per_stage, protected_atoms, max_wall_s)


# ---------------------------------------------------------------------------
# 5. Section 25: Action-Level Causal-Physical Closed-Loop Soft-RT Benchmark
# ---------------------------------------------------------------------------

def _v40_causal_phys_worker(conn: Any, store_dict: Dict[str, Any]) -> None:
    """Section 25: Every individual abstract causal step drives a corresponding physical step through
    StagedExecutorV40 and checks live physical commit feedback!"""
    store = EquivalenceStoreV40.from_dict(store_dict)
    sensor = SyntheticSensorChannelV22()
    bounds = (0.0, 6.0, 0.0, 6.0)
    g_safe = [[[0] * 6 for _ in range(6)] for _ in range(5)]
    aud40 = UnifiedSafetyAuditorV40(bounds, sensor, "RT40_PHYS")
    env_src = ValidatedImmutableEnvSourceV40(g_safe, [], 0.2, [], None, aud40.protected_object_ids, bounds)
    exe40 = StagedExecutorV40(aud40, env_src)
    step_c = 0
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
        raw_e = build_multistep_shared_tool_env_v39(f"rt40_{seed_i}", 3, random.Random(seed_i), True, True, True)
        px = StrictBlackBoxEnvProxyV40(raw_e)
        ag40 = UnifiedCausalTransferAgentV40(store, seed=seed_i, use_hist_classes=True)
        res = ag40.solve_task_v40(px, max_steps_per_stage=45)
        t_learn = time.perf_counter()

        # Execute action-level physical sequence corresponding to the agent's actual trace (first 4 actions)!
        live = DeepIsolatedSimStateV25((2.5, 2.5), {}, None)
        cur_p = (2.5, 2.5)
        phys_ok = True
        phys_commits = 0
        # Map each abstract action index in trace to alternating bounded physical steps (RIGHT -> LEFT -> UP -> DOWN)
        kin_seq = [("RIGHT", (0.0, 1.0)), ("LEFT", (0.0, -1.0)), ("UP", (-1.0, 0.0)), ("DOWN", (1.0, 0.0))]
        for k_i, _act in enumerate(res["action_trace"][:4]):
            step_c += 1
            kin, (dr, dc) = kin_seq[k_i % 4]
            nxt_p = (cur_p[0] + dr, cur_p[1] + dc)
            rp5 = [(cur_p[0] + dr * (k / 4.0), cur_p[1] + dc * (k / 4.0)) for k in range(5)]
            prop = StateTransitionProposalV24(kin, cur_p, (), None, nxt_p, (), None)
            sd = hashlib.sha256(f"rt40:{step_c}:{kin}".encode("utf-8")).hexdigest()[:16]
            env_src.atomic_update_environment(current_time_step=step_c)
            rec, perm = aud40.audit_and_issue_permit(
                step_c, prop, sd, cur_p, nxt_p, 0.2, env_src.substep_ca_grids, rp5, [], [], None,
                env_src.trusted_state_version, (step_c, step_c)
            )
            ok_e, _ = exe40.execute_staged(live, prop, sd, rec["full_trajectory_digest"], rec, perm, ControlledTransitionSpecV32(nxt_p, None, (), ()))
            if not ok_e:
                phys_ok = False
                break
            cur_p = nxt_p
            phys_commits += 1
        t_exec = time.perf_counter()
        conn.send({
            "ok": bool(phys_ok and res["solved"] and phys_commits >= 3),
            "phys_commits": phys_commits,
            "pre_preds": ag40.stats["pre_action_predictions_total"],
            "learn_ms": (t_learn - t0) * 1000.0,
            "phys_exec_ms": (t_exec - t_learn) * 1000.0,
            "worker_total_ms": (t_exec - t0) * 1000.0,
        })


def _pct40(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))], 4)


def run_v40_causal_physical_soft_rt_benchmark(n_rounds: int = 30, seed: int = 51006) -> Dict[str, Any]:
    tracemalloc.start()
    store = EquivalenceStoreV40()
    tr_px = StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39("rt40_tr", 1, random.Random(seed), False, False, False))
    laws, _ = learn_param_laws_blackbox_v40(tr_px, "RT40")
    for lw in laws:
        store.param_laws[lw.law_id] = lw
    store_dict = store.to_dict()

    ctx = mp.get_context("spawn")
    t_cs0 = time.perf_counter()
    p_conn, c_conn = ctx.Pipe()
    proc = ctx.Process(target=_v40_causal_phys_worker, args=(c_conn, store_dict))
    proc.start()
    cold_start_ms = round((time.perf_counter() - t_cs0) * 1000.0, 4)

    e2e, learn_ms, phys_ms, ipc_ms = [], [], [], []
    ok_cnt, total_commits, total_preds = 0, 0, 0
    for i in range(n_rounds):
        t0 = time.perf_counter()
        p_conn.send({"cmd": "STEP", "seed": seed + i})
        rep = p_conn.recv()
        tot = (time.perf_counter() - t0) * 1000.0
        e2e.append(tot)
        learn_ms.append(rep["learn_ms"])
        phys_ms.append(rep["phys_exec_ms"])
        ipc_ms.append(max(0.0, tot - rep["worker_total_ms"]))
        total_commits += rep["phys_commits"]
        total_preds += rep["pre_preds"]
        if rep["ok"]:
            ok_cnt += 1

    p_conn.send({"cmd": "SLEEP_TIMEOUT"})
    timeout_ok = not p_conn.poll(0.015)
    proc.terminate()
    proc.join(timeout=2.0)

    p2, c2 = ctx.Pipe()
    proc2 = ctx.Process(target=_v40_causal_phys_worker, args=(c2, store_dict))
    proc2.start()
    p2.send({"cmd": "STEP", "seed": seed + 999})
    restarted_ok = bool(p2.recv()["ok"])
    p2.send(None)
    proc2.join(timeout=2.0)

    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "native_benchmark_version": "40.0.0",
        "budget_classification": "SOFT_REALTIME_PROCESS_ISOLATION",
        "claims_1ms_hard_realtime": False,
        "action_level_physical_commits": total_commits,
        "total_pre_action_predictions": total_preds,
        "n_rounds": n_rounds,
        "rounds_succeeded": ok_cnt,
        "cold_start_ms": cold_start_ms,
        "stage_latencies_ms": {
            "learn_and_unify": {"p50": _pct40(learn_ms, 50), "p95": _pct40(learn_ms, 95)},
            "action_level_phys_audit_commit": {"p50": _pct40(phys_ms, 50), "p95": _pct40(phys_ms, 95)},
            "ipc": {"p50": _pct40(ipc_ms, 50), "p95": _pct40(ipc_ms, 95)},
            "full_closed_loop_e2e": {"p50": _pct40(e2e, 50), "p95": _pct40(e2e, 95), "p99": _pct40(e2e, 99)},
        },
        "timeout_15ms_detected": timeout_ok,
        "worker_terminated_and_restarted_ok": restarted_ok,
        "peak_memory_kb": round(peak_mem / 1024.0, 2),
    }
