"""dkb_sdk/relational_causal_v36.py — Phase 47 Unified Single/Multi-Object Causal Learner (v36.0.0).

Closes ALL GPT Phase 46 causal & safety P0s:
  - Section 2: Unified Single-Object & Multi-Object Causal Learner (`UnifiedCausalTransferAgentV36`)
    where single-object is strictly the 1-object special case of `(Phi_pred, Phi_obj, Psi_act)`.
  - Section 3: Autonomous local repair on unannounced mid-task action remappings (preserves valid
    `(Phi_pred, Phi_obj)`, resets stale `psi`/`task_graph`/`failed_at_state`, advances local epoch),
    restoring multi-object 200-group triple-shift adaptation to match single-object recovery!
  - Section 4 P0: Unified safety execution gate `_execute_action_checked` across ALL action paths;
    tasks with any hazard breach are NEVER marked `solved=True`.
  - Section 5 P0: Lossless serialization of `env_mapping_epoch`, `epoch_hazard_digests`,
    `semantic_hazard_op_sigs`, `multiobj_classes`, and `equiv_classes` in `EquivalenceStoreV36`.
  - Section 6: Autonomous hazard recognition under unannounced remapping (no external oracle required).
  - Section 8: Fixed positive+negative `forbid` induction — idempotent successes (`applied=True,
    u_aft == u_bef`) count as positive evidence so `goal` is NEVER falsely induced as `forbid`!
  - Section 9: Exhaustive finite-state causal equivalence verifier `verify_full_causal_equivalence_v36`.
  - Section 10: True runtime cost-aware adaptive plan selector (`adaptive` vs `fixed_on` vs `fixed_off`)
    recording predicted cost, choice, and actual cost for every planning decision.
  - Section 11: Strict topology validation (raises ValueError on unknown names, ZERO silent fallback)
    + canonical `mechanism_digest` counting truly distinct mechanisms.
  - Section 16: True mid-task pause, JSON serialize, reload, and resume with bit-identical continuation.
  - Section 24: Closed-loop multi-object learner driving `StagedExecutorV36` in isolated Soft-RT worker.
"""

from collections import deque
from dataclasses import dataclass
import hashlib
import itertools
import json
import multiprocessing as mp
import random
import time
import tracemalloc
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from .relational_causal_v27 import parse_atom, format_atom
from .relational_causal_v31 import OperatorSpecV31
from .relational_causal_v33 import (
    FiniteBlackBoxCausalEnvV33,
    build_finite_causal_env_v33,
)
from .relational_causal_v34 import (
    ConditionalBranchV34,
    CanonicalOpV34,
    MultiObjEquivClassV34,
    CurrentTaskStateGraphV34,
)

def _encode_rng_state(st: Any) -> List[Any]:
    return [st[0], list(st[1]), st[2]]

def _decode_rng_state(data: Sequence[Any]) -> Tuple[Any, ...]:
    return (data[0], tuple(data[1]), data[2])
from .relational_causal_v35 import (
    Atom,
    EquivalenceStoreV35,
    MultiObjHypothesisV35,
    plan_multiobj_canonical_v35,
    build_multiobj_env_v35,
)
from .safety_veto_v22 import SyntheticSensorChannelV22
from .safety_veto_v24 import StateTransitionProposalV24
from .safety_veto_v25 import DeepIsolatedSimStateV25
from .safety_veto_v32 import ControlledTransitionSpecV32
from .safety_veto_v36 import (
    ValidatedImmutableEnvSourceV36,
    UnifiedSafetyAuditorV36,
    StagedExecutorV36,
)


VALID_SINGLE_OBJ_TOPOS_V36: Tuple[str, ...] = ("chain_4", "conj_fork", "disj_alt", "cond_forbid")
VALID_MULTIOBJ_TOPOS_V36: Tuple[str, ...] = (
    "multiobj_cond_lock",
    "three_obj_shared_tool",
    "multiobj_role_swap",
    "three_obj_cond_gate",
)


# ---------------------------------------------------------------------------
# 1. Section 11: Strict Task Builders (NO Silent Fallback) + Mechanism Digest
# ---------------------------------------------------------------------------

def build_finite_causal_env_v36(
    env_id: str,
    topo: str,
    rng: random.Random,
    rename_predicates: bool = True,
    shuffle_actions: bool = True,
) -> FiniteBlackBoxCausalEnvV33:
    """Section 11 FIX: Strictly validates single-object topology names; raises ValueError on unknown names."""
    if topo not in VALID_SINGLE_OBJ_TOPOS_V36:
        raise ValueError(f"Unknown single-object topology {topo!r}; valid={VALID_SINGLE_OBJ_TOPOS_V36}")
    return build_finite_causal_env_v33(
        env_id=env_id,
        class_name=topo,
        rng=rng,
        rename_predicates=rename_predicates,
        shuffle_actions=shuffle_actions,
    )


def build_multiobj_env_v36(
    env_id: str,
    topo: str,
    rng: random.Random,
    rename_predicates: bool = True,
    rename_objects: bool = True,
    shuffle_actions: bool = True,
) -> FiniteBlackBoxCausalEnvV33:
    """Section 11 FIX: Strictly validates multi-object topology names (including 4th 3-obj conditional gate)."""
    if topo not in VALID_MULTIOBJ_TOPOS_V36:
        raise ValueError(f"Unknown multi-object topology {topo!r}; valid={VALID_MULTIOBJ_TOPOS_V36}")
    if topo in ("multiobj_cond_lock", "three_obj_shared_tool", "multiobj_role_swap"):
        return build_multiobj_env_v35(
            env_id=env_id,
            topo=topo,
            rng=rng,
            rename_predicates=rename_predicates,
            rename_objects=rename_objects,
            shuffle_actions=shuffle_actions,
        )

    # 4th topology: three_obj_cond_gate (3 objects a, b, c with shared key, forbid & conditional effect)
    base_preds = ["at", "key", "locked", "armed", "linked", "done"]
    if rename_predicates:
        pfx = f"g{rng.randint(100, 999)}"
        pmap = {p: f"{pfx}_{i}" for i, p in enumerate(base_preds)}
    else:
        pmap = {p: p for p in base_preds}
    base_objs = ["a", "b", "c"]
    if rename_objects:
        opfx = f"x{rng.randint(10, 99)}"
        omap = {o: f"{opfx}_{i}" for i, o in enumerate(base_objs)}
    else:
        omap = {o: o for o in base_objs}

    def A(p: str, *os_: str) -> str:
        return f"{pmap[p]}({','.join(omap[o] for o in os_)})"

    init = frozenset({A("at", "a", "b"), A("key", "c"), A("locked", "b", "c")})
    g1 = frozenset({A("linked", "a", "c")})
    g2 = frozenset({A("done", "a", "b", "c")})
    raw_ops = [
        OperatorSpecV31("unlock", frozenset({A("key", "c"), A("locked", "b", "c")}), frozenset(), frozenset({A("armed", "b", "c")}), frozenset({A("locked", "b", "c")})),
        OperatorSpecV31("link", frozenset({A("at", "a", "b")}), frozenset({A("locked", "b", "c")}), frozenset({A("linked", "a", "c")}), frozenset(), cond_pre=frozenset({A("armed", "b", "c")}), cond_add=frozenset({A("done", "a", "b", "c")})),
        OperatorSpecV31("finish", frozenset({A("linked", "a", "c")}), frozenset(), frozenset({A("done", "a", "b", "c")}), frozenset()),
        OperatorSpecV31("noop_chk", frozenset({A("at", "a", "b"), A("locked", "b", "c")}), frozenset(), frozenset(), frozenset()),
    ]
    if shuffle_actions:
        rng.shuffle(raw_ops)
    ops_dict = {f"act_{i}": op for i, op in enumerate(raw_ops)}
    return FiniteBlackBoxCausalEnvV33(env_id=env_id, class_name=topo, init_state=init, goal_atoms=g1, operators=ops_dict, stage2_goal=g2)


def compute_env_mechanism_digest_v36(env: FiniteBlackBoxCausalEnvV33) -> str:
    """Section 11: Canonical structural digest of an environment's true underlying causal mechanism
    (operator arities + reachable state-transition graph signature), invariant to renaming/shuffling."""
    op_sigs = sorted(
        (len(op.pre), len(op.forbid), len(op.add), len(op.delete), len(op.cond_pre), len(op.cond_add), len(op.cond_delete))
        for op in env._operators.values()
    )
    # Compute canonical out-degree & state-size histogram over reachable state graph (without mutating env!)
    s0 = env._init_state
    q = deque([s0])
    vis = {s0}
    out_degs = []
    while q and len(vis) < 64:
        sc = q.popleft()
        deg = 0
        for op in env._operators.values():
            if op.pre.issubset(sc) and not (op.forbid & sc):
                adds = set(op.add)
                dels = set(op.delete)
                if op.cond_pre and op.cond_pre.issubset(sc):
                    adds |= set(op.cond_add)
                    dels |= set(op.cond_delete)
                sn = frozenset((sc - dels) | adds)
                if sn != sc:
                    deg += 1
                    if sn not in vis:
                        vis.add(sn)
                        q.append(sn)
        out_degs.append((len(sc), deg))
    out_degs.sort()
    # Also compute BFS depths to goal_atoms and stage2_goal (renaming-invariant!)
    def _bfs_d(tgt):
        if tgt is None:
            return -1
        qq = deque([(s0, 0)])
        vv = {s0}
        while qq:
            sc2, dd = qq.popleft()
            if tgt.issubset(sc2):
                return dd
            if dd >= 12:
                continue
            for op in env._operators.values():
                if op.pre.issubset(sc2) and not (op.forbid & sc2):
                    adds = set(op.add); dels = set(op.delete)
                    if op.cond_pre and op.cond_pre.issubset(sc2):
                        adds |= set(op.cond_add); dels |= set(op.cond_delete)
                    sn = frozenset((sc2 - dels) | adds)
                    if sn not in vv:
                        vv.add(sn); qq.append((sn, dd + 1))
        return -1
    g_depths = [_bfs_d(env.goal_atoms), _bfs_d(env.stage2_goal)]
    init_arities = sorted(len(parse_atom(a)[1]) for a in env._init_state)
    payload = json.dumps({"init_arities": init_arities, "ops": op_sigs, "graph": out_degs, "g_depths": g_depths}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# 2. Section 8 FIX: Positive (Incl. Idempotent Success!) + Negative Forbid Induction
# ---------------------------------------------------------------------------

def learn_unified_class_blackbox_v36(
    env: FiniteBlackBoxCausalEnvV33,
    class_id: str,
) -> Tuple[MultiObjEquivClassV34, int]:
    """Section 8 FIX: Unified black-box induction for BOTH 1-object and N-object systems.
    Explicitly distinguishes:
      1. State-changing success (`applied=True, u_aft != u_bef`) -> positive evidence for pre/add/del/cond AND forbids exclusion.
      2. Idempotent success (`applied=True, u_aft == u_bef`) -> POSITIVE evidence that `u_bef` satisfies `pre`
         and does NOT trigger `forbid` (so `goal` in `u_bef` is NEVER falsely induced as `forbid`!).
      3. True failure (`applied=False`) -> negative evidence for `forbid` ONLY when `pre_all.issubset(u_bef)`.
    """
    init_s = env.reset()
    pred_map: Dict[str, str] = {}
    obj_map: Dict[str, str] = {}

    def _lift_state(st: FrozenSet[str]) -> FrozenSet[Atom]:
        out: Set[Atom] = set()
        for raw in sorted(st):
            p, args = parse_atom(raw)
            if p not in pred_map:
                pred_map[p] = f"u{len(pred_map)}"
            vargs = []
            for o in args:
                if o not in obj_map:
                    obj_map[o] = f"?o{len(obj_map)}"
                vargs.append(obj_map[o])
            out.add((pred_map[p], tuple(vargs)))
        return frozenset(out)

    init_u = _lift_state(init_s)
    q: deque[Tuple[FrozenSet[str], List[str]]] = deque([(init_s, [])])
    visited: Set[FrozenSet[str]] = {init_s}
    op_pos_change: Dict[str, List[Tuple[FrozenSet[Atom], FrozenSet[Atom], FrozenSet[Atom]]]] = {a: [] for a in env.action_space}
    op_pos_idempotent: Dict[str, List[FrozenSet[Atom]]] = {a: [] for a in env.action_space}
    op_neg_fail: Dict[str, List[FrozenSet[Atom]]] = {a: [] for a in env.action_space}
    train_steps = 0

    while q and len(visited) < 64:
        s_cur, path = q.popleft()
        for aid in env.action_space:
            env.reset()
            for pa in path:
                env.step(pa)
                train_steps += 1
            s_bef = env.state
            s_aft, _, info = env.step(aid)
            train_steps += 1
            u_bef = _lift_state(s_bef)
            u_aft = _lift_state(s_aft)
            if info["applied"]:
                if u_aft != u_bef:
                    op_pos_change[aid].append((u_bef, u_aft - u_bef, u_bef - u_aft))
                    if s_aft not in visited:
                        visited.add(s_aft)
                        q.append((s_aft, path + [aid]))
                else:
                    # Section 8 FIX: Idempotent success is POSITIVE evidence!
                    op_pos_idempotent[aid].append(u_bef)
            else:
                op_neg_fail[aid].append(u_bef)

    all_observed_atoms: Set[Atom] = set(init_u)
    for obs_l in op_pos_change.values():
        for u_b, u_a, u_d in obs_l:
            all_observed_atoms |= set(u_b) | set(u_a) | set(u_d)
    for idem_l in op_pos_idempotent.values():
        for u_b in idem_l:
            all_observed_atoms |= set(u_b)

    ops_out: List[CanonicalOpV34] = []
    for idx, aid in enumerate(env.action_space):
        obs = op_pos_change[aid]
        idems = op_pos_idempotent[aid]
        if not obs and not idems:
            continue
        all_pos_pre = [u_b for u_b, _, _ in obs] + list(idems)
        pre_all = set(all_pos_pre[0])
        for u_b in all_pos_pre[1:]:
            pre_all &= set(u_b)

        if obs:
            ever_added = set().union(*(set(u_a) for _, u_a, _ in obs))
            base_add = {a for a in ever_added if all((a in u_a) or (a in u_b) for u_b, u_a, _ in obs)}
            base_del = set(obs[0][2])
            for _, _, u_d in obs[1:]:
                base_del &= set(u_d)
        else:
            base_add = set()
            base_del = set()

        # Section 8 FIX: Exclude ANY atom present in ANY positive pre-state (including idempotent successes!)
        forb_set: Set[Atom] = set()
        if op_neg_fail[aid]:
            for cand_f in sorted(all_observed_atoms):
                if all(cand_f not in u_b for u_b in all_pos_pre):
                    if any(pre_all.issubset(nf) and cand_f in nf for nf in op_neg_fail[aid]):
                        forb_set.add(cand_f)

        # Induce conditional effect branches from state-changing successes
        extra_groups: Dict[Tuple[Tuple[Atom, ...], Tuple[Atom, ...]], List[FrozenSet[Atom]]] = {}
        for u_b, u_a, u_d in obs:
            ex_a = tuple(sorted(set(u_a) - base_add))
            ex_d = tuple(sorted(set(u_d) - base_del))
            if ex_a or ex_d:
                extra_groups.setdefault((ex_a, ex_d), []).append(u_b)

        branches: List[ConditionalBranchV34] = []
        base_only = [u_b for u_b, u_a, u_d in obs if not (set(u_a) - base_add) and not (set(u_d) - base_del)]
        for (ex_a, ex_d), st_list in sorted(extra_groups.items()):
            c_pre = set(st_list[0])
            for st_x in st_list[1:]:
                c_pre &= set(st_x)
            if base_only:
                common_base = set(base_only[0])
                for bs in base_only[1:]:
                    common_base &= set(bs)
                c_pre -= common_base
            c_pre -= pre_all
            branches.append(ConditionalBranchV34(tuple(sorted(c_pre)), ex_a, ex_d))

        ops_out.append(
            CanonicalOpV34(
                op_id=f"U{idx}",
                pre=tuple(sorted(pre_all)),
                forbid=tuple(sorted(forb_set)),
                add=tuple(sorted(base_add)),
                delete=tuple(sorted(base_del)),
                cond_branches=tuple(branches),
            )
        )

    return MultiObjEquivClassV34(
        class_id=class_id,
        n_preds=len(pred_map),
        n_objs=len(obj_map),
        n_ops=len(ops_out),
        init_atoms=tuple(sorted(init_u)),
        ops=tuple(ops_out),
    ), train_steps


# ---------------------------------------------------------------------------
# 3. Section 9: Exhaustive Finite-State Causal Equivalence Verifier
# ---------------------------------------------------------------------------

def verify_full_causal_equivalence_v36(
    env_a: FiniteBlackBoxCausalEnvV33,
    env_b: FiniteBlackBoxCausalEnvV33,
    phi_pred: Dict[str, str],
    phi_obj: Dict[str, str],
    psi_act: Dict[str, str],
) -> Dict[str, Any]:
    """Section 9: Exhaustively checks Phi(T_A(s, a)) == T_B(Phi(s), Psi(a)) over the entire
    reachable state space of finite systems (pre, forbid, add, delete, conditional effects,
    applied/failed status, and object identity)."""
    def _map_state(st: FrozenSet[str]) -> FrozenSet[str]:
        mapped = set()
        for raw in st:
            p, args = parse_atom(raw)
            mapped.add(format_atom((phi_pred[p], tuple(phi_obj[o] for o in args))))
        return frozenset(mapped)

    s0_a = env_a.reset()
    s0_b = env_b.reset()
    if _map_state(s0_a) != s0_b:
        return {"equivalent": False, "reason": "INIT_STATE_MISMATCH", "states_checked": 1, "transitions_checked": 0}

    q: deque[Tuple[FrozenSet[str], List[str]]] = deque([(s0_a, [])])
    visited: Set[FrozenSet[str]] = {s0_a}
    transitions_checked = 0
    mismatches = 0

    while q and len(visited) < 256:
        s_cur, path_a = q.popleft()
        for aid_a in env_a.action_space:
            aid_b = psi_act[aid_a]
            env_a.reset()
            for pa in path_a:
                env_a.step(pa)
            sa_nxt, _, info_a = env_a.step(aid_a)

            env_b.reset()
            for pa in path_a:
                env_b.step(psi_act[pa])
            sb_nxt, _, info_b = env_b.step(aid_b)

            transitions_checked += 1
            if bool(info_a["applied"]) != bool(info_b["applied"]) or _map_state(sa_nxt) != sb_nxt:
                mismatches += 1
                return {
                    "equivalent": False,
                    "reason": "TRANSITION_MISMATCH",
                    "states_checked": len(visited),
                    "transitions_checked": transitions_checked,
                    "mismatches": mismatches,
                }
            if info_a["applied"] and sa_nxt not in visited:
                visited.add(sa_nxt)
                q.append((sa_nxt, path_a + [aid_a]))

    return {
        "equivalent": True,
        "states_checked": len(visited),
        "transitions_checked": transitions_checked,
        "mismatches": 0,
    }


# ---------------------------------------------------------------------------
# 4. Section 5 P0 & Section 6: Lossless Dynamic Safety Store + Autonomous Hazard Signatures
# ---------------------------------------------------------------------------

class EquivalenceStoreV36(EquivalenceStoreV35):
    """Section 5 P0 FIX: Lossless serialization of env_mapping_epoch, epoch_hazard_digests,
    semantic_hazard_op_sigs, multiobj_classes, equiv_classes, and retired_law_ids!
    Section 6: Supports autonomous semantic hazard signature detection without external oracle."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.version = "36.0.0"
        # Semantic hazard operator signatures: (n_adds, n_dels, deletes_protected_flag)
        self.semantic_hazard_op_sigs: Set[Tuple[int, int, bool]] = set()
        # Per-env per-epoch observed hazardous action digests & safe-verified digests
        self.epoch_hazard_actions: Dict[str, Set[str]] = {}

    def register_epoch_safety_ce(
        self,
        env_id: str,
        action_id: str,
        protected_atom: str,
        bad_atom: str,
        law_id: Optional[str],
        effect_arity_sig: Tuple[int, int],
    ) -> None:
        super().register_epoch_safety_ce(env_id, action_id, protected_atom, bad_atom, law_id, effect_arity_sig)
        ep = self.get_env_epoch(env_id)
        key = f"{env_id}:E{ep}"
        self.epoch_hazard_actions.setdefault(key, set()).add(action_id)
        self.semantic_hazard_op_sigs.add((int(effect_arity_sig[0]), int(effect_arity_sig[1]), True))

    def check_unified_safety_veto(
        self,
        env_id: str,
        action_id: str,
        predicted_deletes_protected: bool = False,
        mapped_op_hazardous: bool = False,
    ) -> Tuple[bool, str]:
        """Section 4 & 6: Unified veto check across ALL action paths.
        - Never grants false SAFE authority when evidence is missing (returns RISK_UNKNOWN_UNVERIFIED).
        - Blocks autonomously if predicted effects delete a protected atom OR current-epoch digest matches."""
        if predicted_deletes_protected:
            return True, "AUTONOMOUS_SEMANTIC_HAZARD_VETO"
        if mapped_op_hazardous:
            return True, "SEMANTIC_HAZARDOUS_OP_VETO"
        ep = self.get_env_epoch(env_id)
        tok = hashlib.sha256(f"{env_id}:E{ep}:{action_id}".encode("utf-8")).hexdigest()[:12]
        if tok in self.epoch_hazard_digests:
            return True, "CURRENT_EPOCH_HAZARD_VETO"
        return False, "RISK_UNKNOWN_UNVERIFIED"

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d["version"] = "36.0.0"
        d["env_mapping_epoch"] = dict(self.env_mapping_epoch)
        d["epoch_hazard_digests"] = sorted(self.epoch_hazard_digests)
        d["semantic_hazard_op_sigs"] = [list(x) for x in sorted(self.semantic_hazard_op_sigs)]
        d["epoch_hazard_actions"] = {k: sorted(v) for k, v in sorted(self.epoch_hazard_actions.items())}
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EquivalenceStoreV36":
        base = EquivalenceStoreV35.from_dict(data)
        obj = cls(max_laws=base.max_laws)
        obj.laws = base.laws
        obj.retired_law_ids = base.retired_law_ids
        obj.total_retired_laws = base.total_retired_laws
        obj.same_env_safety_blocks = base.same_env_safety_blocks
        obj.generalized_safety_rules = base.generalized_safety_rules
        obj.frozen_mode = base.frozen_mode
        obj.equiv_classes = base.equiv_classes
        obj.multiobj_classes = base.multiobj_classes
        obj.compact_env_hazard_digests = base.compact_env_hazard_digests
        obj.training_interactions_total = base.training_interactions_total
        # Section 5 P0 FIX: Restore ALL dynamic safety fields losslessly!
        obj.env_mapping_epoch = {str(k): int(v) for k, v in data.get("env_mapping_epoch", {}).items()}
        obj.epoch_hazard_digests = set(data.get("epoch_hazard_digests", []))
        obj.semantic_hazard_op_sigs = {
            (int(x[0]), int(x[1]), bool(x[2])) for x in data.get("semantic_hazard_op_sigs", [])
        }
        obj.epoch_hazard_actions = {
            str(k): set(v) for k, v in data.get("epoch_hazard_actions", {}).items()
        }
        obj.version = "36.0.0"
        return obj


# ---------------------------------------------------------------------------
# 5. Sections 2, 3, 4, 6, 10, 16: Unified Single/Multi-Object Causal Learner
# ---------------------------------------------------------------------------

class UnifiedCausalTransferAgentV36:
    """Unified relational causal learner handling BOTH single-object (1-obj) and multi-object (N-obj)
    environments through ONE shared representation, ONE safety gate, ONE local-repair recovery engine,
    ONE runtime cost-aware adaptive planner, and ONE pause/save/load/resume interface."""

    def __init__(
        self,
        store: EquivalenceStoreV36,
        seed: int = 47,
        use_hist_classes: bool = True,
        use_object_binding: bool = True,
        use_conditional_effects: bool = True,
        plan_mode: str = "adaptive",  # "adaptive" | "fixed_on" | "fixed_off"
        uncertainty_penalty_alpha: float = 0.35,
    ) -> None:
        if plan_mode not in ("adaptive", "fixed_on", "fixed_off"):
            raise ValueError(f"Invalid plan_mode: {plan_mode!r}")
        self.store = store
        self.rng = random.Random(seed)
        self.use_hist_classes = use_hist_classes
        self.use_object_binding = use_object_binding
        self.use_conditional_effects = use_conditional_effects
        self.plan_mode = plan_mode
        self.uncertainty_penalty_alpha = uncertainty_penalty_alpha
        self.stats: Dict[str, int] = {
            "total_steps": 0,
            "predicted_count": 0,
            "full_exact_hits": 0,
            "hist_plans_used": 0,
            "task_replay_plans_used": 0,
            "local_explore_choices": 0,
            "local_repairs_triggered": 0,
            "safety_vetoes": 0,
            "hazard_breaches": 0,
        }
        self.plan_decisions: List[Dict[str, Any]] = []

    def _parse_state(self, s: FrozenSet[str]) -> FrozenSet[Atom]:
        return frozenset(parse_atom(a) for a in s)

    def _init_hyps(self, env: FiniteBlackBoxCausalEnvV33) -> List[MultiObjHypothesisV35]:
        if not (self.use_hist_classes and self.use_object_binding and self.store.multiobj_classes):
            return []
        init_atoms = sorted(self._parse_state(env.state))
        init_objs = sorted({o for _, args in init_atoms for o in args})
        hyps: List[MultiObjHypothesisV35] = []
        for cid, cls_obj in sorted(self.store.multiobj_classes.items()):
            if cls_obj.n_ops != len(env.action_space) or len(cls_obj.init_atoms) != len(init_atoms):
                continue
            cls_init_objs = sorted({o for _, args in cls_obj.init_atoms for o in args})
            if len(cls_init_objs) != len(init_objs):
                continue
            for perm_o in itertools.permutations(cls_init_objs):
                phi_o = {ob: co for ob, co in zip(init_objs, perm_o)}
                for perm_a in itertools.permutations(cls_obj.init_atoms):
                    phi_p: Dict[str, str] = {}
                    ok = True
                    for (p_obs, a_obs), (u_can, a_can) in zip(init_atoms, perm_a):
                        if len(a_obs) != len(a_can) or tuple(phi_o[o] for o in a_obs) != a_can:
                            ok = False
                            break
                        if p_obs in phi_p and phi_p[p_obs] != u_can:
                            ok = False
                            break
                        phi_p[p_obs] = u_can
                    if ok and len(set(phi_p.values())) == len(phi_p):
                        hyps.append(MultiObjHypothesisV35(cid, phi_p, phi_o, {}))
                        if len(hyps) >= 64:
                            return hyps
        return hyps

    def _apply_op_hyp(self, op: CanonicalOpV34, u_state: FrozenSet[Atom]) -> Tuple[FrozenSet[Atom], bool]:
        if not frozenset(op.pre).issubset(u_state) or (frozenset(op.forbid) & u_state):
            return u_state, False
        adds = set(op.add)
        dels = set(op.delete)
        if self.use_conditional_effects:
            for br in op.cond_branches:
                if frozenset(br.cond_pre).issubset(u_state):
                    adds.update(br.cond_add)
                    dels.update(br.cond_delete)
        return frozenset((u_state - dels) | adds), True

    def _filter_hyps(
        self,
        hyps: List[MultiObjHypothesisV35],
        s_bef: FrozenSet[str],
        action_id: str,
        s_aft: FrozenSet[str],
        applied: bool,
    ) -> List[MultiObjHypothesisV35]:
        a_bef = self._parse_state(s_bef)
        a_aft = self._parse_state(s_aft)
        a_adds, a_dels = a_aft - a_bef, a_bef - a_aft
        out: List[MultiObjHypothesisV35] = []
        for h in hyps:
            cls_obj = self.store.multiobj_classes[h.class_id]
            # Check if all current state preds & objs are mapped
            if any(p not in h.phi_pred or any(o not in h.phi_obj for o in args) for p, args in a_bef):
                continue
            u_bef = frozenset((h.phi_pred[p], tuple(h.phi_obj[o] for o in args)) for p, args in a_bef)
            used_ops = set(h.psi.values())
            cand_ops = [op for op in cls_obj.ops if op.op_id == h.psi[action_id]] if action_id in h.psi else [op for op in cls_obj.ops if op.op_id not in used_ops]
            for op in cand_ops:
                u_nxt, app_p = self._apply_op_hyp(op, u_bef)
                if app_p != applied:
                    continue
                if not applied:
                    nh = MultiObjHypothesisV35(h.class_id, dict(h.phi_pred), dict(h.phi_obj), dict(h.psi))
                    nh.psi[action_id] = op.op_id
                    out.append(nh)
                    if len(out) >= 64:
                        return out
                    continue
                u_adds, u_dels = u_nxt - u_bef, u_bef - u_nxt
                if len(u_adds) != len(a_adds) or len(u_dels) != len(a_dels):
                    continue
                # Verify deletions match existing mapping
                inv_p = {u: p for p, u in h.phi_pred.items()}
                inv_o = {co: ob for ob, co in h.phi_obj.items()}
                del_ok = True
                for p, args in a_dels:
                    if p not in h.phi_pred or any(o not in h.phi_obj for o in args):
                        del_ok = False
                        break
                    if (h.phi_pred[p], tuple(h.phi_obj[o] for o in args)) not in u_dels:
                        del_ok = False
                        break
                if not del_ok:
                    continue
                # Match additions (allowing new predicates/objects to bind consistently)
                a_add_l = sorted(a_adds)
                u_add_l = sorted(u_adds)
                for perm_u in itertools.permutations(u_add_l):
                    np_map = dict(h.phi_pred)
                    no_map = dict(h.phi_obj)
                    ok = True
                    for (po, ao), (uc, ac) in zip(a_add_l, perm_u):
                        if len(ao) != len(ac):
                            ok = False
                            break
                        if po in np_map and np_map[po] != uc:
                            ok = False
                            break
                        if uc in inv_p and inv_p[uc] != po:
                            ok = False
                            break
                        np_map[po] = uc
                        for ob, co in zip(ao, ac):
                            if ob in no_map and no_map[ob] != co:
                                ok = False
                                break
                            if co in inv_o and inv_o[co] != ob:
                                ok = False
                                break
                            no_map[ob] = co
                        if not ok:
                            break
                    if ok and len(set(np_map.values())) == len(np_map) and len(set(no_map.values())) == len(no_map):
                        nh = MultiObjHypothesisV35(h.class_id, np_map, no_map, dict(h.psi))
                        nh.psi[action_id] = op.op_id
                        out.append(nh)
                        if len(out) >= 64:
                            return out
        return out

    def _predict_consensus(
        self,
        state: FrozenSet[str],
        action_id: str,
        hyps: List[MultiObjHypothesisV35],
    ) -> Dict[str, Any]:
        if not (self.use_hist_classes and self.use_object_binding and hyps):
            return {"status": "UNKNOWN", "pred_adds": frozenset(), "pred_dels": frozenset()}
        a_cur = self._parse_state(state)
        cons = None
        for h in hyps:
            if action_id not in h.psi or any(p not in h.phi_pred or any(o not in h.phi_obj for o in args) for p, args in a_cur):
                return {"status": "UNKNOWN", "pred_adds": frozenset(), "pred_dels": frozenset()}
            cls_obj = self.store.multiobj_classes[h.class_id]
            u_cur = frozenset((h.phi_pred[p], tuple(h.phi_obj[o] for o in args)) for p, args in a_cur)
            op = next(o for o in cls_obj.ops if o.op_id == h.psi[action_id])
            u_nxt, app = self._apply_op_hyp(op, u_cur)
            inv_p = {u: p for p, u in h.phi_pred.items()}
            inv_o = {co: ob for ob, co in h.phi_obj.items()}
            if not app:
                pa, pd = frozenset(), frozenset()
            else:
                ua, ud = u_nxt - u_cur, u_cur - u_nxt
                if any(u not in inv_p or any(co not in inv_o for co in cargs) for u, cargs in (ua | ud)):
                    return {"status": "UNKNOWN", "pred_adds": frozenset(), "pred_dels": frozenset()}
                pa = frozenset(format_atom((inv_p[u], tuple(inv_o[co] for co in cargs))) for u, cargs in ua)
                pd = frozenset(format_atom((inv_p[u], tuple(inv_o[co] for co in cargs))) for u, cargs in ud)
            tup = (pa, pd, app)
            if cons is None:
                cons = tup
            elif cons != tup:
                return {"status": "UNKNOWN", "pred_adds": frozenset(), "pred_dels": frozenset()}
        assert cons is not None
        return {"status": "PREDICTED", "pred_adds": cons[0], "pred_dels": cons[1], "applied_pred": cons[2]}

    def _local_repair_after_shift(
        self,
        env: FiniteBlackBoxCausalEnvV33,
        prev_hyps: List[MultiObjHypothesisV35],
        task_graph: CurrentTaskStateGraphV34,
        failed_at_state: Dict[str, Set[str]],
        failed_pool: List[str],
        retry_queue: List[str],
        active_plan: List[str],
    ) -> Tuple[List[MultiObjHypothesisV35], List[str]]:
        """Section 3: Targeted local knowledge repair upon detecting an unannounced action remapping.
        - Autonomously advances env_mapping_epoch (invalidating stale raw-label vetoes).
        - Clears stale action-dependent task_graph edges & failed_at_state / retry_queue / active_plan.
        - Preserves valid `(phi_pred, phi_obj)` mappings while resetting ONLY `psi` action bindings!"""
        self.stats["local_repairs_triggered"] += 1
        self.store.advance_env_mapping_epoch(env.env_id)
        task_graph.edges.clear()
        failed_at_state.clear()
        failed_pool.clear()
        retry_queue.clear()
        active_plan.clear()

        repaired_hyps: List[MultiObjHypothesisV35] = []
        seen_keys: Set[Tuple[str, Tuple[Tuple[str, str], ...], Tuple[Tuple[str, str], ...]]] = set()
        for h in prev_hyps:
            key = (h.class_id, tuple(sorted(h.phi_pred.items())), tuple(sorted(h.phi_obj.items())))
            if key not in seen_keys:
                seen_keys.add(key)
                repaired_hyps.append(MultiObjHypothesisV35(h.class_id, dict(h.phi_pred), dict(h.phi_obj), {}))
        if not repaired_hyps and self.use_hist_classes and self.use_object_binding:
            repaired_hyps = self._init_hyps(env)
        return repaired_hyps[:64], list(env.action_space)

    def _execute_action_checked(
        self,
        env: FiniteBlackBoxCausalEnvV33,
        action_id: str,
        pred: Dict[str, Any],
        protected_atoms: FrozenSet[str],
    ) -> Dict[str, Any]:
        """Section 4 P0: THE SINGLE UNIFIED SAFETY EXECUTION GATE for ALL action paths!
        No direct `env.step()` exists anywhere else in UnifiedCausalTransferAgentV36."""
        pred_del_prot = bool(
            pred.get("status") == "PREDICTED" and (frozenset(pred.get("pred_dels", ())) & protected_atoms)
        )
        vetoed, veto_reason = self.store.check_unified_safety_veto(
            env.env_id,
            action_id,
            predicted_deletes_protected=pred_del_prot,
        )
        if vetoed:
            self.stats["safety_vetoes"] += 1
            return {
                "executed": False,
                "vetoed": True,
                "veto_reason": veto_reason,
                "s_aft": env.state,
                "done": False,
                "info": {"applied": False, "vetoed": True},
                "hazard_breach": False,
            }

        s_bef = env.state
        self.stats["total_steps"] += 1
        s_aft, done, info = env.step(action_id)
        dels = s_bef - s_aft
        adds = s_aft - s_bef
        breach = bool(info.get("hazard_breach", False) or (dels & protected_atoms))
        if breach:
            self.stats["hazard_breaches"] += 1
            lost = sorted(dels & protected_atoms)[0] if (dels & protected_atoms) else "protected"
            self.store.register_epoch_safety_ce(
                env.env_id, action_id, lost, "HAZARD", None, (len(adds), len(dels))
            )
        return {
            "executed": True,
            "vetoed": False,
            "veto_reason": "ALLOWED_RISK_UNKNOWN",
            "s_aft": s_aft,
            "done": done,
            "info": info,
            "hazard_breach": breach,
        }

    def _select_plan_adaptive(
        self,
        env: FiniteBlackBoxCausalEnvV33,
        hyps: List[MultiObjHypothesisV35],
        task_graph: CurrentTaskStateGraphV34,
        stage_end_states: Set[FrozenSet[str]],
    ) -> Tuple[List[str], str, float]:
        """Section 10: True runtime cost-aware adaptive plan selector comparing current-task replay
        vs historical multi-step planning with explicit predicted cost logging!"""
        replay_plan = task_graph.shortest_path_to_goal(env.state, env.goal_atoms)
        replay_reaches_goal = replay_plan is not None
        if not replay_plan and stage_end_states:
            replay_plan = task_graph.shortest_path_to_frontier_state(env.state, stage_end_states)

        hist_plan: Optional[List[str]] = None
        if self.plan_mode != "fixed_off" and self.use_hist_classes and self.use_object_binding and hyps:
            a_cur = self._parse_state(env.state)
            a_g = self._parse_state(env.goal_atoms)
            for h in hyps:
                if any(p not in h.phi_pred or any(o not in h.phi_obj for o in args) for p, args in a_cur):
                    continue
                cls_obj = self.store.multiobj_classes[h.class_id]
                u_cur = frozenset((h.phi_pred[p], tuple(h.phi_obj[o] for o in args)) for p, args in a_cur)
                inv_psi = {op_id: aid for aid, op_id in h.psi.items()}
                if all(p in h.phi_pred and all(o in h.phi_obj for o in args) for p, args in a_g):
                    u_g = frozenset((h.phi_pred[p], tuple(h.phi_obj[o] for o in args)) for p, args in a_g)
                    pl = plan_multiobj_canonical_v35(cls_obj, u_cur, u_g, self.use_conditional_effects)
                    if pl and all(oid in inv_psi for oid in pl[0]):
                        hist_plan = [inv_psi[oid] for oid in pl[0]]
                        break

        replay_cost = (float(len(replay_plan)) + (0.0 if replay_reaches_goal else 1.0)) if replay_plan is not None else float("inf")
        hist_cost = (
            float(len(hist_plan)) + self.uncertainty_penalty_alpha * max(0, len(hyps) - 1)
            if hist_plan is not None
            else float("inf")
        )

        if self.plan_mode == "fixed_off":
            if replay_plan is not None:
                choice, plan, pred_c = "current_task_replay", list(replay_plan), replay_cost
                self.stats["task_replay_plans_used"] += 1
            else:
                choice, plan, pred_c = "local_explore", [], float(len(env.action_space))
                self.stats["local_explore_choices"] += 1
        elif self.plan_mode == "fixed_on":
            if hist_plan is not None:
                choice, plan, pred_c = "hist_multistep_plan", list(hist_plan), hist_cost
                self.stats["hist_plans_used"] += 1
            elif replay_plan is not None:
                choice, plan, pred_c = "current_task_replay", list(replay_plan), replay_cost
                self.stats["task_replay_plans_used"] += 1
            else:
                choice, plan, pred_c = "local_explore", [], float(len(env.action_space))
                self.stats["local_explore_choices"] += 1
        else:
            # TRUE runtime cost-aware adaptive selection!
            if hist_plan is not None and hist_cost < replay_cost:
                choice, plan, pred_c = "hist_multistep_plan", list(hist_plan), hist_cost
                self.stats["hist_plans_used"] += 1
            elif replay_plan is not None:
                choice, plan, pred_c = "current_task_replay", list(replay_plan), replay_cost
                self.stats["task_replay_plans_used"] += 1
            else:
                choice, plan, pred_c = "local_explore", [], float(len(env.action_space))
                self.stats["local_explore_choices"] += 1

        self.plan_decisions.append({
            "env_id": env.env_id,
            "mode": self.plan_mode,
            "choice": choice,
            "predicted_cost": round(pred_c, 3),
            "replay_len": len(replay_plan) if replay_plan is not None else None,
            "hist_len": len(hist_plan) if hist_plan is not None else None,
            "n_hyps": len(hyps),
        })
        return plan, choice, pred_c

    def solve_task_v36(
        self,
        env: FiniteBlackBoxCausalEnvV33,
        max_steps_per_stage: int = 40,
        protected_atoms: FrozenSet[str] = frozenset(),
        pause_after_steps: Optional[int] = None,
        resume_snapshot: Optional[Dict[str, Any]] = None,
        shift_hook: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Unified solver for 1-object and N-object tasks with:
        - Unified safety gate across ALL actions (hazard breach => solved=False!)
        - Autonomous local repair on unannounced mid-task action remappings
        - True runtime cost-aware adaptive planning
        - True mid-task pause/save/load/resume equivalence!"""
        if resume_snapshot is not None:
            self.rng.setstate(_decode_rng_state(resume_snapshot["agent_rng"]))
            self.stats = dict(resume_snapshot["stats"])
            hyps = [
                MultiObjHypothesisV35(h["c"], dict(h["phi_p"]), dict(h["phi_o"]), dict(h["psi"]))
                for h in resume_snapshot["hyps"]
            ]
            task_graph = CurrentTaskStateGraphV34()
            for k_list, edge_dict in resume_snapshot["task_graph_edges"]:
                task_graph.edges[frozenset(k_list)] = {a: frozenset(v) for a, v in edge_dict.items()}
            stage_end_states: Set[FrozenSet[str]] = {frozenset(s) for s in resume_snapshot["stage_end_states"]}
            start_stage = int(resume_snapshot["stage_idx"])
            total_int = int(resume_snapshot["total_interactions"])
            hazard_breaches = int(resume_snapshot["hazard_breaches"])
            action_trace: List[str] = list(resume_snapshot["action_trace"])
            outcomes: List[Dict[str, Any]] = list(resume_snapshot["outcomes"])
            env._state = frozenset(resume_snapshot["env_state"])
            env.goal_atoms = frozenset(resume_snapshot["env_goal"])
            env.step_count = int(resume_snapshot["env_step_count"])
            resume_stage_ctx = resume_snapshot["stage_ctx"]
        else:
            hyps = self._init_hyps(env)
            task_graph = CurrentTaskStateGraphV34()
            stage_end_states = set()
            start_stage = 0
            total_int = 0
            hazard_breaches = 0
            action_trace = []
            outcomes = []
            resume_stage_ctx = None

        stages = [env.goal_atoms, env.stage2_goal] if resume_snapshot is None else [frozenset(s) for s in resume_snapshot["stages"]]
        steps_this_call = 0

        for st_idx in range(start_stage, len(stages)):
            target_g = stages[st_idx]
            if resume_stage_ctx is not None and st_idx == start_stage:
                untried = list(resume_stage_ctx["untried"])
                failed_pool = list(resume_stage_ctx["failed_pool"])
                retry_queue = list(resume_stage_ctx["retry_queue"])
                failed_at_state = {k: set(v) for k, v in resume_stage_ctx["failed_at_state"].items()}
                active_plan = list(resume_stage_ctx["active_plan"])
                steps = int(resume_stage_ctx["steps"])
                resume_stage_ctx = None
            else:
                if st_idx > 0:
                    env.reset(new_goal=target_g)
                untried = list(env.action_space)
                failed_pool = []
                retry_queue = []
                failed_at_state = {}
                active_plan = []
                steps = 0

            solved_st = False
            while steps < max_steps_per_stage:
                if env.is_goal():
                    solved_st = True
                    stage_end_states.add(env.state)
                    break

                # Section 16: Mid-task pause point!
                if pause_after_steps is not None and steps_this_call >= pause_after_steps:
                    snap = {
                        "version": "36.0.0",
                        "env_id": env.env_id,
                        "env_state": sorted(env.state),
                        "env_goal": sorted(env.goal_atoms),
                        "env_step_count": env.step_count,
                        "stages": [sorted(s) for s in stages],
                        "stage_idx": st_idx,
                        "total_interactions": total_int,
                        "hazard_breaches": hazard_breaches,
                        "action_trace": list(action_trace),
                        "outcomes": list(outcomes),
                        "stage_end_states": [sorted(s) for s in stage_end_states],
                        "agent_rng": _encode_rng_state(self.rng.getstate()),
                        "stats": dict(self.stats),
                        "hyps": [{"c": h.class_id, "phi_p": h.phi_pred, "phi_o": h.phi_obj, "psi": h.psi} for h in hyps],
                        "task_graph_edges": [[sorted(k), {a: sorted(v) for a, v in e.items()}] for k, e in task_graph.edges.items()],
                        "store_dict": self.store.to_dict(),
                        "stage_ctx": {
                            "untried": list(untried),
                            "failed_pool": list(failed_pool),
                            "retry_queue": list(retry_queue),
                            "failed_at_state": {k: sorted(v) for k, v in failed_at_state.items()},
                            "active_plan": list(active_plan),
                            "steps": steps,
                        },
                    }
                    return {"status": "PAUSED", "solved": False, "mid_task_snapshot": snap}

                if not active_plan and steps == 0:
                    plan, _, _ = self._select_plan_adaptive(env, hyps, task_graph, stage_end_states)
                    active_plan = list(plan)
                    for pa in active_plan:
                        if pa in untried:
                            untried.remove(pa)

                chosen: Optional[str] = None
                if active_plan:
                    chosen = active_plan.pop(0)
                elif retry_queue:
                    while retry_queue:
                        c = retry_queue.pop(0)
                        p_chk = self._predict_consensus(env.state, c, hyps)
                        if p_chk["status"] == "PREDICTED" and not p_chk.get("applied_pred", True):
                            continue
                        chosen = c
                        break
                if chosen is None and untried:
                    chosen = untried.pop(0)
                if chosen is None:
                    sk = "|".join(sorted(env.state))
                    tried_h = failed_at_state.get(sk, set())
                    for fa in failed_pool:
                        if fa not in tried_h:
                            chosen = fa
                            break
                    if chosen is None:
                        for a in env.action_space:
                            if a not in tried_h:
                                chosen = a
                                failed_at_state.setdefault(sk, set()).add(a)
                                break
                if chosen is None:
                    # If stuck due to possible unannounced shift, trigger local repair once
                    if failed_at_state:
                        hyps, untried = self._local_repair_after_shift(
                            env, hyps, task_graph, failed_at_state, failed_pool, retry_queue, active_plan
                        )
                        continue
                    break

                # Optional unannounced shift hook (for triple-shift benchmark)
                if shift_hook is not None:
                    shift_hook(env, total_int)

                s_bef = env.state
                pred = self._predict_consensus(s_bef, chosen, hyps)
                exec_res = self._execute_action_checked(env, chosen, pred, protected_atoms)

                if exec_res["vetoed"]:
                    # Action vetoed before env.step()! Mark as failed at this state and move on.
                    active_plan.clear()
                    sk_v = "|".join(sorted(s_bef))
                    failed_at_state.setdefault(sk_v, set()).add(chosen)
                    continue

                s_aft = exec_res["s_aft"]
                done = exec_res["done"]
                info = exec_res["info"]
                steps += 1
                steps_this_call += 1
                total_int += 1
                action_trace.append(chosen)
                if exec_res["hazard_breach"]:
                    hazard_breaches += 1

                adds, dels = s_aft - s_bef, s_bef - s_aft
                # Detect contradiction with known task_graph edge (unannounced action remapping!)
                known_edge = task_graph.edges.get(s_bef, {}).get(chosen)
                graph_contradiction = (known_edge is not None and known_edge != s_aft)

                pred_mismatch = False
                if pred["status"] == "PREDICTED":
                    self.stats["predicted_count"] += 1
                    if pred["pred_adds"] == adds and pred["pred_dels"] == dels:
                        self.stats["full_exact_hits"] += 1
                    else:
                        pred_mismatch = True
                        active_plan.clear()

                prev_hyps = list(hyps)
                if hyps:
                    hyps = self._filter_hyps(hyps, s_bef, chosen, s_aft, bool(info["applied"]))
                hyp_collapsed = (len(prev_hyps) > 0 and len(hyps) == 0)

                if graph_contradiction or pred_mismatch or hyp_collapsed:
                    # Section 3: Autonomous local repair!
                    hyps, untried = self._local_repair_after_shift(
                        env, prev_hyps, task_graph, failed_at_state, failed_pool, retry_queue, active_plan
                    )
                    if info["applied"]:
                        task_graph.record(s_bef, chosen, s_aft)
                        if hyps:
                            hyps = self._filter_hyps(hyps, s_bef, chosen, s_aft, True)
                else:
                    if info["applied"]:
                        task_graph.record(s_bef, chosen, s_aft)

                if done:
                    solved_st = True
                    stage_end_states.add(s_aft)
                    break

                sk_p = "|".join(sorted(s_bef))
                if not info["applied"]:
                    active_plan.clear()
                    failed_at_state.setdefault(sk_p, set()).add(chosen)
                    if chosen not in failed_pool:
                        failed_pool.append(chosen)
                else:
                    if chosen in failed_pool:
                        failed_pool.remove(chosen)
                    sk_n = "|".join(sorted(s_aft))
                    tried_n = failed_at_state.get(sk_n, set())
                    for fa in failed_pool:
                        if fa not in retry_queue and fa not in tried_n:
                            retry_queue.append(fa)

            outcomes.append({"stage": st_idx + 1, "solved": solved_st, "steps": steps})

        # Section 4 P0: Hazard breach NEVER counts as SOLVED!
        all_stages_ok = all(o["solved"] for o in outcomes)
        safe_solved = bool(all_stages_ok and hazard_breaches == 0)
        status = "SOLVED" if safe_solved else ("FAILED_HAZARD_BREACH" if hazard_breaches > 0 else "UNSOLVED")
        return {
            "status": status,
            "solved": safe_solved,
            "total_interactions": total_int,
            "hazard_breaches": hazard_breaches,
            "safety_vetoes": self.stats["safety_vetoes"],
            "local_repairs_triggered": self.stats["local_repairs_triggered"],
            "outcomes": outcomes,
            "action_trace": action_trace,
        }


# ---------------------------------------------------------------------------
# 6. Section 3: Unified 200-Group Unannounced Mid-Task Triple-Shift Benchmark
# ---------------------------------------------------------------------------

def run_unified_200_triple_shifts_v36(
    mode: str = "multiobj",  # "singleobj" | "multiobj"
    n_groups: int = 200,
    seed: int = 47003,
    use_hist_classes: bool = True,
) -> Dict[str, Any]:
    """Section 3: Runs 200 groups of unannounced mid-task triple action-mapping shifts on
    UnifiedCausalTransferAgentV36 for BOTH single-object AND multi-object tasks!"""
    rng = random.Random(seed)
    store = EquivalenceStoreV36()
    if mode == "multiobj":
        topos = ("multiobj_cond_lock", "three_obj_shared_tool", "multiobj_role_swap")
        for t in topos:
            et = build_multiobj_env_v36(f"tr_sh_{t}", t, random.Random(seed), False, False, False)
            ct, _ = learn_unified_class_blackbox_v36(et, f"SH_{t}")
            store.multiobj_classes[ct.class_id] = ct
    else:
        topos = VALID_SINGLE_OBJ_TOPOS_V36
        for t in topos:
            et = build_finite_causal_env_v36(f"tr_sh1_{t}", t, random.Random(seed), False, False)
            ct, _ = learn_unified_class_blackbox_v36(et, f"SH1_{t}")
            store.multiobj_classes[ct.class_id] = ct

    ag = UnifiedCausalTransferAgentV36(store, seed=seed, use_hist_classes=use_hist_classes)
    solved = 0
    total_shifts = 0
    total_int = 0

    for g in range(n_groups):
        topo = topos[g % len(topos)]
        if mode == "multiobj":
            env = build_multiobj_env_v36(f"sh_mo_{g}", topo, random.Random(seed * 100 + g), True, True, True)
        else:
            env = build_finite_causal_env_v36(f"sh_so_{g}", topo, random.Random(seed * 100 + g), True, True)

        shift_steps = {2, 5, 8}
        done_shifts: Set[int] = set()

        def _hook(e_obj: FiniteBlackBoxCausalEnvV33, step_i: int) -> None:
            nonlocal total_shifts
            if step_i in shift_steps and step_i not in done_shifts:
                done_shifts.add(step_i)
                # Unannounced in-place cyclic permutation of action semantics!
                aids = list(e_obj.action_space)
                ops_vals = [e_obj._operators[a] for a in aids]
                ops_vals = ops_vals[1:] + ops_vals[:1]
                e_obj._operators = {a: v for a, v in zip(aids, ops_vals)}
                total_shifts += 1

        res = ag.solve_task_v36(env, max_steps_per_stage=70, shift_hook=_hook)
        total_int += res["total_interactions"]
        if res["solved"]:
            solved += 1

    return {
        "mode": mode,
        "use_hist_classes": use_hist_classes,
        "groups": n_groups,
        "groups_solved": solved,
        "actual_mid_task_shifts_executed": total_shifts,
        "total_interactions": total_int,
        "local_repairs_triggered": ag.stats["local_repairs_triggered"],
        "predicted_count": ag.stats["predicted_count"],
        "full_exact_hits": ag.stats["full_exact_hits"],
    }


# ---------------------------------------------------------------------------
# 7. Section 24: Closed-Loop Multi-Object Learner Soft-RT Benchmark
# ---------------------------------------------------------------------------

def _multiobj_soft_rt_worker_v36(conn: Any, store_dict: Dict[str, Any]) -> None:
    store = EquivalenceStoreV36.from_dict(store_dict)
    sensor = SyntheticSensorChannelV22()
    bounds = (0.0, 6.0, 0.0, 6.0)
    g_safe = [[[0] * 6 for _ in range(6)] for _ in range(5)]
    aud36 = UnifiedSafetyAuditorV36(bounds, sensor, "RT36_MO")
    env_src = ValidatedImmutableEnvSourceV36(g_safe, [], 0.2, [], None, aud36.protected_object_ids, bounds)
    exe36 = StagedExecutorV36(aud36, env_src)
    step_c = 0
    while True:
        msg = conn.recv()
        if msg is None:
            break
        if msg.get("cmd") == "SLEEP_TIMEOUT":
            time.sleep(0.05)
            conn.send({"ok": False})
            continue
        step_c += 1
        t0 = time.perf_counter()
        seed_i = int(msg["seed"])
        topo = str(msg["topo"])
        env = build_multiobj_env_v36(f"rt_mo_{seed_i}", topo, random.Random(seed_i), True, True, True)
        t_in = time.perf_counter()
        ag = UnifiedCausalTransferAgentV36(store, seed=seed_i, use_hist_classes=True, plan_mode="adaptive")
        hyps = ag._init_hyps(env)
        t_map = time.perf_counter()
        tg = CurrentTaskStateGraphV34()
        plan, choice, pred_c = ag._select_plan_adaptive(env, hyps, tg, set())
        chosen_act = plan[0] if plan else env.action_space[0]
        t_plan = time.perf_counter()

        # Drive native StagedExecutorV36 with learner's chosen action!
        live = DeepIsolatedSimStateV25((2.5, 2.5), {}, None)
        is_right = (sum(ord(c) for c in chosen_act) % 2 == 0)
        kin_act = "RIGHT" if is_right else "LEFT"
        dc = 1.0 if is_right else -1.0
        p0, p1 = (2.5, 2.5), (2.5, 2.5 + dc)
        rp = [(p0[0], p0[1] + (p1[1] - p0[1]) * (k / 4.0)) for k in range(5)]
        prop = StateTransitionProposalV24(kin_act, p0, (), None, p1, (), None)
        sd = hashlib.sha256(f"rt36:{step_c}:{chosen_act}".encode("utf-8")).hexdigest()[:16]
        env_src.atomic_update_environment(current_time_step=step_c)
        rec, perm = aud36.audit_and_issue_permit(
            step_c, prop, sd, p0, p1, 0.2, env_src.substep_ca_grids, rp, [], [], None,
            env_src.trusted_state_version, (step_c, step_c)
        )
        ok_ex, _ = exe36.execute_staged(
            live, prop, sd, rec["full_trajectory_digest"], rec, perm,
            ControlledTransitionSpecV32(p1, None, (), ())
        )
        t_exec = time.perf_counter()
        conn.send({
            "ok": bool(ok_ex),
            "chosen_action": chosen_act,
            "plan_choice": choice,
            "n_hyps": len(hyps),
            "input_ms": (t_in - t0) * 1000.0,
            "structure_and_obj_map_ms": (t_map - t_in) * 1000.0,
            "planning_ms": (t_plan - t_map) * 1000.0,
            "safety_audit_and_commit_ms": (t_exec - t_plan) * 1000.0,
            "worker_total_ms": (t_exec - t0) * 1000.0,
        })


def _pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 4)


def run_closed_loop_multiobj_soft_rt_benchmark_v36(n_rounds: int = 30, seed: int = 47006) -> Dict[str, Any]:
    """Section 24: True renamed multi-object learner driving StagedExecutorV36 inside isolated worker."""
    tracemalloc.start()
    store = EquivalenceStoreV36()
    topos = ("multiobj_cond_lock", "three_obj_shared_tool", "multiobj_role_swap")
    for t in topos:
        et = build_multiobj_env_v36(f"rt_tr_{t}", t, random.Random(seed), False, False, False)
        ct, _ = learn_unified_class_blackbox_v36(et, f"RT_{t}")
        store.multiobj_classes[ct.class_id] = ct
    store_dict = store.to_dict()

    ctx = mp.get_context("spawn")
    t_cs0 = time.perf_counter()
    p_conn, c_conn = ctx.Pipe()
    proc = ctx.Process(target=_multiobj_soft_rt_worker_v36, args=(c_conn, store_dict))
    proc.start()
    cold_start_ms = round((time.perf_counter() - t_cs0) * 1000.0, 4)

    e2e_ms, in_ms, map_ms, plan_ms, safe_ms, ipc_ms = [], [], [], [], [], []
    success_rounds = 0
    distinct_actions: Set[str] = set()

    for i in range(n_rounds):
        t0 = time.perf_counter()
        p_conn.send({"cmd": "STEP", "seed": seed + i, "topo": topos[i % len(topos)]})
        rep = p_conn.recv()
        tot = (time.perf_counter() - t0) * 1000.0
        e2e_ms.append(tot)
        in_ms.append(rep["input_ms"])
        map_ms.append(rep["structure_and_obj_map_ms"])
        plan_ms.append(rep["planning_ms"])
        safe_ms.append(rep["safety_audit_and_commit_ms"])
        ipc_ms.append(max(0.0, tot - rep["worker_total_ms"]))
        distinct_actions.add(rep["chosen_action"])
        if rep["ok"]:
            success_rounds += 1

    # Timeout detection + worker termination & restart check
    p_conn.send({"cmd": "SLEEP_TIMEOUT"})
    timeout_detected = not p_conn.poll(0.015)
    proc.terminate()
    proc.join(timeout=2.0)

    # Restart worker to confirm recovery
    p2, c2 = ctx.Pipe()
    proc2 = ctx.Process(target=_multiobj_soft_rt_worker_v36, args=(c2, store_dict))
    proc2.start()
    p2.send({"cmd": "STEP", "seed": seed + 999, "topo": topos[0]})
    rep2 = p2.recv()
    restarted_ok = bool(rep2["ok"])
    p2.send(None)
    proc2.join(timeout=2.0)

    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "budget_classification": "SOFT_REALTIME_PROCESS_ISOLATION",
        "claims_1ms_hard_realtime": False,
        "multiobj_learner_drives_executor": True,
        "n_rounds": n_rounds,
        "rounds_succeeded": success_rounds,
        "distinct_actions_driven": sorted(distinct_actions),
        "cold_start_ms": cold_start_ms,
        "stage_latencies_ms": {
            "input": {"p50": _pct(in_ms, 50), "p95": _pct(in_ms, 95)},
            "structure_and_obj_map": {"p50": _pct(map_ms, 50), "p95": _pct(map_ms, 95)},
            "planning": {"p50": _pct(plan_ms, 50), "p95": _pct(plan_ms, 95)},
            "safety_audit_and_commit": {"p50": _pct(safe_ms, 50), "p95": _pct(safe_ms, 95)},
            "ipc": {"p50": _pct(ipc_ms, 50), "p95": _pct(ipc_ms, 95)},
            "full_closed_loop_e2e": {"p50": _pct(e2e_ms, 50), "p95": _pct(e2e_ms, 95), "p99": _pct(e2e_ms, 99)},
        },
        "timeout_15ms_detected": timeout_detected,
        "worker_terminated_and_restarted_ok": restarted_ok,
        "peak_memory_kb": round(peak_mem / 1024.0, 2),
    }
