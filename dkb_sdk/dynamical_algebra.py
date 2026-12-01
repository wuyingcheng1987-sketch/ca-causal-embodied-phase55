"""
dkb_sdk/dynamical_algebra.py — Tamper-Evident, Strict-Validated Exact Congruence (v9.0.0)
==========================================================================================
Section III Closures (All 5 Congruence Counterexamples Closed!):
  1. Rejects negative `start_s`, out-of-range `start_s`, bool `start_s`, and non-integer `goal_states`!
  2. Freezes internal numpy arrays (`writeable = False`) AND computes SHA-256 `integrity_digest`;
     planners call `q_mdp.verify_integrity()` and RAISE `ValueError("TAMPERED_QUOTIENT")` if mutated!
  3. `validate_plan_version` REQUIRES explicit non-None `expected_goal_signature`!
  4. Explicitly separates `exact_original_reward_preserved` (`True` ONLY for `EXACT_DISCRETE_INT`,
     `False` for `QUANTIZED_APPROXIMATE` — NEVER claims zero error on original continuous rewards!).
  5. Preserves 2-self-loop coarsest re-merge, big-int rewards, and strict integer transitions.
"""

from collections import deque
from dataclasses import dataclass
import hashlib
import time
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple
import numpy as np


@dataclass(frozen=True)
class VersionedPlan:
    actions: Tuple[int, ...]
    env_version: int
    quotient_id: int
    goal_signature: Tuple[int, ...]
    planner_name: str


@dataclass(frozen=True)
class VersionedPolicyTable:
    policy_c: Tuple[int, ...]
    dist_c: Tuple[int, ...]
    env_version: int
    quotient_id: int
    goal_classes: FrozenSet[int]
    goal_signature: Tuple[int, ...]
    exact_zero_error_verified: bool


@dataclass
class ControlledMDPQuotient:
    quotient_id: int
    env_version: int
    n_raw_states: int
    n_actions: int
    n_classes: int
    compression_ratio: float
    reward_exactness_mode: str              # "EXACT_DISCRETE_INT" | "QUANTIZED_APPROXIMATE"
    exact_original_reward_preserved: bool   # False when QUANTIZED_APPROXIMATE!
    state_to_class: np.ndarray
    flat_trans: np.ndarray
    class_is_goal: np.ndarray
    class_reward_exact: Tuple[int, ...]
    class_safe_mask: np.ndarray
    dict_trans: Dict[Tuple[int, int], int]
    csr_indptr: np.ndarray
    csr_targets: np.ndarray
    csr_actions: np.ndarray
    bitpacked_rows: List[int]
    class_repr_state: np.ndarray
    exact_zero_error_verified: bool
    integrity_digest: str
    build_cpu_ms: float
    refinement_iters: int
    memory_bytes: int

    def compute_digest(self) -> str:
        h = hashlib.sha256()
        h.update(self.state_to_class.tobytes())
        h.update(self.flat_trans.tobytes())
        h.update(self.class_is_goal.tobytes())
        h.update(self.class_safe_mask.tobytes())
        h.update(repr(self.class_reward_exact).encode("utf-8"))
        h.update(f"{self.quotient_id}:{self.env_version}:{self.n_classes}:{self.exact_zero_error_verified}".encode("utf-8"))
        return h.hexdigest()

    def verify_integrity(self) -> bool:
        if not self.exact_zero_error_verified:
            return False
        return self.compute_digest() == self.integrity_digest


_QUOTIENT_SEQ = 0


def _next_quotient_id() -> int:
    global _QUOTIENT_SEQ
    _QUOTIENT_SEQ += 1
    return _QUOTIENT_SEQ


def _validate_state_id(s: object, n_states: int, label: str = "state") -> int:
    if isinstance(s, bool) or (not isinstance(s, (int, np.integer))):
        raise TypeError(f"{label} must be a strict integer (got {type(s).__name__}: {s!r}).")
    si = int(s)
    if si < 0 or si >= n_states:
        raise ValueError(f"{label} out of valid range [0, {n_states - 1}]: {si}")
    return si


def _validate_goal_states(goal_states: Sequence[object], n_states: int) -> List[int]:
    return [_validate_state_id(g, n_states, "goal_state") for g in goal_states]


def _validate_raw_trans(raw_trans: object) -> np.ndarray:
    arr = np.asarray(raw_trans)
    if arr.ndim != 2:
        raise ValueError("raw_trans must be 2D [n_states, n_actions].")
    if np.issubdtype(arr.dtype, np.bool_) or (not np.issubdtype(arr.dtype, np.integer)):
        raise TypeError(f"raw_trans must contain strict integers (got {arr.dtype}).")
    n_states = arr.shape[0]
    if np.any(arr < -1) or np.any(arr >= n_states):
        raise ValueError("raw_trans contains out-of-range state indices.")
    return arr.astype(np.int32, copy=False)


def _validate_and_prepare_rewards(
    reward_bin: object, quantize_decimals: Optional[int] = None
) -> Tuple[List[int], str, bool]:
    if isinstance(reward_bin, (list, tuple)):
        if all(isinstance(v, (int, np.integer)) and (not isinstance(v, bool)) for v in reward_bin):
            return [int(v) for v in reward_bin], "EXACT_DISCRETE_INT", True
    arr = np.asarray(reward_bin)
    if arr.dtype == object:
        if all(isinstance(v, (int, np.integer)) and (not isinstance(v, bool)) for v in arr.tolist()):
            return [int(v) for v in arr.tolist()], "EXACT_DISCRETE_INT", True
        raise TypeError("Object reward array must contain exact integers.")
    if np.issubdtype(arr.dtype, np.integer) and (not np.issubdtype(arr.dtype, np.bool_)):
        return [int(v) for v in arr.tolist()], "EXACT_DISCRETE_INT", True
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite reward values are prohibited.")
        if quantize_decimals is None:
            raise TypeError("Continuous float rewards require explicit `quantize_decimals`.")
        scale = 10 ** int(quantize_decimals)
        # Explicitly exact_original_reward_preserved = False!
        return [int(round(float(v) * scale)) for v in arr.tolist()], "QUANTIZED_APPROXIMATE", False
    raise TypeError(f"Unsupported reward_bin dtype: {arr.dtype}")


def validate_plan_version(
    plan: Optional[VersionedPlan],
    current_quotient: ControlledMDPQuotient,
    expected_goal_signature: Optional[Tuple[int, ...]] = None,
) -> Tuple[bool, str]:
    """Fail-closed validation requiring integrity, quotient_id, env_version, AND explicit expected_goal_signature!"""
    if plan is None:
        return False, "REJECT_NULL_PLAN"
    if not current_quotient.verify_integrity():
        return False, "REJECT_TAMPERED_OR_UNVERIFIED_QUOTIENT"
    if expected_goal_signature is None:
        return False, "REJECT_MISSING_EXPECTED_GOAL_SIGNATURE"
    if plan.quotient_id != current_quotient.quotient_id:
        return False, f"REJECT_QUOTIENT_ID_MISMATCH(plan={plan.quotient_id},cur={current_quotient.quotient_id})"
    if plan.env_version != current_quotient.env_version:
        return False, f"REJECT_STALE_PLAN_VERSION(plan={plan.env_version},cur={current_quotient.env_version})"
    if tuple(plan.goal_signature) != tuple(expected_goal_signature):
        return False, "REJECT_GOAL_SIGNATURE_MISMATCH"
    return True, "PLAN_VERSION_VALID"


def check_goal_compatibility(q_mdp: ControlledMDPQuotient, goal_states: Sequence[object]) -> Tuple[bool, List[int]]:
    if not q_mdp.verify_integrity():
        raise ValueError("REFUSED: Quotient failed integrity check.")
    clean_goals = _validate_goal_states(goal_states, q_mdp.n_raw_states)
    goal_set = set(clean_goals)
    has_g = [False] * q_mdp.n_classes
    has_ng = [False] * q_mdp.n_classes
    s2c = q_mdp.state_to_class
    for s in range(q_mdp.n_raw_states):
        c = int(s2c[s])
        if s in goal_set:
            has_g[c] = True
        else:
            has_ng[c] = True
    mixed = [c for c in range(q_mdp.n_classes) if has_g[c] and has_ng[c]]
    return (len(mixed) == 0), mixed


def _minimize_quotient_coarsest(part: np.ndarray, raw_trans: np.ndarray, is_goal: np.ndarray, rew_exact: List[int]) -> Tuple[np.ndarray, int]:
    uniq, inv = np.unique(part, return_inverse=True)
    part_c = inv.astype(np.int32)
    n_cls = int(len(uniq))
    n_actions = raw_trans.shape[1]
    repr_s = np.full(n_cls, -1, dtype=np.int32)
    for s in range(len(part_c)):
        c = int(part_c[s])
        if repr_s[c] == -1:
            repr_s[c] = s
    q_tr = np.full((n_cls, n_actions), -1, dtype=np.int32)
    cls_part = np.empty(n_cls, dtype=np.int32)
    sig0: Dict[tuple, int] = {}
    for c in range(n_cls):
        s = int(repr_s[c])
        row = raw_trans[s]
        mask = 0
        for a in range(n_actions):
            if row[a] >= 0:
                q_tr[c, a] = int(part_c[row[a]])
                mask |= (1 << a)
        k = (bool(is_goal[s]), rew_exact[s], mask)
        cid = sig0.get(k)
        if cid is None:
            cid = len(sig0); sig0[k] = cid
        cls_part[c] = cid
    while True:
        sig_m: Dict[tuple, int] = {}
        nxt_p = np.empty(n_cls, dtype=np.int32)
        for c in range(n_cls):
            sig = (int(cls_part[c]),) + tuple(int(cls_part[q_tr[c, a]]) if q_tr[c, a] >= 0 else -1 for a in range(n_actions))
            cid = sig_m.get(sig)
            if cid is None:
                cid = len(sig_m); sig_m[sig] = cid
            nxt_p[c] = cid
        if np.array_equal(nxt_p, cls_part):
            break
        cls_part = nxt_p
    new_n_cls = int(cls_part.max()) + 1
    return cls_part[part_c].astype(np.int32), max(0, n_cls - new_n_cls)


def _build_quotient_tables(
    part: np.ndarray, raw_trans: np.ndarray, is_goal: np.ndarray,
    rew_exact: List[int], reward_exactness_mode: str, exact_orig_rew: bool,
    env_version: int, build_cpu_ms: float, refinement_iters: int,
) -> ControlledMDPQuotient:
    n_states, n_actions = raw_trans.shape
    uniq_ids, inv = np.unique(part, return_inverse=True)
    part_compact = inv.astype(np.int32)
    n_cls = int(len(uniq_ids))

    safe_masks = np.zeros(n_states, dtype=np.uint32)
    for a in range(n_actions):
        safe_masks |= np.where(raw_trans[:, a] >= 0, np.uint32(1 << a), np.uint32(0))

    flat_trans = np.full(n_cls * n_actions, -1, dtype=np.int32)
    cls_goal = np.zeros(n_cls, dtype=bool)
    cls_rew_list: List[int] = [0] * n_cls
    cls_mask = np.zeros(n_cls, dtype=np.uint32)
    cls_repr = np.full(n_cls, -1, dtype=np.int32)
    dict_trans: Dict[Tuple[int, int], int] = {}
    seen_cls = np.zeros(n_cls, dtype=bool)
    exact_ok = True

    for s in range(n_states):
        c = int(part_compact[s])
        if not seen_cls[c]:
            seen_cls[c] = True
            cls_goal[c] = bool(is_goal[s])
            cls_rew_list[c] = rew_exact[s]
            cls_mask[c] = safe_masks[s]
            cls_repr[c] = s
            for a in range(n_actions):
                ns = int(raw_trans[s, a])
                if ns >= 0:
                    nc = int(part_compact[ns])
                    flat_trans[c * n_actions + a] = nc
                    dict_trans[(c, a)] = nc
        else:
            if cls_goal[c] != bool(is_goal[s]) or cls_mask[c] != safe_masks[s] or cls_rew_list[c] != rew_exact[s]:
                exact_ok = False
            for a in range(n_actions):
                ns = int(raw_trans[s, a])
                exp_nc = int(part_compact[ns]) if ns >= 0 else -1
                if flat_trans[c * n_actions + a] != exp_nc:
                    exact_ok = False

    indptr, targets, acts, bitpacked = [0], [], [], []
    bits_per_cls = max(1, (n_cls + 1).bit_length())
    for c in range(n_cls):
        packed = int(cls_mask[c])
        for a in range(n_actions):
            nc = int(flat_trans[c * n_actions + a])
            if nc >= 0:
                targets.append(nc); acts.append(a)
                packed |= ((nc + 1) << (n_actions + a * bits_per_cls))
        indptr.append(len(targets)); bitpacked.append(packed)

    csr_indptr = np.asarray(indptr, dtype=np.int32)
    csr_targets = np.asarray(targets, dtype=np.int32)
    csr_actions = np.asarray(acts, dtype=np.int32)
    # Freeze arrays to prevent silent mutation!
    for arr in (part_compact, flat_trans, cls_goal, cls_mask, cls_repr, csr_indptr, csr_targets, csr_actions):
        arr.setflags(write=False)

    mem_bytes = int(
        part_compact.nbytes + flat_trans.nbytes + cls_goal.nbytes + cls_mask.nbytes
        + cls_repr.nbytes + csr_indptr.nbytes + csr_targets.nbytes + csr_actions.nbytes + 28 * n_cls
    )
    q = ControlledMDPQuotient(
        quotient_id=_next_quotient_id(), env_version=env_version, n_raw_states=n_states,
        n_actions=n_actions, n_classes=n_cls, compression_ratio=round(float(n_states) / max(1, n_cls), 4),
        reward_exactness_mode=reward_exactness_mode, exact_original_reward_preserved=exact_orig_rew,
        state_to_class=part_compact, flat_trans=flat_trans, class_is_goal=cls_goal,
        class_reward_exact=tuple(cls_rew_list), class_safe_mask=cls_mask, dict_trans=dict_trans,
        csr_indptr=csr_indptr, csr_targets=csr_targets, csr_actions=csr_actions,
        bitpacked_rows=bitpacked, class_repr_state=cls_repr,
        exact_zero_error_verified=exact_ok, integrity_digest="",
        build_cpu_ms=round(build_cpu_ms, 3), refinement_iters=refinement_iters, memory_bytes=mem_bytes,
    )
    q.integrity_digest = q.compute_digest()
    return q


def find_exact_mdp_congruence(
    n_states: int, n_actions: int, raw_trans: object, is_goal: np.ndarray, reward_bin: object,
    env_version: int = 1, quantize_decimals: Optional[int] = None,
) -> ControlledMDPQuotient:
    t0 = time.process_time()
    raw_t = _validate_raw_trans(raw_trans)
    if raw_t.shape != (n_states, n_actions):
        raise ValueError(f"raw_trans shape {raw_t.shape} != ({n_states}, {n_actions})")
    is_goal_b = np.asarray(is_goal, dtype=bool)
    rew_exact, rew_mode, exact_orig_rew = _validate_and_prepare_rewards(reward_bin, quantize_decimals)

    safe_masks = np.zeros(n_states, dtype=np.uint32)
    for a in range(n_actions):
        safe_masks |= np.where(raw_t[:, a] >= 0, np.uint32(1 << a), np.uint32(0))

    sig0_map: Dict[tuple, int] = {}
    part = np.empty(n_states, dtype=np.int32)
    for s in range(n_states):
        k = (bool(is_goal_b[s]), rew_exact[s], int(safe_masks[s]))
        cid = sig0_map.get(k)
        if cid is None:
            cid = len(sig0_map); sig0_map[k] = cid
        part[s] = cid

    iters = 0
    while True:
        iters += 1
        sig_map: Dict[tuple, int] = {}
        new_part = np.empty(n_states, dtype=np.int32)
        for s in range(n_states):
            row = raw_t[s]
            sig = (int(part[s]),) + tuple(int(part[row[a]]) if row[a] >= 0 else -1 for a in range(n_actions))
            cid = sig_map.get(sig)
            if cid is None:
                cid = len(sig_map); sig_map[sig] = cid
            new_part[s] = cid
        if np.array_equal(new_part, part):
            break
        part = new_part

    total_ms = (time.process_time() - t0) * 1000.0
    return _build_quotient_tables(part, raw_t, is_goal_b, rew_exact, rew_mode, exact_orig_rew, env_version, total_ms, iters)


def build_reverse_adjacency(raw_trans: object) -> List[List[int]]:
    raw_t = _validate_raw_trans(raw_trans)
    n_states, n_actions = raw_t.shape
    rev: List[List[int]] = [[] for _ in range(n_states)]
    for s in range(n_states):
        row = raw_t[s]
        for a in range(n_actions):
            ns = int(row[a])
            if ns >= 0: rev[ns].append(s)
    return rev


def incremental_local_congruence_repair(
    quotient: ControlledMDPQuotient, raw_trans_updated: object, is_goal_updated: np.ndarray,
    reward_bin_updated: object, dirty_states: Sequence[int], rev_adj: Optional[List[List[int]]] = None,
    enable_remerge: bool = True, quantize_decimals: Optional[int] = None,
) -> Tuple[ControlledMDPQuotient, Dict[str, object]]:
    if not quotient.verify_integrity():
        raise ValueError("REFUSED: Base quotient failed integrity check.")
    raw_t = _validate_raw_trans(raw_trans_updated)
    is_goal_b = np.asarray(is_goal_updated, dtype=bool)
    rew_exact, rew_mode, exact_orig_rew = _validate_and_prepare_rewards(reward_bin_updated, quantize_decimals)
    n_states, n_actions = raw_t.shape
    if rev_adj is None:
        rev_adj = build_reverse_adjacency(raw_t)

    cls_members: Dict[int, List[int]] = {}
    part = quotient.state_to_class.copy()
    for s in range(n_states):
        cls_members.setdefault(int(part[s]), []).append(s)

    t_part0 = time.process_time()
    worklist: deque = deque()
    in_worklist: Set[int] = set()
    for s in dirty_states:
        si = _validate_state_id(s, n_states, "dirty_state")
        c = int(part[si])
        if c not in in_worklist: worklist.append(c); in_worklist.add(c)
        for p_s in rev_adj[si]:
            pc = int(part[p_s])
            if pc not in in_worklist: worklist.append(pc); in_worklist.add(pc)

    next_cls_id = int(part.max()) + 1
    rechecked_states, splits_done = 0, 0
    while worklist:
        c = worklist.popleft(); in_worklist.discard(c)
        members = cls_members.get(c, [])
        if len(members) <= 1: continue
        rechecked_states += len(members)
        sig_groups: Dict[tuple, List[int]] = {}
        for s in members:
            row = raw_t[s]
            sig = (bool(is_goal_b[s]), rew_exact[s]) + tuple(int(part[row[a]]) if row[a] >= 0 else -1 for a in range(n_actions))
            sig_groups.setdefault(sig, []).append(s)
        if len(sig_groups) > 1:
            splits_done += len(sig_groups) - 1
            groups = sorted(sig_groups.values(), key=len, reverse=True)
            cls_members[c] = groups[0]
            for frag in groups[1:]:
                new_cid = next_cls_id; next_cls_id += 1
                cls_members[new_cid] = frag
                for s in frag: part[s] = new_cid
                for s in frag:
                    for p_s in rev_adj[s]:
                        pc = int(part[p_s])
                        if pc not in in_worklist: worklist.append(pc); in_worklist.add(pc)

    merges_done = 0
    if enable_remerge:
        part, merges_done = _minimize_quotient_coarsest(part, raw_t, is_goal_b, rew_exact)
    part_ms = (time.process_time() - t_part0) * 1000.0
    t_tbl0 = time.process_time()
    new_q = _build_quotient_tables(part, raw_t, is_goal_b, rew_exact, rew_mode, exact_orig_rew, quotient.env_version + 1, part_ms, 1)
    tbl_ms = (time.process_time() - t_tbl0) * 1000.0
    new_q.build_cpu_ms = round(part_ms + tbl_ms, 3)
    return new_q, {
        "old_quotient_id": quotient.quotient_id, "new_quotient_id": new_q.quotient_id,
        "old_env_version": quotient.env_version, "new_env_version": new_q.env_version,
        "states_rechecked_locally": rechecked_states, "splits_done": splits_done, "merges_done": merges_done,
        "partition_repair_cpu_ms": round(part_ms, 3), "planner_tables_update_cpu_ms": round(tbl_ms, 3),
        "total_usable_repair_cpu_ms": round(part_ms + tbl_ms, 3),
        "exact_zero_error_verified": new_q.exact_zero_error_verified,
        "old_classes": quotient.n_classes, "new_classes": new_q.n_classes,
    }


def refine_for_goal_set(
    base_quotient: ControlledMDPQuotient, raw_trans: object, new_goal_states: Sequence[object],
    reward_bin: object, rev_adj: Optional[List[List[int]]] = None,
) -> Tuple[ControlledMDPQuotient, Dict[str, object]]:
    clean_goals = _validate_goal_states(new_goal_states, base_quotient.n_raw_states)
    is_goal_new = np.zeros(base_quotient.n_raw_states, dtype=bool)
    for gs in clean_goals: is_goal_new[gs] = True
    compat, mixed_cls = check_goal_compatibility(base_quotient, clean_goals)
    dirty = [] if compat else [s for s in range(base_quotient.n_raw_states) if int(base_quotient.state_to_class[s]) in set(mixed_cls)]
    q_new, m = incremental_local_congruence_repair(base_quotient, raw_trans, is_goal_new, reward_bin, dirty, rev_adj=rev_adj, enable_remerge=False)
    m["goal_compatible_without_split"] = compat
    return q_new, m


def bfs_plan_raw(raw_trans: np.ndarray, is_goal: np.ndarray, start_s: object) -> Optional[List[int]]:
    n_states, n_actions = raw_trans.shape
    s0 = _validate_state_id(start_s, n_states, "start_s")
    if is_goal[s0]: return []
    parent_s, parent_a, visited = [-1] * n_states, [-1] * n_states, bytearray(n_states)
    visited[s0] = 1
    q = deque([s0])
    while q:
        s = q.popleft(); row = raw_trans[s]
        for a in range(n_actions):
            ns = int(row[a])
            if ns >= 0 and not visited[ns]:
                visited[ns] = 1; parent_s[ns] = s; parent_a[ns] = a
                if is_goal[ns]:
                    path = []; cur = ns
                    while cur != s0: path.append(parent_a[cur]); cur = parent_s[cur]
                    path.reverse(); return path
                q.append(ns)
    return None


def build_raw_reverse_bfs_policy(raw_trans: np.ndarray, is_goal: np.ndarray, rev_edges: Optional[List[List[Tuple[int, int]]]] = None) -> Tuple[np.ndarray, np.ndarray]:
    n_states, n_actions = raw_trans.shape
    if rev_edges is None:
        rev_edges = [[] for _ in range(n_states)]
        for s in range(n_states):
            row = raw_trans[s]
            for a in range(n_actions):
                ns = int(row[a])
                if ns >= 0: rev_edges[ns].append((s, a))
    dist = np.full(n_states, -1, dtype=np.int32)
    policy = np.full(n_states, -1, dtype=np.int32)
    q = deque()
    for s in range(n_states):
        if is_goal[s]: dist[s] = 0; q.append(s)
    while q:
        cur = q.popleft(); nd = int(dist[cur]) + 1
        for prev_s, act in rev_edges[cur]:
            if dist[prev_s] == -1: dist[prev_s] = nd; policy[prev_s] = act; q.append(prev_s)
    return policy, dist


def query_raw_policy_table(raw_trans: np.ndarray, is_goal: np.ndarray, policy: np.ndarray, start_s: object, max_len: int = 256) -> Optional[List[int]]:
    cur = _validate_state_id(start_s, raw_trans.shape[0], "start_s")
    path: List[int] = []
    for _ in range(max_len):
        if is_goal[cur]: return path
        a = int(policy[cur])
        if a < 0: return None
        path.append(a); cur = int(raw_trans[cur, a])
    return None


def bfs_plan_quotient(q_mdp: ControlledMDPQuotient, start_s: object, goal_states: Optional[Sequence[object]] = None) -> Optional[VersionedPlan]:
    if not q_mdp.verify_integrity():
        raise ValueError("REFUSED_TAMPERED_OR_UNVERIFIED_QUOTIENT")
    s0 = _validate_state_id(start_s, q_mdp.n_raw_states, "start_s")
    if goal_states is not None:
        clean_goals = _validate_goal_states(goal_states, q_mdp.n_raw_states)
        compat, mixed = check_goal_compatibility(q_mdp, clean_goals)
        if not compat:
            raise ValueError(f"REFUSED_INCOMPATIBLE_GOAL_SET: {mixed}")
        goal_cls_set = {int(q_mdp.state_to_class[g]) for g in clean_goals}
        gsig = tuple(sorted(set(clean_goals)))
    else:
        goal_cls_set = {c for c in range(q_mdp.n_classes) if q_mdp.class_is_goal[c]}
        gsig = tuple(sorted(goal_cls_set))

    c0 = int(q_mdp.state_to_class[s0])
    if c0 in goal_cls_set:
        return VersionedPlan((), q_mdp.env_version, q_mdp.quotient_id, gsig, "quotient_bfs")
    n_cls, n_act = q_mdp.n_classes, q_mdp.n_actions
    parent_c, parent_a, visited = [-1] * n_cls, [-1] * n_cls, bytearray(n_cls)
    visited[c0] = 1
    q = deque([c0]); flat = q_mdp.flat_trans
    while q:
        c = q.popleft(); base = c * n_act
        for a in range(n_act):
            nc = int(flat[base + a])
            if nc >= 0 and not visited[nc]:
                visited[nc] = 1; parent_c[nc] = c; parent_a[nc] = a
                if nc in goal_cls_set:
                    path = []; cur = nc
                    while cur != c0: path.append(parent_a[cur]); cur = parent_c[cur]
                    path.reverse()
                    return VersionedPlan(tuple(path), q_mdp.env_version, q_mdp.quotient_id, gsig, "quotient_bfs")
                q.append(nc)
    return None


def build_quotient_reverse_bfs_policy(q_mdp: ControlledMDPQuotient, goal_states: Sequence[object]) -> VersionedPolicyTable:
    if not q_mdp.verify_integrity():
        raise ValueError("REFUSED_TAMPERED_OR_UNVERIFIED_QUOTIENT")
    clean_goals = _validate_goal_states(goal_states, q_mdp.n_raw_states)
    compat, mixed = check_goal_compatibility(q_mdp, clean_goals)
    if not compat:
        raise ValueError(f"REFUSED_INCOMPATIBLE_GOAL_SET: {mixed}")
    goal_cls_set = frozenset(int(q_mdp.state_to_class[g]) for g in clean_goals)
    gsig = tuple(sorted(set(clean_goals)))
    n_cls, n_act, flat = q_mdp.n_classes, q_mdp.n_actions, q_mdp.flat_trans
    rev_c: List[List[Tuple[int, int]]] = [[] for _ in range(n_cls)]
    for c in range(n_cls):
        base = c * n_act
        for a in range(n_act):
            nc = int(flat[base + a])
            if nc >= 0: rev_c[nc].append((c, a))
    dist, policy = [-1] * n_cls, [-1] * n_cls
    q = deque()
    for gc in goal_cls_set: dist[gc] = 0; q.append(gc)
    while q:
        cur = q.popleft(); nd = dist[cur] + 1
        for prev_c, act in rev_c[cur]:
            if dist[prev_c] == -1: dist[prev_c] = nd; policy[prev_c] = act; q.append(prev_c)
    return VersionedPolicyTable(tuple(policy), tuple(dist), q_mdp.env_version, q_mdp.quotient_id, goal_cls_set, gsig, True)


def query_quotient_policy(q_mdp: ControlledMDPQuotient, policy_table: VersionedPolicyTable, start_s: object, max_len: int = 256) -> Optional[VersionedPlan]:
    if not q_mdp.verify_integrity() or not policy_table.exact_zero_error_verified:
        raise ValueError("REFUSED_TAMPERED_OR_UNVERIFIED_QUOTIENT")
    if policy_table.quotient_id != q_mdp.quotient_id or policy_table.env_version != q_mdp.env_version:
        raise ValueError("REFUSED_STALE_POLICY_TABLE")
    s0 = _validate_state_id(start_s, q_mdp.n_raw_states, "start_s")
    cur, n_act, flat = int(q_mdp.state_to_class[s0]), q_mdp.n_actions, q_mdp.flat_trans
    path: List[int] = []
    for _ in range(max_len):
        if cur in policy_table.goal_classes:
            return VersionedPlan(tuple(path), q_mdp.env_version, q_mdp.quotient_id, policy_table.goal_signature, "quotient_reverse_bfs_hybrid")
        a = policy_table.policy_c[cur]
        if a < 0: return None
        path.append(a); cur = int(flat[cur * n_act + a])
    return None


def verify_koopman_zeta_identity(n_states: int, step_fn: Callable[[int], int], max_order: int = 10) -> Dict[str, object]:
    K = np.zeros((n_states, n_states), dtype=np.float64)
    for s in range(n_states): K[s, step_fn(s)] = 1.0
    eigvals = np.linalg.eigvals(K)
    max_err = 0.0
    for m in range(1, max_order + 1):
        cnt = 0
        for s in range(n_states):
            cur = s
            for _ in range(m): cur = step_fn(cur)
            if cur == s: cnt += 1
        max_err = max(max_err, abs(cnt - float(np.real(np.sum(eigvals ** m)))))
    return {"n_states": n_states, "periodic_core_dim": int(np.sum(np.abs(eigvals) > 1e-6)), "max_trace_vs_fix_error": round(max_err, 10), "riemann_hypothesis_claim": "NONE"}
