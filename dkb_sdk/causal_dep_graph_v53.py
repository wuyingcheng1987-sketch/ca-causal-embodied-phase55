"""dkb_sdk/causal_dep_graph_v53.py — Phase 55.2 (Rev 4) Causal Dependency Graph & Minimal-Scope Repair.

Closes ALL 6 findings from Claude's Phase 55.2 CONDITIONAL PASS audit (keeping 122 original v41 files 100% untouched):
  - [P0] Strict LIFO transaction stack for `rollback_repair`: rejecting non-LIFO rollback with `ValueError`
    so undone transactions can NEVER be silently replayed (Counterexample 3).
  - [P1] Single-source-of-truth eviction: `CausalDepGraphV53.identify_affected("ACTION_SLOT_SWAP", ...)`
    explicitly computes `affected_fail_actions` (including unbound potential swap partners when
    `evict_unbound_fail_partners=True`), `DepGraphAwareCausalAgentV53` evicts strictly from `tx.impact`,
    asserts graph-agent state consistency after EVERY repair, and counts `unaffected_fail_cache_preserved`
    STRICTLY AFTER eviction!
  - [P1] Strict law state transitions in `revalidate_law`: `REVOKED` is terminal (`PermissionError`),
    and non-empty `evidence` is mandatory (`ValueError`) (Counterexample 5).
  - [P2] Proper 3-color DFS cycle detection over verified reachable edges: diamond DAGs report
    `cycle_detected = False`, true cycles report `cycle_detected = True` (Counterexample 4).
  - [P2] Clean index cleanup when re-registering an existing `law_id`: removes stale `_pred_to_laws`
    and `_constraint_to_laws` entries before inserting updated law (Counterexample 6).
"""

from collections import deque
from dataclasses import dataclass, field
import copy
import time
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from .relational_causal_v33 import parse_atom
from .relational_causal_v34 import CurrentTaskStateGraphV34
from .relational_causal_v41 import (
    EquivalenceStoreV41,
    ParamCausalLawV41,
    UnifiedCausalTransferAgentV41,
    unify_law_on_state_v41,
)

VALID_LAW_STATUSES = ("VERIFIED", "NEEDS_REVALIDATION", "INVALIDATED", "REVOKED")
VALID_CHANGE_KINDS = ("ACTION_SLOT_SWAP", "OBJECT_DRIFT", "ENV_CONSTRAINT_CHANGE", "PRED_DRIFT")


@dataclass
class LawNodeV53:
    law_id: str
    pre_preds: FrozenSet[str]
    forbid_preds: FrozenSet[str]
    add_preds: FrozenSet[str]
    del_preds: FrozenSet[str]
    env_constraints: FrozenSet[str] = frozenset()
    status: str = "VERIFIED"
    version: int = 1
    revalidation_log: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ActionBindingNodeV53:
    action_id: str
    law_id: str
    var_binding: Dict[str, str]
    verified: bool = True
    version: int = 1


@dataclass(frozen=True)
class DepEdgeV53:
    src_id: str
    dst_id: str
    edge_kind: str  # "LAW_TO_LAW" | "CUSTOM"
    verified: bool = True


@dataclass(frozen=True)
class ImpactAnalysisV53:
    change_kind: str
    target_id: str
    direct_laws: Tuple[str, ...]
    downstream_laws: Tuple[str, ...]
    affected_actions: Tuple[str, ...]
    affected_fail_actions: Tuple[str, ...]
    unaffected_laws: Tuple[str, ...]
    unaffected_actions: Tuple[str, ...]
    spurious_edges_blocked: Tuple[Tuple[str, str, str], ...]
    cycle_detected: bool


@dataclass
class RepairTransactionV53:
    tx_id: str
    graph_version_before: int
    graph_version_after: int
    change_kind: str
    target_id: str
    reason: str
    impact: ImpactAnalysisV53
    snapshot_before: Dict[str, Any]
    rolled_back: bool = False
    finalized: bool = False
    timestamp_ns: int = field(default_factory=time.time_ns)


class CausalDepGraphV53:
    """Explicit causal dependency graph with strict LIFO rollback, 3-color DFS cycle detection,
    clean re-registration index maintenance, strict state transitions, and single-source-of-truth eviction."""

    def __init__(self) -> None:
        self.graph_version: int = 0
        self.laws: Dict[str, LawNodeV53] = {}
        self.action_bindings: Dict[str, ActionBindingNodeV53] = {}
        self.failure_cache: Dict[str, Set[str]] = {}
        self._pred_to_laws: Dict[str, Set[str]] = {}
        self._constraint_to_laws: Dict[str, Set[str]] = {}
        self._law_to_actions: Dict[str, Set[str]] = {}
        self._obj_to_actions: Dict[str, Set[str]] = {}
        self._law_edges: Dict[str, List[DepEdgeV53]] = {}
        self._tx_counter: int = 0
        self.tx_history: Dict[str, RepairTransactionV53] = {}
        # P0 FIX: Strict LIFO stack of active (un-rolled-back) transaction IDs!
        self._active_tx_stack: List[str] = []
        self.audit_log: List[Dict[str, Any]] = []

    def _rebuild_law_to_law_verified_edges(self) -> None:
        custom_edges: List[DepEdgeV53] = [
            e for elist in self._law_edges.values() for e in elist if e.edge_kind == "CUSTOM"
        ]
        self._law_edges = {lid: [] for lid in self.laws}
        # Index-driven O(L * deg) edge construction via `_pred_to_laws` (eliminates O(L^2) scan!)
        for src_id, src in self.laws.items():
            seen_dst: Set[str] = set()
            for ap in src.add_preds:
                for dst_id in self._pred_to_laws.get(ap, ()):
                    if dst_id == src_id or dst_id in seen_dst:
                        continue
                    dst = self.laws[dst_id]
                    if ap in dst.pre_preds or ap in dst.forbid_preds:
                        seen_dst.add(dst_id)
                        self._law_edges[src_id].append(DepEdgeV53(src_id, dst_id, "LAW_TO_LAW", verified=True))
        for ce in custom_edges:
            if ce.src_id in self._law_edges and ce.dst_id in self.laws:
                self._law_edges[ce.src_id].append(ce)

    def register_law(
        self,
        law_id: str,
        pre_preds: Sequence[str],
        forbid_preds: Sequence[str],
        add_preds: Sequence[str],
        del_preds: Sequence[str],
        env_constraints: Sequence[str] = (),
        status: str = "VERIFIED",
        re_register_evidence: str = "",
    ) -> LawNodeV53:
        if status not in VALID_LAW_STATUSES:
            raise ValueError(f"INVALID_LAW_STATUS:{status}")

        # P2 FIX (Counterexample 6 & Counterexample B): Clean stale indices; overwriting a REVOKED law
        # requires non-empty evidence, forces NEEDS_REVALIDATION, and records an explicit audit_log entry!
        prev_version = 0
        was_revoked = False
        if law_id in self.laws:
            old = self.laws[law_id]
            prev_version = old.version
            if old.status == "REVOKED":
                if not isinstance(re_register_evidence, str) or not re_register_evidence.strip():
                    raise ValueError(f"REVOKED_REREGISTER_REQUIRES_EVIDENCE:{law_id}")
                was_revoked = True
                status = "NEEDS_REVALIDATION"
            for p in (old.pre_preds | old.forbid_preds | old.add_preds | old.del_preds):
                pset = self._pred_to_laws.get(p)
                if pset is not None:
                    pset.discard(law_id)
                    if not pset:
                        self._pred_to_laws.pop(p, None)
            for c in old.env_constraints:
                cset = self._constraint_to_laws.get(c)
                if cset is not None:
                    cset.discard(law_id)
                    if not cset:
                        self._constraint_to_laws.pop(c, None)

        node = LawNodeV53(
            law_id=law_id,
            pre_preds=frozenset(pre_preds),
            forbid_preds=frozenset(forbid_preds),
            add_preds=frozenset(add_preds),
            del_preds=frozenset(del_preds),
            env_constraints=frozenset(env_constraints),
            status=status,
            version=prev_version + 1,
        )
        self.laws[law_id] = node
        self._law_to_actions.setdefault(law_id, set())
        for p in (node.pre_preds | node.forbid_preds | node.add_preds | node.del_preds):
            self._pred_to_laws.setdefault(p, set()).add(law_id)
        for c in node.env_constraints:
            self._constraint_to_laws.setdefault(c, set()).add(law_id)
        self._rebuild_law_to_law_verified_edges()
        self.graph_version += 1
        if was_revoked:
            self.audit_log.append({
                "event": "RE_REGISTER_REVOKED_LAW",
                "law_id": law_id,
                "new_status": status,
                "evidence": re_register_evidence.strip(),
                "version": node.version,
            })
        return node

    def register_param_law_v41(self, law: ParamCausalLawV41, env_constraints: Sequence[str] = ()) -> LawNodeV53:
        pre_p = [p for p, _ in law.pre] + [p for br in law.cond_branches for p, _ in br.cond_pre]
        forb_p = [p for p, _ in law.forbid]
        add_p = [p for p, _ in law.add] + [p for br in law.cond_branches for p, _ in br.cond_add]
        del_p = [p for p, _ in law.delete] + [p for br in law.cond_branches for p, _ in br.cond_delete]
        return self.register_law(law.law_id, pre_p, forb_p, add_p, del_p, env_constraints=env_constraints)

    def add_dependency_edge(self, src_law_id: str, dst_law_id: str, verified: bool = False) -> DepEdgeV53:
        edge = DepEdgeV53(src_law_id, dst_law_id, "CUSTOM", verified=verified)
        self._law_edges.setdefault(src_law_id, []).append(edge)
        self.graph_version += 1
        return edge

    def register_action_binding(self, action_id: str, law_id: str, var_binding: Dict[str, str], verified: bool = True) -> ActionBindingNodeV53:
        if action_id in self.action_bindings:
            old = self.action_bindings[action_id]
            self._law_to_actions.get(old.law_id, set()).discard(action_id)
            for o in old.var_binding.values():
                self._obj_to_actions.get(o, set()).discard(action_id)
        ab = ActionBindingNodeV53(action_id=action_id, law_id=law_id, var_binding=dict(var_binding), verified=verified)
        self.action_bindings[action_id] = ab
        self._law_to_actions.setdefault(law_id, set()).add(action_id)
        for o in ab.var_binding.values():
            self._obj_to_actions.setdefault(o, set()).add(action_id)
        self.graph_version += 1
        return ab

    def register_failure_cache(self, action_id: str, state_key: str) -> None:
        self.failure_cache.setdefault(action_id, set()).add(state_key)

    def _has_verified_cycle_in_subgraph(self, roots: Set[str], reachable: Set[str]) -> bool:
        """P1/P2 FIX (Counterexamples 4 & C): Iterative explicit-stack 3-color DFS (0=unvisited, 1=visiting, 2=done).
        Handles 1,500+ law chains with ZERO RecursionError while returning False on acyclic diamond DAGs!"""
        color: Dict[str, int] = {lid: 0 for lid in reachable}
        for r in sorted(roots):
            if color.get(r, 0) != 0:
                continue
            color[r] = 1
            # Stack entries: (node_id, next_edge_index)
            stack: List[Tuple[str, int]] = [(r, 0)]
            while stack:
                u, idx = stack[-1]
                edges = self._law_edges.get(u, [])
                if idx < len(edges):
                    stack[-1] = (u, idx + 1)
                    edge = edges[idx]
                    if not edge.verified or edge.dst_id not in reachable:
                        continue
                    v = edge.dst_id
                    if color[v] == 1:
                        return True
                    if color[v] == 0:
                        color[v] = 1
                        stack.append((v, 0))
                else:
                    color[u] = 2
                    stack.pop()
        return False

    def identify_affected(
        self,
        change_kind: str,
        target_id: str,
        max_hops: int = 16,
        evict_unbound_fail_partners: bool = False,
    ) -> ImpactAnalysisV53:
        """Cycle-safe, spurious-edge-protected impact analysis."""
        if change_kind not in VALID_CHANGE_KINDS:
            raise ValueError(f"INVALID_CHANGE_KIND:{change_kind}")

        direct_laws: Set[str] = set()
        downstream_laws: Set[str] = set()
        affected_actions: Set[str] = set()
        spurious_blocked: List[Tuple[str, str, str]] = []
        cycle_detected = False

        if change_kind == "ACTION_SLOT_SWAP":
            if target_id in self.action_bindings:
                affected_actions.add(target_id)
            affected_fail: Set[str] = set()
            if target_id in self.failure_cache:
                affected_fail.add(target_id)
            if evict_unbound_fail_partners:
                # Single-source-of-truth: explicitly include unbound potential swap partners in `affected_fail_actions`
                for aid in self.failure_cache:
                    if aid not in self.action_bindings:
                        affected_fail.add(aid)
        elif change_kind == "OBJECT_DRIFT":
            affected_actions |= set(self._obj_to_actions.get(target_id, set()))
            affected_fail = {a for a in affected_actions if a in self.failure_cache}
        else:
            if change_kind == "ENV_CONSTRAINT_CHANGE":
                direct_laws |= set(self._constraint_to_laws.get(target_id, set()))
            else:
                direct_laws |= set(self._pred_to_laws.get(target_id, set()))

            visited: Set[str] = set(direct_laws)
            q: deque[Tuple[str, int]] = deque((lid, 0) for lid in sorted(direct_laws))
            while q:
                cur, depth = q.popleft()
                if depth >= max_hops:
                    continue
                for edge in self._law_edges.get(cur, []):
                    if not edge.verified:
                        spurious_blocked.append((edge.src_id, edge.dst_id, "UNVERIFIED_EDGE_BLOCKED"))
                        continue
                    nxt = edge.dst_id
                    if nxt in visited:
                        continue
                    visited.add(nxt)
                    downstream_laws.add(nxt)
                    q.append((nxt, depth + 1))

            cycle_detected = self._has_verified_cycle_in_subgraph(direct_laws, visited)
            for lid in (direct_laws | downstream_laws):
                affected_actions |= set(self._law_to_actions.get(lid, set()))
            affected_fail = {a for a in affected_actions if a in self.failure_cache}

        all_aff_laws = direct_laws | downstream_laws
        unaffected_laws = tuple(sorted(lid for lid in self.laws if lid not in all_aff_laws))
        unaffected_actions = tuple(sorted(aid for aid in self.action_bindings if aid not in affected_actions))
        return ImpactAnalysisV53(
            change_kind=change_kind,
            target_id=target_id,
            direct_laws=tuple(sorted(direct_laws)),
            downstream_laws=tuple(sorted(downstream_laws)),
            affected_actions=tuple(sorted(affected_actions)),
            affected_fail_actions=tuple(sorted(affected_fail)),
            unaffected_laws=unaffected_laws,
            unaffected_actions=unaffected_actions,
            spurious_edges_blocked=tuple(sorted(set(spurious_blocked))),
            cycle_detected=cycle_detected,
        )

    def apply_minimal_repair(
        self,
        change_kind: str,
        target_id: str,
        reason: str = "",
        evict_unbound_fail_partners: bool = False,
    ) -> RepairTransactionV53:
        ver_before = self.graph_version
        impact = self.identify_affected(change_kind, target_id, evict_unbound_fail_partners=evict_unbound_fail_partners)

        # P0 FIX (Counterexamples A, E & F):
        # Record BOTH `prev_law_states` and `post_law_states` for every law mutated by this transaction.
        # Terminal `REVOKED` laws are NEVER downgraded to `INVALIDATED` or `NEEDS_REVALIDATION`.
        prev_law_states: Dict[str, Tuple[str, int]] = {}
        post_law_states: Dict[str, Tuple[str, int]] = {}
        removed_bindings: Dict[str, ActionBindingNodeV53] = {}
        removed_fail_caches: Dict[str, Set[str]] = {}

        for lid in impact.direct_laws:
            law = self.laws[lid]
            if law.status == "REVOKED":
                continue
            prev_law_states[lid] = (law.status, law.version)
            law.status = "INVALIDATED"
            law.version += 1
            post_law_states[lid] = (law.status, law.version)
        for lid in impact.downstream_laws:
            law = self.laws[lid]
            if law.status == "REVOKED":
                continue
            prev_law_states[lid] = (law.status, law.version)
            law.status = "NEEDS_REVALIDATION"
            law.version += 1
            post_law_states[lid] = (law.status, law.version)
        for aid in impact.affected_actions:
            ab = self.action_bindings.pop(aid, None)
            if ab is not None:
                removed_bindings[aid] = copy.deepcopy(ab)
                self._law_to_actions.get(ab.law_id, set()).discard(aid)
                for o in ab.var_binding.values():
                    self._obj_to_actions.get(o, set()).discard(aid)
        for aid in impact.affected_fail_actions:
            fc = self.failure_cache.pop(aid, None)
            if fc is not None:
                removed_fail_caches[aid] = set(fc)

        delta_snap = {
            "prev_law_states": prev_law_states,
            "post_law_states": post_law_states,
            "removed_bindings": removed_bindings,
            "removed_fail_caches": removed_fail_caches,
        }

        self.graph_version += 1
        self._tx_counter += 1
        tx_id = f"TX53_{self._tx_counter:04d}"
        tx = RepairTransactionV53(
            tx_id=tx_id,
            graph_version_before=ver_before,
            graph_version_after=self.graph_version,
            change_kind=change_kind,
            target_id=target_id,
            reason=reason,
            impact=impact,
            snapshot_before=delta_snap,
        )
        self.tx_history[tx_id] = tx
        self._active_tx_stack.append(tx_id)
        self.audit_log.append({
            "event": "MINIMAL_REPAIR", "tx_id": tx_id, "change_kind": change_kind, "target_id": target_id,
            "direct_laws": impact.direct_laws, "downstream_laws": impact.downstream_laws,
            "affected_actions": impact.affected_actions, "affected_fail_actions": impact.affected_fail_actions,
            "spurious_blocked": len(impact.spurious_edges_blocked),
        })
        return tx

    def rollback_repair(self, tx_id: str) -> bool:
        """P0 FIX (Counterexamples 3, A, E & F):
        - Enforces STRICT LIFO rollback on `_active_tx_stack` (non-LIFO raises `ValueError`).
        - Validates EVERY law in `post_law_states` BEFORE mutating any state: if any affected law was
          subsequently modified (e.g., `REVOKED` via `revalidate_law` or overwritten via `register_law`)
          or removed, atomically REJECTS the entire rollback (`ValueError`) with an audit log entry.
        - Uses strictly monotonic law versions (`version += 1`) on rollback so versions NEVER regress,
          while advancing any directly-preceding active LIFO transaction's expected post-version on that law."""
        tx = self.tx_history.get(tx_id)
        if tx is None or tx.rolled_back:
            return False
        if tx.finalized:
            raise ValueError(f"CANNOT_ROLLBACK_FINALIZED_TX:{tx_id}")
        if not self._active_tx_stack or self._active_tx_stack[-1] != tx_id:
            raise ValueError(f"NON_LIFO_ROLLBACK_REJECTED:requested={tx_id},latest_active={self._active_tx_stack[-1] if self._active_tx_stack else None}")

        delta = tx.snapshot_before
        post_law_states: Dict[str, Tuple[str, int]] = delta["post_law_states"]
        prev_law_states: Dict[str, Tuple[str, int]] = delta["prev_law_states"]

        # Atomic pre-rollback conflict check (Counterexamples E, F & G):
        # 1) Verify NO affected law was mutated or deleted after `tx`.
        # 2) Verify NO action binding to be restored points to a missing or REVOKED law!
        conflicts: List[Dict[str, Any]] = []
        for lid, (exp_st, exp_ver) in post_law_states.items():
            cur = self.laws.get(lid)
            if cur is None:
                conflicts.append({"kind": "LAW_MODIFIED", "law_id": lid, "expected": (exp_st, exp_ver), "actual": None})
            elif cur.status != exp_st or cur.version != exp_ver:
                conflicts.append({"kind": "LAW_MODIFIED", "law_id": lid, "expected": (exp_st, exp_ver), "actual": (cur.status, cur.version)})
        for aid, ab in delta["removed_bindings"].items():
            if aid not in self.action_bindings:
                target_law = self.laws.get(ab.law_id)
                if target_law is None or target_law.status == "REVOKED":
                    conflicts.append({
                        "kind": "BINDING_TARGET_LAW_REVOKED_OR_MISSING",
                        "action_id": aid,
                        "law_id": ab.law_id,
                        "law_status": None if target_law is None else target_law.status,
                    })
        if conflicts:
            self.audit_log.append({
                "event": "ROLLBACK_REJECTED_CONFLICT",
                "tx_id": tx_id,
                "conflicts": conflicts,
            })
            prefix = "ROLLBACK_CONFLICT_LAW_MODIFIED" if any(c["kind"] == "LAW_MODIFIED" for c in conflicts) else "ROLLBACK_CONFLICT_REVOKED_OR_MISSING_LAW_BINDING"
            raise ValueError(f"{prefix}:tx_id={tx_id},conflicts={conflicts}")

        # All checks passed — commit atomic inverse-op rollback with strictly monotonic versions!
        self._active_tx_stack.pop()
        law_versions_after: Dict[str, int] = {}
        for lid, (old_st, old_ver) in prev_law_states.items():
            law = self.laws[lid]
            law.status = old_st
            law.version += 1  # Strictly monotonic: version NEVER regresses on rollback!
            law_versions_after[lid] = law.version
            # Keep valid nested LIFO rollback consistent if an earlier active tx touched this same law:
            for prev_tx_id in reversed(self._active_tx_stack):
                prev_post = self.tx_history[prev_tx_id].snapshot_before["post_law_states"]
                if prev_post.get(lid) == (old_st, old_ver):
                    prev_post[lid] = (old_st, law.version)
                    break

        restored_bindings: List[str] = []
        skipped_rebound_actions: List[str] = []
        for aid, ab in delta["removed_bindings"].items():
            if aid not in self.action_bindings:
                self.action_bindings[aid] = copy.deepcopy(ab)
                self._law_to_actions.setdefault(ab.law_id, set()).add(aid)
                for o in ab.var_binding.values():
                    self._obj_to_actions.setdefault(o, set()).add(aid)
                restored_bindings.append(aid)
            else:
                skipped_rebound_actions.append(aid)
        for aid, old_fc in delta["removed_fail_caches"].items():
            self.failure_cache.setdefault(aid, set()).update(old_fc)

        tx.rolled_back = True
        self.graph_version += 1
        self.audit_log.append({
            "event": "ROLLBACK_REPAIR", "tx_id": tx_id, "new_version": self.graph_version,
            "restored_laws": sorted(prev_law_states.keys()),
            "law_versions_after_rollback": law_versions_after,
            "restored_bindings": sorted(restored_bindings),
            "skipped_rebound_actions": sorted(skipped_rebound_actions),
            "restored_fail_caches": sorted(delta["removed_fail_caches"].keys()),
        })
        return True

    def finalize_tx(self, tx_id: str, reason: str = "") -> bool:
        """P2 FIX (Claude Rev 4 Observation H): Explicitly commit/finalize the top-of-stack transaction
        so a conflicted rollback no longer permanently blocks older LIFO transactions or grows the stack.
        - Requires non-empty `reason` (`ValueError`).
        - Enforces strict LIFO top-of-stack (`ValueError`).
        - Marks `tx.finalized = True`, pops from `_active_tx_stack`, increments `graph_version`, and logs `FINALIZE_TX`."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("EMPTY_FINALIZE_REASON")
        tx = self.tx_history.get(tx_id)
        if tx is None:
            raise KeyError(f"UNKNOWN_TX:{tx_id}")
        if tx.rolled_back or tx.finalized:
            return False
        if not self._active_tx_stack or self._active_tx_stack[-1] != tx_id:
            raise ValueError(f"NON_LIFO_FINALIZE_REJECTED:requested={tx_id},latest_active={self._active_tx_stack[-1] if self._active_tx_stack else None}")
        self._active_tx_stack.pop()
        tx.finalized = True
        self.graph_version += 1
        self.audit_log.append({
            "event": "FINALIZE_TX",
            "tx_id": tx_id,
            "reason": reason.strip(),
            "new_version": self.graph_version,
        })
        return True

    def revalidate_law(self, law_id: str, passed: bool, evidence: str = "") -> str:
        """P1 FIX (Counterexample 5): Strict state-transition constraints!
        - `evidence` MUST be non-empty (`ValueError`).
        - A `REVOKED` law is terminal and CANNOT be revived via `revalidate_law` (`PermissionError`)."""
        node = self.laws.get(law_id)
        if node is None:
            raise KeyError(f"UNKNOWN_LAW:{law_id}")
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("EMPTY_REVALIDATION_EVIDENCE")
        if node.status == "REVOKED":
            raise PermissionError(f"REVOKED_LAW_CANNOT_BE_REVALIDATED:{law_id}")
        new_status = "VERIFIED" if passed else "REVOKED"
        node.status = new_status
        node.version += 1
        node.revalidation_log.append({"passed": passed, "evidence": evidence.strip(), "version": node.version})
        evicted_bindings: List[str] = []
        if new_status == "REVOKED":
            for aid in sorted(list(self._law_to_actions.get(law_id, set()))):
                ab = self.action_bindings.pop(aid, None)
                if ab is not None:
                    self._law_to_actions.get(law_id, set()).discard(aid)
                    for o in ab.var_binding.values():
                        self._obj_to_actions.get(o, set()).discard(aid)
                    evicted_bindings.append(aid)
        self.graph_version += 1
        self.audit_log.append({
            "event": "REVALIDATE_LAW", "law_id": law_id, "status": new_status,
            "evidence": evidence.strip(), "evicted_bindings": evicted_bindings,
        })
        return new_status


# ---------------------------------------------------------------------------
# Non-Invasive DepGraph-Driven Parameterized Learner (Graph = Single Source of Truth!)
# ---------------------------------------------------------------------------

class DepGraphAwareCausalAgentV53:
    """Phase 55.2 (Rev 2): Graph is the SINGLE SOURCE OF TRUTH for evictions!
    - Evicts bindings & failure caches strictly according to `tx.impact.affected_actions` and `tx.impact.affected_fail_actions`.
    - Asserts exact runtime state consistency between `self.dep_graph` and agent dicts after EVERY repair.
    - Counts `unaffected_fail_cache_preserved_after_eviction` STRICTLY AFTER eviction!"""

    def __init__(self, store: EquivalenceStoreV41, seed: int = 532, use_hist_classes: bool = True) -> None:
        self.store = store
        self.seed = seed
        self.use_hist_classes = use_hist_classes
        self._unifier = UnifiedCausalTransferAgentV41(store, seed=seed, use_hist_classes=use_hist_classes)
        self.dep_graph = CausalDepGraphV53()
        for lw in store.param_laws.values():
            self.dep_graph.register_param_law_v41(lw)
        self.stats: Dict[str, Any] = {
            "total_steps": 0,
            "shift_detections": 0,
            "depgraph_repairs": 0,
            "graph_agent_consistency_checks_passed": 0,
            "unaffected_bindings_preserved_after_eviction": 0,
            "unaffected_fail_cache_preserved_after_eviction": 0,
            "repair_cpu_ms_total": 0.0,
            "pre_action_predictions_total": 0,
            "pre_action_predictions_exact": 0,
        }

    def solve_task_v53_depgraph(
        self,
        env: Any,
        max_steps_per_stage: int = 180,
        shift_hook: Optional[Callable[[Any, int], None]] = None,
    ) -> Dict[str, Any]:
        stages = [env.goal_atoms, env.stage2_goal] if env.stage2_goal is not None else [env.goal_atoms]
        total_int = 0
        outcomes: List[Dict[str, Any]] = []
        action_trace: List[str] = []
        task_graph = CurrentTaskStateGraphV34()
        obs_to_can: Dict[str, str] = {}
        can_to_obs: Dict[str, str] = {}
        action_bindings: Dict[str, Tuple[str, Dict[str, str]]] = {}
        failed_states_by_action: Dict[str, List[FrozenSet[str]]] = {}

        laws = sorted(list(self.store.param_laws.values()), key=lambda lw: (len(lw.pre), lw.law_id)) if self.use_hist_classes else []
        laws_by_id = {lw.law_id: lw for lw in laws}
        laws_by_eff: Dict[Tuple[int, int], List[ParamCausalLawV41]] = {}
        for lw in laws:
            laws_by_eff.setdefault((len(lw.add), len(lw.delete)), []).append(lw)
        can_produced = frozenset(cp for lw in laws for cp, _ in lw.add)
        can_consumed = frozenset(cp for lw in laws for cp, _ in lw.pre)
        enables_other = {
            lw.law_id: any(any(cp in {c for c, _ in lw.add} for cp, _ in olw.pre) for olw in laws if olw.law_id != lw.law_id)
            for lw in laws
        }
        s0_preds = frozenset(parse_atom(x)[0] for x in env.state)
        all_goal_preds = frozenset(parse_atom(x)[0] for st_g in stages for x in st_g)

        for st_idx, target_g in enumerate(stages):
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
                        law_pre_info = []
                        for lw in laws:
                            if not lw.pre:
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
                                pr = unify_law_on_state_v41(laws_by_id[lid], env.state, can_to_obs, th, True)
                                if pr["applicable"] is False:
                                    rank = 4
                                elif pr["applicable"] is True:
                                    pred_objs = {o for pa in pr["pred_adds"] for o in parse_atom(pa)[1]}
                                    if (pr["pred_adds"] & missing_goals) or (pred_objs & target_objs) or (enables_other.get(lid, False) and len(laws_by_id[lid].pre) <= 1):
                                        rank = 0
                                    else:
                                        rank = 4
                            elif a in failed_states_by_action:
                                sf = failed_states_by_action[a][-1]
                                sf_parsed = [parse_atom(x) for x in sf]
                                sf_preds = {p for p, _ in sf_parsed}
                                sf_target_preds = {p for p, os_ in sf_parsed if any(o in target_objs for o in os_)}
                                newly_t, newly_s, any_app = False, False, False
                                for pre_obs_ps, forb_obs_ps in law_pre_info:
                                    pre_sf = all(p in sf_preds for p in pre_obs_ps)
                                    forb_sf = any((p is not None and p in sf_preds) for p in forb_obs_ps)
                                    if forb_sf or not pre_sf:
                                        any_app = True
                                        if any((p in cur_target_preds and p not in sf_target_preds) for p in pre_obs_ps):
                                            newly_t = True
                                        elif forb_sf:
                                            newly_s = True
                                rank = 1 if newly_t else (2 if newly_s else (4 if not any_app else 3))
                            scored.append((rank, idx, a))
                        scored.sort()
                        cands = [a for _, _, a in scored]

                    chosen = cands[0]
                    if chosen in untried:
                        untried.remove(chosen)

                s_bef = env.state
                pre_pred = None
                if chosen in action_bindings and laws:
                    lid, th = action_bindings[chosen]
                    pr = unify_law_on_state_v41(laws_by_id[lid], s_bef, can_to_obs, th, True)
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
                    if actual_app == bool(pre_pred["applicable"]) and ((not actual_app) or (pre_pred["pred_adds"] == adds and pre_pred["pred_dels"] == dels)):
                        self.stats["pre_action_predictions_exact"] += 1
                    else:
                        pred_mismatch = True

                # P1 FIX: DepGraph is the SINGLE SOURCE OF TRUTH for evictions + runtime consistency assertion!
                if pred_mismatch:
                    self.stats["shift_detections"] += 1
                    t_r0 = time.perf_counter()
                    tx = self.dep_graph.apply_minimal_repair(
                        "ACTION_SLOT_SWAP", chosen, reason="PRED_MISMATCH", evict_unbound_fail_partners=True
                    )
                    self.stats["repair_cpu_ms_total"] += (time.perf_counter() - t_r0) * 1000.0
                    self.stats["depgraph_repairs"] += 1

                    # Drive ALL agent evictions strictly from `tx.impact`!
                    for a_ev in tx.impact.affected_actions:
                        action_bindings.pop(a_ev, None)
                        for edge_map in list(task_graph.edges.values()):
                            edge_map.pop(a_ev, None)
                    for a_fev in tx.impact.affected_fail_actions:
                        failed_states_by_action.pop(a_fev, None)
                        for s_k_key in list(failed_at_state.keys()):
                            failed_at_state[s_k_key].discard(a_fev)
                    active_plan.clear()
                    if chosen not in untried:
                        untried.append(chosen)

                    # P2 FIX (Counterexample D): Explicit runtime consistency check (NEVER stripped by `python3 -O`!)
                    # Validates BOTH keys AND contents (law_id, var_binding, and exact failure state keys)!
                    g_bind_map = {k: (v.law_id, v.var_binding) for k, v in self.dep_graph.action_bindings.items()}
                    if g_bind_map != action_bindings:
                        raise RuntimeError(f"GRAPH_AGENT_BINDING_DIVERGENCE:graph={sorted(g_bind_map.keys())},agent={sorted(action_bindings.keys())}")
                    a_fail_keys = {k: {"|".join(sorted(st)) for st in sts} for k, sts in failed_states_by_action.items()}
                    if self.dep_graph.failure_cache != a_fail_keys:
                        raise RuntimeError(f"GRAPH_AGENT_FAILCACHE_DIVERGENCE:graph={sorted(self.dep_graph.failure_cache.keys())},agent={sorted(a_fail_keys.keys())}")
                    self.stats["graph_agent_consistency_checks_passed"] += 1

                    # P1 FIX: Count preserved bindings & failure caches STRICTLY AFTER eviction!
                    self.stats["unaffected_bindings_preserved_after_eviction"] += len(action_bindings)
                    self.stats["unaffected_fail_cache_preserved_after_eviction"] += len(failed_states_by_action)

                if actual_app and s_aft != s_bef:
                    task_graph.record(s_bef, chosen, s_aft)
                    if laws and chosen not in action_bindings:
                        bef_parsed = [parse_atom(x) for x in sorted(s_bef)]
                        for lw in laws_by_eff.get((len(adds), len(dels)), []):
                            u_res = self._unifier._unify_observed_transition_v41(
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
                                self.dep_graph.register_action_binding(chosen, lw.law_id, theta, verified=True)
                                break
                else:
                    failed_at_state.setdefault(sk, set()).add(chosen)
                    failed_states_by_action.setdefault(chosen, []).append(s_bef)
                    self.dep_graph.register_failure_cache(chosen, sk)

                if done:
                    solved_st = True
                    break

            outcomes.append({"stage": st_idx + 1, "solved": solved_st, "steps": steps})
            if not solved_st:
                break

        return {
            "solved": all(o["solved"] for o in outcomes),
            "total_interactions": total_int,
            "outcomes": outcomes,
            "action_trace": action_trace,
        }
