"""
dkb_sdk/embodied_modules.py — Architecture-Agnostic Read-Only Transfer Interfaces (v13.0.0)
==========================================================================================
All 6 transfer interfaces remain strictly READ-ONLY shadow mode (`actuator_authority = False`).
"""

from typing import Callable, Dict, Hashable, List, Optional, Sequence, Tuple
import numpy as np

from .conditional_rule_engine import ConditionalRuleEngine
from .law_composer import AutonomousLawComposer, CompositeLawExpression, PersistentLawLibrary
from .prediction_monitor import PredictionMonitor
from .dormant_store import DormantKnowledgeStore
from .dynamical_algebra import ControlledMDPQuotient, find_exact_mdp_congruence, check_goal_compatibility, refine_for_goal_set
from .factorized_congruence import FactorizedLocalDynamicalSystem, FiniteHorizonLightCone
from .structure_discoverer import AutonomousStructureDiscoverer, DiscoveredMathStructure
from .compute_selector import AutonomousComputeSelector, ComputeBudget, ComputeDecision, LearnableComputeKnowledgeBase


class TaskLightConeInterface:
    actuator_authority: bool = False
    mode: str = "READ_ONLY_SHADOW"

    def compute_cone(self, system: FactorizedLocalDynamicalSystem, target_vars: Sequence[int], horizon_T: int) -> FiniteHorizonLightCone:
        return system.discover_finite_horizon_lightcone(target_vars=target_vars, horizon_T=horizon_T)


class MultiTargetSharedComputeInterface:
    actuator_authority: bool = False
    mode: str = "READ_ONLY_SHADOW"

    def evaluate_shared(
        self, grid: np.ndarray, targets: Sequence[Tuple[int, int]],
        rule_fn: Callable[[Tuple[int, ...]], int], neighbor_offsets: Sequence[Tuple[int, int]], steps: int,
        boundary_condition: str = "toroidal",
    ) -> Tuple[List[int], int]:
        return AutonomousStructureDiscoverer.apply_generic_2d_shared_union_lightcone(
            grid, targets, rule_fn, neighbor_offsets, steps, boundary_condition=boundary_condition
        )


class SparseEventPropagationInterface:
    actuator_authority: bool = False
    mode: str = "READ_ONLY_SHADOW"

    def propagate_sparse(
        self, grid: np.ndarray, rule_fn: Callable[[Tuple[int, ...]], int],
        neighbor_offsets: Sequence[Tuple[int, int]], steps: int,
        bg_tile: Optional[np.ndarray] = None, boundary_condition: str = "toroidal",
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        return AutonomousStructureDiscoverer.apply_2d_generalized_bg_perturbation_sparse(
            grid, rule_fn, neighbor_offsets, steps, bg_tile=bg_tile, boundary_condition=boundary_condition
        )


class AutonomousComputeSelectorInterface:
    actuator_authority: bool = False
    mode: str = "READ_ONLY_SHADOW"

    def select_and_run(
        self, grid: np.ndarray, targets: Sequence[Tuple[int, int]], horizon_T: int,
        rule_fn: Callable[[Tuple[int, ...]], int], neighbor_offsets: Sequence[Tuple[int, int]],
        rule_id: str = "default_rule", kb: Optional[LearnableComputeKnowledgeBase] = None,
        mode: str = "PERSISTENT_KB", budget: Optional[ComputeBudget] = None,
    ) -> Tuple[Optional[List[int]], ComputeDecision]:
        return AutonomousComputeSelector.select_and_execute_2d(
            grid, targets, horizon_T, rule_fn, neighbor_offsets,
            rule_id=rule_id, kb=kb, mode=mode, budget=budget,
        )


class PredictionErrorLocalRecoveryInterface:
    actuator_authority: bool = False
    mode: str = "READ_ONLY_SHADOW"

    def verify_or_recover(
        self, grid: np.ndarray, targets: Sequence[Tuple[int, int]], steps: int,
        cached_struct: DiscoveredMathStructure, live_rule_fn: Callable[[Tuple[int, ...]], int],
        neighbor_offsets: Sequence[Tuple[int, int]], boundary_condition: str = "toroidal",
    ) -> Tuple[List[int], bool, str]:
        return AutonomousStructureDiscoverer.verify_and_recover_runtime(
            grid, targets, steps, cached_struct, live_rule_fn, neighbor_offsets, boundary_condition=boundary_condition
        )


class PersistentLawRetrievalInterface:
    actuator_authority: bool = False
    mode: str = "READ_ONLY_SHADOW"

    def retrieve(
        self, library: PersistentLawLibrary, required_goal_bits: Sequence[int],
        available_domains: Sequence[str], initial_flags: Tuple[int, ...] = (0, 0),
    ) -> List[Tuple[str, CompositeLawExpression, str]]:
        return library.retrieve_candidates(required_goal_bits, available_domains, initial_flags=initial_flags)


class RuleReuseModule:
    def __init__(self, engine: Optional[ConditionalRuleEngine] = None):
        self.engine = engine or ConditionalRuleEngine(use_rule_generation=False, freeze_rule_feedback=True)

    def query_verified_action(self, trigger_sig: str, context_sig: str) -> Optional[Hashable]:
        r = self.engine.lookup_callable_rule(trigger_sig, context_sig=context_sig, allow_candidate=False)
        return r.preferred_action if r is not None else None


class AutonomousLawComposerModule:
    def compose(self, engines: Sequence[ConditionalRuleEngine]):
        return AutonomousLawComposer.compose_with_conflict_arbitration(engines)


class ErrorPredictionMonitorModule:
    def __init__(self, monitor: Optional[PredictionMonitor] = None):
        self.monitor = monitor or PredictionMonitor()


class DynamicWakeupModule:
    def __init__(self, store: Optional[DormantKnowledgeStore] = None):
        self.store = store or DormantKnowledgeStore()


class TaskAwareCongruenceModule:
    def build_and_verify(self, n_states: int, n_actions: int, raw_trans: np.ndarray, goal_states: Sequence[int], reward_bin: np.ndarray) -> ControlledMDPQuotient:
        is_goal = np.zeros(n_states, dtype=bool)
        for g in goal_states: is_goal[int(g)] = True
        q = find_exact_mdp_congruence(n_states, n_actions, raw_trans, is_goal, reward_bin)
        ok, _ = check_goal_compatibility(q, goal_states)
        if not ok:
            q, _ = refine_for_goal_set(q, raw_trans, goal_states, reward_bin)
        return q
