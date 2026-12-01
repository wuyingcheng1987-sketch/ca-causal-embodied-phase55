"""dkb_sdk v30.0.0 — True Causal Law Advantage Over Identical Frontier Prior, Cross-Env Safety CE Transfer,
Persistent Pointer Merkle Math & Full-Hazard-Bound Two-Phase Safety."""

__version__ = "41.0.0"

from .agent import PortableDKBAgent, AblationConfig, SCHEMA_VERSION
from .safety_guard import SafetyGuard, SafetyBounds
from .shadow_advisor import ReadOnlyShadowAdvisor
from .dynamical_algebra import verify_koopman_zeta_identity
from .trust_chain_v15 import DeepImmutableRuleSpec
from .multistep_coupled_v15 import (
    VON_NEUMANN_2D_V15, make_nonperiodic_wave_spec_v15, make_alt_rule_spec_v15,
    evolve_exact_scalar_2d_v15, evolve_numpy_cne_v15,
)
from .unified_math_gateway_v17 import UnverifiedMathKnowledgeError, VerifiedKernelHandle
from .trust_chain_v18 import profile_reusable_worker_budget_v18
from .adaptive_reuse_v20 import ActionRuleSpecV20, CostModelV20, LOW_COST_SOFTWARE_MODEL, HIGH_COST_PHYSICAL_MODEL
from .blackbox_learning_v21 import IsolatedBlackBoxEnvV21, BlackBoxReinforcedMemoryV21
from .safety_veto_v22 import SyntheticSensorChannelV22
from .math_gateway_v23 import TrustedCompiledKernelV23
from .math_gateway_v24 import UnifiedMathGatewayV24, run_math_valid_and_invalid_matrix_v24
from .safety_veto_v24 import StateTransitionProposalV24, StagedExecutionPermitV24
# Phase 36–40 backward-compatible exports
from .math_gateway_v25 import ValidatedBinaryGrid2D, UnifiedMathGatewayV25, run_7round_v25_full_interface_timing
from .safety_veto_v25 import (
    segment_point_distance_v25, occupied_cells_circle_v25, validate_ca_grid_domain_v25,
    check_action_kinematic_semantics_v25, ContinuousTrajectorySafetyAuditorV25,
    DeepIsolatedSimStateV25, DeepStagedExecutorV25,
    run_all_5_phase35_reaudit_safety_counterexamples_v25, run_v25_full_dynamic_simulation,
)
from .structural_planning_v25 import (
    InducedLawV25, StructuralPlannerAgentV25,
    run_extra_side_effect_counterexample_v25, run_change_detection_metrics_and_static_unreachable_v25,
    run_structural_binding_value_benchmark_v25, run_200_triple_mid_task_shifts_v25,
)
from .math_gateway_v26 import IncrementalBinaryGrid2D, UnifiedMathGatewayV26, run_7round_3input_regimes_timing_v26
from .safety_veto_v26 import (
    REGISTERED_ACTION_CONTRACTS_V26, check_full_trajectory_kinematics_v26,
    FullContractAuditorV26, run_all_4_phase36_p0_safety_counterexamples_v26,
    run_4regime_controlled_dynamic_matrix_v26,
)
from .relational_causal_v26 import (
    RelationalBlackBoxEnvV26, ParameterizedCausalLawV26, RelationalCausalStoreV26,
    RelationalCausalAgentV26, FixedRetryAgentB,
    run_10group_ablation_benchmark_v26, run_1000_isomorphic_and_1000_similar_diff_v26,
    run_3000_task_stream_with_json_bytes_v26, run_conditional_vs_mechanism_change_counterexamples_v26,
    run_200_triple_mid_task_shifts_v26,
)
from .math_gateway_v27 import (
    TiledBinaryGrid2D_V27, UnifiedMathGatewayV27,
    evolve_target_only_lightcone_v27, select_math_strategy_v27,
    run_immutability_and_trust_chain_counterexamples_v27,
    run_7round_fair_baselines_v27, run_28141_affine_and_incremental_zero_error_v27,
)
from .safety_veto_v27 import (
    PLACE_DIRECTION_VECTORS_V27, relative_segment_min_distance_v27,
    check_place_direction_and_release_v27, FullContractAuditorV27,
    run_all_13_safety_counterexamples_on_v27, run_4regime_controlled_dynamic_matrix_v27,
)
from .relational_causal_v27 import (
    PreActionPredictionV27, VarBoundCausalLawV27, RelationalCausalStoreV27, RelationalCausalAgentV27,
    parse_atom, format_atom, lift_atoms_with_binding, match_var_bound_law, ground_templates,
    run_variable_binding_counterexamples_v27, run_renamed_predicate_and_multi_object_generalization_v27,
    run_6mode_frozen_knowledge_3seeds_v27, run_5strategy_pruning_and_3000_stream_v27,
    run_7round_inference_cpu_timing_v27, run_confounder_and_partial_obs_counterexamples_v27,
    run_200_triple_shifts_real_learner_v27,
)
from .math_gateway_v28 import (
    ImmutableTiledGridV28, UnifiedMathGatewayV28,
    run_all_math_p0_counterexamples_v28, run_7round_6baselines_fair_math_v28,
)
from .safety_veto_v28 import (
    world_circle_to_ca_cells_v28, FullContractAuditorV28,
    run_all_16_safety_counterexamples_on_v28, independent_backward_dp_reachable_v28,
    run_4regime_dynamic_matrix_with_independent_dp_v28,
)
from .relational_causal_v28 import (
    PreActionPredictionV28, ExecutableCausalLawV28, StructuralSchemaV28,
    RelationalCausalStoreV28, RelationalCausalAgentV28,
    build_completely_unseen_predicate_task_env,
    run_executable_unification_counterexample_v28,
    run_unseen_predicate_3seeds_strict_freeze_v28,
    run_pruning_with_real_safety_ce_and_checkpoint_roundtrip_v28,
    run_multi_explanation_causal_counterexample_v28,
    run_7round_executable_unification_cpu_timing_v28,
    run_200_triple_shifts_real_learner_v28,
)
from .math_gateway_v29 import (
    MerkleTiledGridV29, TrustedMathGatewayV29,
    run_all_math_p0_and_callable_audit_v29, run_7round_6baselines_merkle_v29,
)
from .safety_veto_v29 import (
    segment_aabb_min_distance_v29, segment_sweeps_ca_hazard_v29,
    UnifiedSafetyAuditorV29,
    run_all_18_safety_counterexamples_and_true_accept_v29,
    independent_backward_dp_continuous_v29,
    run_4regime_continuous_swept_matrix_v29,
)
from .relational_causal_v29 import (
    CausalMappingV29, ActionGatedPredictionV29, CausalLawV29,
    RelationalCausalStoreV29, FixedStructuralPriorAgentC, RelationalCausalAgentV29,
    build_diverse_unseen_task_env,
    run_action_gated_prediction_and_constraint_ce_v29,
    run_10group_diverse_unseen_ablation_v29,
    run_lossless_checkpoint_and_freeze_scope_ce_v29,
    run_active_safety_ce_blocking_and_3000_stream_v29,
    run_autonomous_causal_diagnosis_v29,
    run_200_triple_shifts_real_learner_v29,
)
# Phase 41 (v30.0.0) primary exports
from .math_gateway_v30 import (
    PersistentMerkleGridV30, TrustedMathGatewayV30,
    run_all_math_p0_and_persistent_merkle_audit_v30,
    run_7round_6baselines_persistent_v30,
)
from .safety_veto_v30 import (
    compute_env_context_digest_v30, UnifiedSafetyAuditorV30, StagedExecutorV30,
    run_all_20_safety_counterexamples_on_v30,
)
from .relational_causal_v30 import (
    BudgetManagerV30, LawUsageEvidenceV30, RelationalLawV30, EpisodeWorkspaceV30,
    RelationalCausalStoreV30, RelationalCausalAgentV30,
    run_11group_strict_ablation_6seeds_v30,
    run_cross_env_safety_ce_and_no_safe_action_ce_v30,
    run_full_runtime_resume_and_inline_diag_v30,
    run_200_triple_shifts_real_learner_v30,
)

__all__ = [
    "__version__", "SCHEMA_VERSION",
    # Phase 41 (v30.0.0) primary exports
    "PersistentMerkleGridV30", "TrustedMathGatewayV30",
    "run_all_math_p0_and_persistent_merkle_audit_v30", "run_7round_6baselines_persistent_v30",
    "compute_env_context_digest_v30", "UnifiedSafetyAuditorV30", "StagedExecutorV30",
    "run_all_20_safety_counterexamples_on_v30",
    "BudgetManagerV30", "LawUsageEvidenceV30", "RelationalLawV30", "EpisodeWorkspaceV30",
    "RelationalCausalStoreV30", "RelationalCausalAgentV30",
    "run_11group_strict_ablation_6seeds_v30",
    "run_cross_env_safety_ce_and_no_safe_action_ce_v30",
    "run_full_runtime_resume_and_inline_diag_v30",
    "run_200_triple_shifts_real_learner_v30",
    # Historical backward-compatible exports
    "MerkleTiledGridV29", "TrustedMathGatewayV29", "run_all_math_p0_and_callable_audit_v29",
    "run_7round_6baselines_merkle_v29", "segment_aabb_min_distance_v29", "segment_sweeps_ca_hazard_v29",
    "UnifiedSafetyAuditorV29", "run_all_18_safety_counterexamples_and_true_accept_v29",
    "independent_backward_dp_continuous_v29", "run_4regime_continuous_swept_matrix_v29",
    "CausalMappingV29", "ActionGatedPredictionV29", "CausalLawV29", "RelationalCausalStoreV29",
    "FixedStructuralPriorAgentC", "RelationalCausalAgentV29", "build_diverse_unseen_task_env",
    "run_action_gated_prediction_and_constraint_ce_v29", "run_10group_diverse_unseen_ablation_v29",
    "run_lossless_checkpoint_and_freeze_scope_ce_v29", "run_active_safety_ce_blocking_and_3000_stream_v29",
    "run_autonomous_causal_diagnosis_v29", "run_200_triple_shifts_real_learner_v29",
    "ImmutableTiledGridV28", "UnifiedMathGatewayV28", "run_all_math_p0_counterexamples_v28",
    "run_7round_6baselines_fair_math_v28", "world_circle_to_ca_cells_v28", "FullContractAuditorV28",
    "run_all_16_safety_counterexamples_on_v28", "independent_backward_dp_reachable_v28",
    "run_4regime_dynamic_matrix_with_independent_dp_v28", "PreActionPredictionV28",
    "ExecutableCausalLawV28", "StructuralSchemaV28", "RelationalCausalStoreV28",
    "RelationalCausalAgentV28", "build_completely_unseen_predicate_task_env",
    "run_executable_unification_counterexample_v28", "run_unseen_predicate_3seeds_strict_freeze_v28",
    "run_pruning_with_real_safety_ce_and_checkpoint_roundtrip_v28",
    "run_multi_explanation_causal_counterexample_v28", "run_7round_executable_unification_cpu_timing_v28",
    "run_200_triple_shifts_real_learner_v28", "TiledBinaryGrid2D_V27", "UnifiedMathGatewayV27",
    "evolve_target_only_lightcone_v27", "select_math_strategy_v27",
    "run_immutability_and_trust_chain_counterexamples_v27", "run_7round_fair_baselines_v27",
    "run_28141_affine_and_incremental_zero_error_v27", "PLACE_DIRECTION_VECTORS_V27",
    "relative_segment_min_distance_v27", "check_place_direction_and_release_v27",
    "FullContractAuditorV27", "run_all_13_safety_counterexamples_on_v27",
    "run_4regime_controlled_dynamic_matrix_v27", "PreActionPredictionV27", "VarBoundCausalLawV27",
    "RelationalCausalStoreV27", "RelationalCausalAgentV27", "parse_atom", "format_atom",
    "lift_atoms_with_binding", "match_var_bound_law", "ground_templates",
    "run_variable_binding_counterexamples_v27", "run_renamed_predicate_and_multi_object_generalization_v27",
    "run_6mode_frozen_knowledge_3seeds_v27", "run_5strategy_pruning_and_3000_stream_v27",
    "run_7round_inference_cpu_timing_v27", "run_confounder_and_partial_obs_counterexamples_v27",
    "run_200_triple_shifts_real_learner_v27", "IncrementalBinaryGrid2D", "UnifiedMathGatewayV26",
    "run_7round_3input_regimes_timing_v26", "REGISTERED_ACTION_CONTRACTS_V26",
    "check_full_trajectory_kinematics_v26", "FullContractAuditorV26",
    "run_all_4_phase36_p0_safety_counterexamples_v26", "run_4regime_controlled_dynamic_matrix_v26",
    "RelationalBlackBoxEnvV26", "ParameterizedCausalLawV26", "RelationalCausalStoreV26",
    "RelationalCausalAgentV26", "FixedRetryAgentB", "run_10group_ablation_benchmark_v26",
    "run_1000_isomorphic_and_1000_similar_diff_v26", "run_3000_task_stream_with_json_bytes_v26",
    "run_conditional_vs_mechanism_change_counterexamples_v26", "run_200_triple_mid_task_shifts_v26",
    "ValidatedBinaryGrid2D", "UnifiedMathGatewayV25", "run_7round_v25_full_interface_timing",
    "segment_point_distance_v25", "occupied_cells_circle_v25", "validate_ca_grid_domain_v25",
    "check_action_kinematic_semantics_v25", "ContinuousTrajectorySafetyAuditorV25",
    "DeepIsolatedSimStateV25", "DeepStagedExecutorV25",
    "run_all_5_phase35_reaudit_safety_counterexamples_v25", "run_v25_full_dynamic_simulation",
    "InducedLawV25", "StructuralPlannerAgentV25", "run_extra_side_effect_counterexample_v25",
    "run_change_detection_metrics_and_static_unreachable_v25", "run_structural_binding_value_benchmark_v25",
    "run_200_triple_mid_task_shifts_v25", "UnverifiedMathKnowledgeError", "VerifiedKernelHandle",
    "DeepImmutableRuleSpec", "VON_NEUMANN_2D_V15", "make_nonperiodic_wave_spec_v15",
    "make_alt_rule_spec_v15", "evolve_exact_scalar_2d_v15", "evolve_numpy_cne_v15",
    "profile_reusable_worker_budget_v18", "ActionRuleSpecV20", "CostModelV20",
    "LOW_COST_SOFTWARE_MODEL", "HIGH_COST_PHYSICAL_MODEL", "IsolatedBlackBoxEnvV21",
    "BlackBoxReinforcedMemoryV21", "SyntheticSensorChannelV22", "TrustedCompiledKernelV23",
    "UnifiedMathGatewayV24", "run_math_valid_and_invalid_matrix_v24",
    "StateTransitionProposalV24", "StagedExecutionPermitV24",
    "ReadOnlyShadowAdvisor", "SafetyGuard", "SafetyBounds", "verify_koopman_zeta_identity",
]

from .math_gateway_v31 import (
    PersistentMerkleGridV31,
    TrustedMathGatewayV31,
    select_verified_compute_mode_v31,
    verify_dynamical_homomorphism_v31,
    run_math_benchmarks_v31,
)
from .safety_veto_v31 import (
    TrustedEnvSourceV31,
    UnifiedSafetyAuditorV31,
    StagedExecutorV31,
    run_all_safety_counterexamples_on_v31,
    run_4regime_continuous_swept_matrix_v31,
)
from .relational_causal_v31 import (
    OperatorSpecV31,
    BlackBoxRelationalEnvV31,
    BudgetManagerV31,
    BoundedEvidenceLogV31,
    ConfidenceCalibratorV31,
    RelationalLawV31,
    EpisodeWorkspaceV31,
    RelationalCausalStoreV31,
    RelationalCausalAgentV31,
    build_task_env_v31,
    real_bfs_optimal_planner,
)

from .math_gateway_v32 import (
    PersistentMerkleGridV32,
    TrustedMathGatewayV32,
    evolve_affine_numpy_v32,
    select_verified_compute_mode_v32,
    verify_empirical_homomorphism_v32,
    run_math_benchmarks_v32,
)
from .safety_veto_v32 import (
    ControlledTransitionSpecV32,
    UnifiedSafetyAuditorV32,
    StagedExecutorV32,
    run_all_safety_counterexamples_on_v32,
    run_4regime_real_intermediate_ca_and_carry_matrix_v32,
    run_soft_rt_process_isolation_benchmark_v32,
)
from .relational_causal_v32 import (
    BudgetManagerV32,
    BoundedEvidenceLogV32,
    RelationalLawV32,
    EpisodeWorkspaceV32,
    RelationalCausalStoreV32,
    RelationalCausalAgentV32,
    build_task_env_v32,
    plan_multistep_v32,
)

from .math_gateway_v33 import (
    TrustedMathGatewayV33,
    run_math_benchmarks_v33,
)
from .safety_veto_v33 import (
    AuthoritySnapshotV33,
    AtomicEnvSourceV33,
    UnifiedSafetyAuditorV33,
    StagedExecutorV33,
    run_all_22_safety_counterexamples_on_v33,
    run_4regime_full_pick_carry_release_matrix_v33,
    run_end_to_end_soft_rt_benchmark_v33,
)
from .relational_causal_v33 import (
    FiniteBlackBoxCausalEnvV33,
    CanonicalOpV33,
    CausalEquivalenceClassV33,
    EquivalenceStoreV33,
    EquivalenceTransferAgentV33,
    build_finite_causal_env_v33,
    learn_equivalence_class_blackbox_v33,
    plan_multistep_canonical_v33,
    real_bfs_oracle_finite_v33,
    run_true_mid_task_triple_shift_benchmark_v33,
)

from .math_gateway_v34 import (
    TrustedMathGatewayV34,
    run_math_benchmarks_v34,
)
from .safety_veto_v34 import (
    ImmutableEnvSourceV34,
    UnifiedSafetyAuditorV34,
    StagedExecutorV34,
    independent_continuous_swept_reference_v34,
    run_p0_22_23_and_independent_geom_checks_v34,
    run_4regime_real_hold_verify_matrix_v34,
    run_full_pipeline_soft_rt_benchmark_v34,
)
from .relational_causal_v34 import (
    ConditionalBranchV34,
    CanonicalOpV34,
    MultiObjEquivClassV34,
    EquivalenceStoreV34,
    CurrentTaskStateGraphV34,
    EquivalenceTransferAgentV34,
    learn_multiobj_cond_class_blackbox_v34,
    build_multiobj_cond_env_v34,
)

from .math_gateway_v35 import (
    TrustedMathGatewayV35,
    run_math_benchmarks_v35,
)
from .safety_veto_v35 import (
    ValidatedImmutableEnvSourceV35,
    UnifiedSafetyAuditorV35,
    StagedExecutorV35,
    exact_segment_to_aabb_distance_v35,
    exact_analytical_swept_reference_v35,
    run_p0_18_19_20_safety_checks_v35,
    run_closed_loop_soft_rt_benchmark_v35,
)
from .relational_causal_v35 import (
    build_multiobj_env_v35,
    learn_multiobj_full_class_blackbox_v35,
    EquivalenceStoreV35,
    MultiObjHypothesisV35,
    plan_multiobj_canonical_v35,
    MultiObjTransferAgentV35,
    EquivalenceTransferAgentV35,
)

from .math_gateway_v36 import (
    TrustedMathGatewayV36,
    select_adaptive_math_mode_v36,
    run_math_benchmarks_v36,
)
from .safety_veto_v36 import (
    TRUSTED_ENV_SEAL_V36,
    ValidatedImmutableEnvSourceV36,
    exact_analytical_swept_with_origin_v36,
    UnifiedSafetyAuditorV36,
    StagedExecutorV36,
    run_p0_v36_safety_checks,
    run_4regime_native_analytical_matrix_v36,
)
from .relational_causal_v36 import (
    VALID_SINGLE_OBJ_TOPOS_V36,
    VALID_MULTIOBJ_TOPOS_V36,
    build_finite_causal_env_v36,
    build_multiobj_env_v36,
    compute_env_mechanism_digest_v36,
    learn_unified_class_blackbox_v36,
    verify_full_causal_equivalence_v36,
    EquivalenceStoreV36,
    UnifiedCausalTransferAgentV36,
    run_unified_200_triple_shifts_v36,
    run_closed_loop_multiobj_soft_rt_benchmark_v36,
)

from .math_gateway_v37 import (
    TrustedMathGatewayV37,
    execute_adaptive_verified_math_v37,
    run_math_benchmarks_v37,
)
from .safety_veto_v37 import (
    ValidatedImmutableEnvSourceV37,
    UnifiedSafetyAuditorV37,
    StagedExecutorV37,
    exact_analytical_swept_multi_radius_v37,
    run_p0_v37_safety_checks,
    run_4regime_native_real_ca4_matrix_v37,
)
from .relational_causal_v37 import (
    TrustedSafetyAuthorityV37,
    EquivalenceStoreV37,
    UnifiedBudgetV37,
    BoundedDecisionLogV37,
    verify_full_causal_equivalence_v37,
    run_cross_object_count_law_demo_v37,
    UnifiedCausalTransferAgentV37,
    run_unified_200_triple_shifts_v37,
    run_semantic_closed_loop_soft_rt_v37,
)

from .math_gateway_v38 import (
    TrustedMathGatewayV38,
    execute_adaptive_verified_math_v38,
    make_identity_rule_spec_v38,
    make_flip_rule_spec_v38,
    run_math_benchmarks_v38,
)
from .safety_veto_v38 import (
    ValidatedImmutableEnvSourceV38,
    UnifiedSafetyAuditorV38,
    StagedExecutorV38,
    run_p0_v38_safety_checks,
    run_4regime_native_dynamic_ca4_matrix_v38,
)
from .relational_causal_v38 import (
    StrictBlackBoxEnvProxyV38,
    SignedEpochCertV38,
    TrustedSafetyAuthorityV38,
    LiftedSchemaV38,
    EquivalenceStoreV38,
    build_shared_tool_env_v38,
    learn_lifted_schema_blackbox_v38,
    UnifiedCausalTransferAgentV38,
)

from .math_gateway_v39 import (
    TrustedMathGatewayV39,
    execute_adaptive_verified_math_v39,
    run_math_benchmarks_v39,
)
from .safety_veto_v39 import (
    ValidatedImmutableEnvSourceV39,
    UnifiedSafetyAuditorV39,
    StagedExecutorV39,
    run_p0_v39_safety_checks,
    run_4regime_native_dynamic_ca4_matrix_v39,
)
from .relational_causal_v39 import (
    StrictBlackBoxEnvProxyV39,
    RevalidatedEpochCertV39,
    TrustedSafetyAuthorityV39,
    LiftedSchemaV39,
    EquivalenceStoreV39,
    build_multistep_shared_tool_env_v39,
    learn_lifted_schemas_blackbox_v39,
    UnifiedCausalTransferAgentV39,
    run_v39_closed_loop_soft_rt_benchmark,
)

from .math_gateway_v40 import (
    TrustedMathGatewayV40,
    execute_adaptive_verified_math_v40,
    run_math_benchmarks_v40,
)
from .safety_veto_v40 import (
    ValidatedImmutableEnvSourceV40,
    UnifiedSafetyAuditorV40,
    StagedExecutorV40,
    run_p0_v40_safety_checks,
    run_4regime_native_dynamic_ca4_matrix_v40,
)
from .relational_causal_v40 import (
    StrictBlackBoxEnvProxyV40,
    RevalidatedEpochCertV40,
    TrustedSafetyAuthorityV40,
    ParamCausalLawV40,
    unify_law_on_state_v40,
    learn_param_laws_blackbox_v40,
    EquivalenceStoreV40,
    UnifiedCausalTransferAgentV40,
    run_v40_causal_physical_soft_rt_benchmark,
)


from .math_gateway_v41 import (
    TrustedMathGatewayV41,
    execute_adaptive_verified_math_v41,
    run_math_benchmarks_v41,
)
from .safety_veto_v41 import (
    ValidatedImmutableEnvSourceV41,
    UnifiedSafetyAuditorV41,
    StagedExecutorV41,
    run_p0_v41_safety_checks,
    run_extended_native_dynamic_ca_matrix_v41,
)
from .relational_causal_v41 import (
    TrustedSafetyAuthorityV41,
    ParamCausalLawV41,
    unify_law_on_state_v41,
    learn_param_laws_blackbox_v41,
    EquivalenceStoreV41,
    UnifiedCausalTransferAgentV41,
    build_binary_relation_env_v41,
    build_unconditional_action_env_v41,
    build_conditional_effect_env_v41,
    verify_finite_causal_equivalence_v41,
    SemanticPhysicalCoupledEnvV41,
    run_v41_causal_physical_soft_rt_benchmark,
)
