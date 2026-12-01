"""dkb_sdk/agent.py — Portable Embodied Knowledge Agent (v9.0.0)."""

from dataclasses import dataclass
import json
import time
from typing import Any, Dict, Hashable, List, Optional, Sequence
import numpy as np

from .protocols import EmbodiedEnvAdapter
from .active_subspace import ActiveSubspaceManager
from .dormant_store import DormantKnowledgeStore
from .prediction_monitor import PredictionMonitor
from .conditional_rule_engine import ConditionalRuleEngine
from .causal_compression import CausalCompressionEngine, CompressionConfig
from .structure_matcher import compute_causal_fingerprints


SCHEMA_VERSION = "41.0.0"


@dataclass
class AblationConfig:
    use_inhibition: bool = True
    use_quotient_tabu: bool = True
    use_dormant_wakeup: bool = True
    use_rls_correction: bool = True
    use_rule_generation: bool = True
    use_persistent_reuse: bool = True
    freeze_rule_feedback: bool = False


class PortableDKBAgent:
    def __init__(
        self, mode: str = "dynamic", compression: Optional[CompressionConfig] = None,
        ablation: Optional[AblationConfig] = None, allow_candidate_exploration: bool = False,
        forgetting: float = 0.99, ridge_eps: float = 0.0, weight_clip_bound: Optional[float] = None,
        seed: int = 20262001, max_active: int = 6, omp_r2_gain_thresh: float = 0.015, verify_reward_thresh: float = 0.85,
    ):
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.ablation = ablation or (AblationConfig() if mode == "dynamic" else AblationConfig(False, False, False, False, False, False, True))
        comp = compression or CompressionConfig()
        self.active = ActiveSubspaceManager(max_active, omp_r2_gain_thresh, forgetting, ridge_eps, weight_clip_bound)
        self.dormant = DormantKnowledgeStore(forgetting=forgetting, ridge_eps=ridge_eps)
        self.monitor = PredictionMonitor(self.ablation.use_inhibition, self.ablation.use_quotient_tabu)
        self.rule_engine = ConditionalRuleEngine(verify_reward_thresh, 4, 0.50, 0.38, 2.0, self.ablation.use_rule_generation, self.ablation.use_persistent_reuse, allow_candidate_exploration, self.ablation.freeze_rule_feedback)
        self.compression = CausalCompressionEngine(config=comp)
        self.feature_names: List[str] = []
        self.feature_fingerprints: Optional[np.ndarray] = None
        self.first_learn_cpu_ms: float = 0.0

    def discover_initial(self, train_adapters: Sequence[EmbodiedEnvAdapter], rounds: int = 2, steps_per_ep: int = 45) -> Dict[str, Any]:
        t_cpu0 = time.process_time()
        X_list, y_list, disp_list = [], [], []
        d = train_adapters[0].feature_dim
        self.feature_names = list(train_adapters[0].feature_names)
        w_boot = np.zeros(d, dtype=np.float64)
        for rd in range(rounds):
            for adapter in train_adapters:
                obs = adapter.reset(); self.monitor.reset_episode()
                for _ in range(steps_per_ep):
                    safe_acts = adapter.get_safe_actions(obs)
                    if not safe_acts: break
                    act = safe_acts[int(self.rng.integers(0, len(safe_acts)))] if (rd == 0 or self.rng.random() < 0.25) else max(safe_acts, key=lambda a: float(np.dot(w_boot, adapter.extract_full_features(obs, a, True))))
                    phi = adapter.extract_full_features(obs, act, True)
                    fb = adapter.step(act)
                    bucket = adapter.get_state_bucket(fb.obs, True); self.monitor.visited_buckets[bucket] += 1
                    eff_y = fb.reward - (0.30 if self.monitor.visited_buckets[bucket] >= 3 and fb.progress_delta <= 0.0 else 0.0)
                    X_list.append(phi); y_list.append(float(eff_y)); disp_list.append(bool(fb.state_displacement > 0.35))
                    obs = fb.obs
                    if fb.done: break
            if rd == 0 and X_list:
                X0, y0 = np.asarray(X_list, dtype=np.float64), np.asarray(y_list, dtype=np.float64)
                w_boot = np.linalg.solve(X0.T @ X0 + 0.5 * np.eye(d), X0.T @ y0)
        X, y = np.asarray(X_list, dtype=np.float64), np.asarray(y_list, dtype=np.float64)
        act_s = self.active.fit_omp(X, y)
        self.dormant.fit_reserve(X, y, self.active.active_indices)
        self.feature_fingerprints = compute_causal_fingerprints(X, y, np.asarray(disp_list, dtype=bool))
        self.first_learn_cpu_ms = round((time.process_time() - t_cpu0) * 1000.0, 3)
        return {"raw_samples": len(y), "fit_r2": act_s["fit_r2"], "first_learn_cpu_ms": self.first_learn_cpu_ms}

    def run_episode(self, adapter: EmbodiedEnvAdapter, ep_id: int = 0) -> Dict[str, Any]:
        t_cpu0 = time.process_time()
        obs = adapter.reset(); self.monitor.reset_episode(); self.rule_engine.reset_episode(); self.compression.reset_episode(); self.dormant.sleep()
        steps, collisions, estops, success, done = 0, 0, 0, False, False
        rule_pref, rule_bonus, loop_rec = None, 0.0, 0
        ab = self.ablation
        while not done:
            ctx = adapter.get_context_signature(obs); bucket = adapter.get_state_bucket(obs, True); safe_acts = adapter.get_safe_actions(obs)
            if not safe_acts:
                act, pred_y = adapter.get_safe_hold_action(obs), -1.0
            else:
                cand = [a for a in safe_acts if not self.monitor.is_inhibited(ctx, a)] if ab.use_inhibition else safe_acts
                if not cand: cand = safe_acts
                ew = self.dormant.woken_weights if (ab.use_dormant_wakeup or ab.use_persistent_reuse) else None
                req = self.active.required_indices(ew)
                scores = {}
                for a in cand:
                    sc = self.active.score_subset(req, adapter.extract_feature_subset(obs, a, req, True), extra_weights=ew, include_intercept=True, intercept_override=self.dormant.woken_intercept if ew else None)
                    if ab.use_quotient_tabu and (loop_rec > 0 or self.monitor.visited_buckets[bucket] >= 2): sc -= self.monitor.quotient_tabu_penalty(bucket, a)
                    if rule_pref is not None and a == rule_pref: sc += rule_bonus
                    scores[a] = sc
                if ab.use_rule_generation and self.rule_engine.has_pending_exploration:
                    ea = self.rule_engine.select_exploration_action(cand, scores)
                    act = ea if ea is not None else max(cand, key=lambda a: scores[a])
                else:
                    act = max(cand, key=lambda a: scores[a])
                pred_y = scores[act]
            phi_pre = adapter.extract_full_features(obs, act, True) if ((ab.use_rule_generation or ab.use_persistent_reuse) and (self.rule_engine.has_pending_exploration or self.rule_engine.active_exec_id is not None)) else None
            fb = adapter.step(act)
            actual = fb.info.get("actual_executed_action", act); sev = bool(fb.collision or fb.estop_triggered)
            steps += 1; collisions += int(fb.collision); estops += int(fb.estop_triggered); done, success = fb.done, fb.success
            ev = self.monitor.observe(ctx, actual, pred_y, fb.reward, fb.progress_delta, fb.state_displacement, fb.stall_detected, adapter.get_state_bucket(fb.obs, True), bucket)
            if loop_rec > 0: loop_rec -= 1
            if (ab.use_rule_generation or ab.use_persistent_reuse) and (self.rule_engine.has_pending_exploration or self.rule_engine.active_exec_id is not None):
                if phi_pre is None: phi_pre = adapter.extract_full_features(obs, actual, True)
                nr = self.rule_engine.on_post_step_outcome(act, actual, ctx, phi_pre, fb.reward, fb.progress_delta, fb.stall_detected, sev, ep_id, self.dormant.reserve, bucket, time.perf_counter())
                if nr is not None:
                    if ab.use_dormant_wakeup: self.dormant.activate_explicit(nr.wake_weights)
                    rule_pref = None
            if ev.is_stall or ev.is_surprise:
                rule_pref = None; reused = None
                if ab.use_rule_generation or ab.use_persistent_reuse:
                    if phi_pre is None: phi_pre = adapter.extract_full_features(obs, actual, True)
                    reused, _ = self.rule_engine.on_failure(ev.trigger_signature, ctx, actual, phi_pre, bucket, time.perf_counter())
                if reused is not None:
                    if ab.use_dormant_wakeup: self.dormant.activate_explicit(reused.wake_weights)
                    rule_pref, rule_bonus = reused.preferred_action, 2.0 + 3.0 * reused.wilson_lcb
                elif ab.use_dormant_wakeup and self.dormant.dormant_indices and len(safe_acts) > 1:
                    d_i = self.dormant.dormant_indices
                    self.dormant.wake_orthogonal_subspace(actual, [a for a in safe_acts if a != actual], {a: adapter.extract_feature_subset(obs, a, d_i, True) for a in safe_acts}, d_i, self.active.active_indices)
            elif ev.is_loop:
                if ab.use_quotient_tabu: loop_rec = 6
            elif fb.progress_delta > 0.25 and not fb.stall_detected and loop_rec == 0:
                if self.dormant.woken_weights: self.dormant.sleep()
                rule_pref = None; self.monitor.clear_inhibited(ctx)
            elif ab.use_rls_correction and abs(ev.prediction_error) > 0.8 and not ev.is_stall:
                act_v = adapter.extract_feature_subset(obs, actual, self.active.active_indices, True) if self.active.active_indices else np.array([])
                self.active.update_weights_rls(act_v, fb.reward)
                if self.dormant._gram_A is not None:
                    self.dormant.update_sufficient_stats_online(adapter.extract_full_features(obs, actual, True), fb.reward)
            obs = fb.obs
        return {"success": success, "steps": steps, "collisions": collisions, "estop_triggers": estops, "cpu_ms": (time.process_time() - t_cpu0) * 1000.0}

    def export_json(self, path: str) -> Dict[str, Any]:
        payload = {"schema_version": SCHEMA_VERSION, "mode": self.mode, "feature_names": self.feature_names, "active_subspace": self.active.to_dict(), "dormant_store": self.dormant.to_dict(), "conditional_rule_engine": self.rule_engine.to_dict()}
        with open(path, "w", encoding="utf-8") as f: json.dump(payload, f, ensure_ascii=False, indent=2)
        return payload

    def load_json(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as f: data = json.load(f)
        if data.get("schema_version") != SCHEMA_VERSION: raise ValueError(f"Unsupported schema: {data.get('schema_version')}")
        self.feature_names = list(data.get("feature_names", []))
        self.active.load_dict(data["active_subspace"]); self.dormant.load_dict(data["dormant_store"]); self.rule_engine.load_dict(data["conditional_rule_engine"])
