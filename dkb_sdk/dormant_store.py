"""
dkb_sdk/dormant_store.py — Unified Unconstrained/Regularized Dormant Store (v8.0.0)
====================================================================================
Matches `ActiveSubspaceManager` v8.0.0 fit_mode labels (`UNCONSTRAINED_EXACT_OLS` vs
`REGULARIZED_RIDGE` vs `HEURISTIC_ARCHIVE_PROMOTION`) and persists full Gram/RHS.
"""

import time
from typing import Dict, Hashable, List, Optional, Sequence, Set, Tuple
import numpy as np


class DormantKnowledgeStore:
    def __init__(
        self,
        min_abs_weight: float = 0.06,
        min_marginal_r2: float = 0.003,
        max_wake_dims: int = 3,
        forgetting: float = 0.99,
        ridge_eps: float = 0.0,
    ):
        self.min_abs_weight = float(min_abs_weight)
        self.min_marginal_r2 = float(min_marginal_r2)
        self.max_wake_dims = int(max_wake_dims)
        self.forgetting = float(forgetting)
        self.ridge_eps = float(ridge_eps)

        self.reserve: Dict[int, Dict[str, object]] = {}
        self.woken_weights: Dict[int, float] = {}
        self.woken_intercept: Optional[float] = None
        self.woken_exact_indices: Set[int] = set()
        self.woken_heuristic_indices: Set[int] = set()
        self.last_wakeup_mode: str = "NONE"

        self._active_order: List[int] = []
        self._gram_A: Optional[np.ndarray] = None
        self._rhs_y: Optional[np.ndarray] = None
        self.stats_version: int = 0
        self.wakeup_events: int = 0
        self.archive_promotions: int = 0
        self.sleep_events: int = 0
        self.wakeup_cpu_s: float = 0.0

    def fit_reserve(self, X: np.ndarray, y: np.ndarray, active_indices: Sequence[int]) -> Dict[int, Dict[str, object]]:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n, d = X.shape
        active_list = sorted(int(i) for i in active_indices)
        self._active_order = active_list
        active_set = set(active_list)
        ss_tot = max(float(np.sum((y - np.mean(y)) ** 2)), 1e-12)
        ones = np.ones((n, 1), dtype=np.float64)

        A_full = np.hstack([ones, X])
        self._gram_A = A_full.T @ A_full
        self._rhs_y = A_full.T @ y
        self.stats_version += 1

        A_basis = np.hstack([ones, X[:, active_list]]) if active_list else ones
        pinv_A = np.linalg.pinv(A_basis)
        y_res = y - A_basis @ (pinv_A @ y)

        self.reserve.clear()
        for j in range(d):
            if j in active_set:
                continue
            col = X[:, j]
            std_j = float(np.std(col))
            if std_j < 1e-7:
                self.reserve[j] = {
                    "weight": 0.0, "schur_weight": 0.0, "schur_mse_gain": 0.0,
                    "marginal_r2": 0.0, "std": round(std_j, 8), "tier": "LOW_SIGNAL_ARCHIVE",
                }
                continue
            Aj = np.hstack([ones, col[:, None]])
            cj, _, _, _ = np.linalg.lstsq(Aj, y, rcond=None)
            wj = float(cj[1])
            r2_j = max(0.0, 1.0 - float(np.sum((y - Aj @ cj) ** 2)) / ss_tot)
            col_perp = col - A_basis @ (pinv_A @ col)
            denom = float(np.dot(col_perp, col_perp))
            w_schur = float(np.dot(col_perp, y_res)) / denom if denom > 1e-10 else 0.0
            mse_gain = (float(np.dot(col_perp, y_res)) ** 2) / (n * denom) if denom > 1e-10 else 0.0
            tier = (
                "CANDIDATE_DORMANT"
                if (abs(wj) >= self.min_abs_weight and r2_j >= self.min_marginal_r2) or (mse_gain >= 1e-3)
                else "LOW_SIGNAL_ARCHIVE"
            )
            self.reserve[j] = {
                "weight": round(wj, 6), "schur_weight": round(w_schur, 6),
                "schur_mse_gain": round(mse_gain, 6), "marginal_r2": round(r2_j, 6),
                "std": round(std_j, 6), "tier": tier,
            }
        return dict(self.reserve)

    def update_sufficient_stats_online(self, full_phi: np.ndarray, y_obs: float, forgetting: Optional[float] = None) -> None:
        if self._gram_A is None or self._rhs_y is None:
            return
        lam = self.forgetting if forgetting is None else float(forgetting)
        a = np.concatenate([[1.0], np.asarray(full_phi, dtype=np.float64)])
        if len(a) != self._gram_A.shape[0]:
            return
        self._gram_A = lam * self._gram_A + np.outer(a, a)
        self._rhs_y = lam * self._rhs_y + a * float(y_obs)
        self.stats_version += 1

    def solve_exact_joint_ols(
        self, active_indices: Sequence[int], wake_indices: Sequence[int], ridge_eps: Optional[float] = None
    ) -> Optional[Tuple[Dict[int, float], float, str]]:
        if self._gram_A is None or self._rhs_y is None:
            return None
        eps = self.ridge_eps if ridge_eps is None else float(ridge_eps)
        union_idx = sorted(set(int(i) for i in active_indices) | set(int(j) for j in wake_indices))
        cols = [0] + [i + 1 for i in union_idx]
        if max(cols) >= self._gram_A.shape[0]:
            return None
        G_sub = self._gram_A[np.ix_(cols, cols)].copy()
        g_sub = self._rhs_y[cols].copy()
        if eps > 0.0:
            for k in range(1, len(cols)):
                G_sub[k, k] += eps
        coef, _, _, _ = np.linalg.lstsq(G_sub, g_sub, rcond=None)
        fit_mode = "UNCONSTRAINED_EXACT_OLS" if eps <= 0.0 else "REGULARIZED_RIDGE"
        return {union_idx[k]: float(coef[k + 1]) for k in range(len(union_idx))}, float(coef[0]), fit_mode

    @property
    def dormant_indices(self) -> List[int]:
        return sorted(self.reserve.keys())

    def wake_orthogonal_subspace(
        self,
        failed_action: Hashable,
        alt_actions: Sequence[Hashable],
        feature_matrix_by_action: Dict[Hashable, np.ndarray],
        dormant_idx_order: Sequence[int],
        active_indices: Sequence[int],
    ) -> Tuple[Dict[int, float], Optional[float], str]:
        t0 = time.process_time()
        if not self.reserve or not alt_actions or failed_action not in feature_matrix_by_action:
            self.wakeup_cpu_s += time.process_time() - t0
            return {}, self.woken_intercept, "NONE"

        phi_fail = feature_matrix_by_action[failed_action]
        scored: List[Tuple[float, int, float, bool]] = []
        for pos, j in enumerate(dormant_idx_order):
            if j not in self.reserve:
                continue
            entry = self.reserve[j]
            w_marg = float(entry.get("weight", 0.0))
            schur_gain = float(entry.get("schur_mse_gain", 0.0))
            is_arch = (entry.get("tier") == "LOW_SIGNAL_ARCHIVE")
            max_diff, signed_diff = 0.0, 0.0
            for a_alt in alt_actions:
                if a_alt == failed_action or a_alt not in feature_matrix_by_action:
                    continue
                d_val = float(feature_matrix_by_action[a_alt][pos]) - float(phi_fail[pos])
                if abs(d_val) > max_diff:
                    max_diff, signed_diff = abs(d_val), d_val
            if max_diff > 1e-6:
                if not is_arch:
                    scored.append((max_diff * (max(abs(w_marg), 0.1) + 2.0 * schur_gain), j, w_marg, False))
                elif max_diff >= 0.25:
                    eff_w = w_marg if abs(w_marg) >= 0.05 else (0.35 if signed_diff > 0 else -0.35)
                    scored.append((max_diff * 0.25, j, eff_w, True))

        scored.sort(key=lambda x: x[0], reverse=True)
        chosen = scored[: self.max_wake_dims]
        new_exact = [j for _, j, _, is_a in chosen if not is_a]
        new_heur = [(j, wj) for _, j, wj, is_a in chosen if is_a]

        mode = "NONE"
        if new_exact and self._gram_A is not None:
            self.woken_exact_indices.update(new_exact)
            joint = self.solve_exact_joint_ols(active_indices, sorted(self.woken_exact_indices))
            if joint is not None:
                w_j, b_j, fit_mode = joint
                heur_keep = {k: v for k, v in self.woken_weights.items() if k in self.woken_heuristic_indices and k not in w_j}
                self.woken_weights = dict(w_j)
                self.woken_weights.update(heur_keep)
                self.woken_intercept = b_j
                mode = fit_mode

        if new_heur:
            for j, wj in new_heur:
                if j not in self.woken_exact_indices:
                    self.woken_weights[j] = wj
                    self.woken_heuristic_indices.add(j)
                    self.archive_promotions += 1
            mode = "MIXED_EXACT_AND_HEURISTIC" if mode in ("UNCONSTRAINED_EXACT_OLS", "REGULARIZED_RIDGE") else "HEURISTIC_ARCHIVE_PROMOTION"

        self.last_wakeup_mode = mode
        if self.woken_weights:
            self.wakeup_events += 1
        self.wakeup_cpu_s += time.process_time() - t0
        return dict(self.woken_weights), self.woken_intercept, mode

    def activate_explicit(self, weights: Dict[int, float], intercept_override: Optional[float] = None) -> None:
        t0 = time.process_time()
        for k, v in weights.items():
            self.woken_weights[int(k)] = float(v)
        if intercept_override is not None:
            self.woken_intercept = float(intercept_override)
        if weights:
            self.wakeup_events += 1
        self.wakeup_cpu_s += time.process_time() - t0

    def sleep(self, keep_indices: Optional[Set[int]] = None) -> None:
        if not self.woken_weights and self.woken_intercept is None:
            return
        if keep_indices:
            self.woken_weights = {k: v for k, v in self.woken_weights.items() if k in keep_indices}
            self.woken_exact_indices &= keep_indices
            self.woken_heuristic_indices &= keep_indices
        else:
            self.woken_weights.clear()
            self.woken_exact_indices.clear()
            self.woken_heuristic_indices.clear()
            self.woken_intercept = None
            self.last_wakeup_mode = "NONE"
        self.sleep_events += 1

    def to_dict(self) -> Dict[str, object]:
        return {
            "reserve": {str(k): v for k, v in self.reserve.items()},
            "active_order": list(self._active_order),
            "forgetting": self.forgetting,
            "ridge_eps": self.ridge_eps,
            "gram_A": np.round(self._gram_A, 10).tolist() if self._gram_A is not None else None,
            "rhs_y": np.round(self._rhs_y, 10).tolist() if self._rhs_y is not None else None,
            "stats_version": self.stats_version,
            "wakeup_events": self.wakeup_events,
            "archive_promotions": self.archive_promotions,
            "sleep_events": self.sleep_events,
        }

    def load_dict(self, data: Dict[str, object]) -> None:
        self.reserve = {int(k): dict(v) for k, v in data.get("reserve", {}).items()}
        self._active_order = [int(i) for i in data.get("active_order", [])]
        self.forgetting = float(data.get("forgetting", 0.99))
        self.ridge_eps = float(data.get("ridge_eps", 0.0))
        gA, ry = data.get("gram_A"), data.get("rhs_y")
        self._gram_A = np.asarray(gA, dtype=np.float64) if gA is not None else None
        self._rhs_y = np.asarray(ry, dtype=np.float64) if ry is not None else None
        self.stats_version = int(data.get("stats_version", 0))
        self.sleep()
        self.wakeup_events = int(data.get("wakeup_events", 0))
        self.archive_promotions = int(data.get("archive_promotions", 0))
