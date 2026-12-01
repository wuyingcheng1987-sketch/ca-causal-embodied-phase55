"""
dkb_sdk/active_subspace.py — True Ridge Consistency & Intercept-Only RLS Active Subspace (v9.0.0)
==================================================================================================
Section III Closures:
  1. When `ridge_eps > 0.0`, `fit_omp` solves the ACTUAL Ridge normal equations
     `(Ac^T Ac + diag([0, ridge_eps, ...])) c = Ac^T y` (closing GPT's fit_mode vs actual Ridge bug!).
  2. When `active_indices == []` (intercept-only model!), `update_weights_rls` updates `self.intercept`
     via 1D RLS on `[1.0]` (closing GPT's stuck intercept-only learning path!).
"""

from typing import Dict, List, Optional, Sequence
import numpy as np


class ActiveSubspaceManager:
    def __init__(
        self,
        max_active: int = 6,
        omp_r2_gain_thresh: float = 0.015,
        forgetting: float = 0.99,
        ridge_eps: float = 0.0,
        weight_clip_bound: Optional[float] = None,
    ):
        self.max_active = int(max_active)
        self.omp_r2_gain_thresh = float(omp_r2_gain_thresh)
        self.forgetting = float(forgetting)
        self.ridge_eps = float(ridge_eps)
        self.weight_clip_bound = None if weight_clip_bound is None else float(weight_clip_bound)

        self.feature_dim: int = 0
        self.intercept: float = 0.0
        self.active_indices: List[int] = []
        self.active_weights: Dict[int, float] = {}
        self.full_ridge_weights: Optional[np.ndarray] = None
        self.fit_mode: str = "NONE"

        self._rls_P: Optional[np.ndarray] = None
        self.rls_updates: int = 0

    def _current_fit_mode(self) -> str:
        if self.weight_clip_bound is not None:
            return "CONSTRAINED_CLIPPED_RLS"
        return "UNCONSTRAINED_EXACT_OLS" if self.ridge_eps <= 0.0 else "REGULARIZED_RIDGE"

    def _solve_linear(self, Ac: np.ndarray, y: np.ndarray) -> np.ndarray:
        if self.ridge_eps > 0.0:
            p = Ac.shape[1]
            reg = np.diag([0.0] + [self.ridge_eps] * (p - 1))
            return np.linalg.solve(Ac.T @ Ac + reg, Ac.T @ y)
        c_vec, _, _, _ = np.linalg.lstsq(Ac, y, rcond=None)
        return c_vec

    def fit_omp(self, X: np.ndarray, y: np.ndarray) -> Dict[str, object]:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n, d = X.shape
        self.feature_dim = d

        ones = np.ones((n, 1), dtype=np.float64)
        A_full = np.hstack([ones, X])
        reg_full = np.diag([0.0] + [max(self.ridge_eps, 0.5)] * d)
        coef_full = np.linalg.solve(A_full.T @ A_full + reg_full, A_full.T @ y)
        self.full_ridge_weights = coef_full[1:].copy()

        ss_tot = max(float(np.sum((y - np.mean(y)) ** 2)), 1e-12)
        selected: List[int] = []
        cur_r2 = 0.0
        best_coef = np.array([float(np.mean(y))], dtype=np.float64)

        for _ in range(min(self.max_active, d)):
            best_j, best_r2, best_c = None, cur_r2, None
            for j in range(d):
                if j in selected or float(np.std(X[:, j])) < 1e-7:
                    continue
                cand = selected + [j]
                Ac = np.hstack([ones, X[:, cand]])
                c_vec = self._solve_linear(Ac, y)
                r2 = 1.0 - float(np.sum((y - Ac @ c_vec) ** 2)) / ss_tot
                if r2 > best_r2:
                    best_r2, best_j, best_c = r2, j, c_vec
            if best_j is None or (best_r2 - cur_r2) < self.omp_r2_gain_thresh:
                break
            selected.append(best_j)
            cur_r2 = best_r2
            best_coef = best_c

        self.active_indices = list(selected)
        self.intercept = float(best_coef[0])
        self.active_weights = {selected[k]: float(best_coef[k + 1]) for k in range(len(selected))}
        self.fit_mode = self._current_fit_mode()

        m = len(selected)
        if m > 0:
            A_act = np.hstack([ones, X[:, selected]])
            G_act = A_act.T @ A_act + np.diag([0.0] + [self.ridge_eps] * m)
            self._rls_P = np.linalg.pinv(G_act)
        else:
            # 1x1 covariance for intercept-only learning path!
            self._rls_P = np.array([[1.0 / max(float(n), 1.0)]], dtype=np.float64)

        return {"fit_r2": round(cur_r2, 5), "active_count": len(selected), "fit_mode": self.fit_mode}

    def required_indices(self, extra_weights: Optional[Dict[int, float]] = None) -> List[int]:
        if not extra_weights:
            return list(self.active_indices)
        return sorted(set(self.active_indices) | set(int(k) for k in extra_weights.keys()))

    def score_subset(
        self, indices: Sequence[int], values: np.ndarray,
        extra_weights: Optional[Dict[int, float]] = None,
        include_intercept: bool = True, intercept_override: Optional[float] = None,
    ) -> float:
        b = (float(intercept_override) if intercept_override is not None else self.intercept) if include_intercept else 0.0
        s = b
        for pos, idx in enumerate(indices):
            w = float(extra_weights[idx]) if (extra_weights is not None and idx in extra_weights) else float(self.active_weights.get(idx, 0.0))
            s += w * float(values[pos])
        return s

    def score_full(
        self, full_phi: np.ndarray, extra_weights: Optional[Dict[int, float]] = None,
        use_full_ridge: bool = False, include_intercept: bool = True, intercept_override: Optional[float] = None,
    ) -> float:
        if use_full_ridge and self.full_ridge_weights is not None:
            b = (float(intercept_override) if intercept_override is not None else self.intercept) if include_intercept else 0.0
            return b + float(np.dot(self.full_ridge_weights, full_phi))
        req = self.required_indices(extra_weights)
        vals = np.array([full_phi[i] for i in req], dtype=np.float64)
        return self.score_subset(req, vals, extra_weights=extra_weights, include_intercept=include_intercept, intercept_override=intercept_override)

    def update_weights_rls(self, active_vals: np.ndarray, y_obs: float) -> None:
        """Updates `[intercept, active_weights]`, INCLUDING intercept-only path when `active_indices == []`!"""
        m = len(self.active_indices)
        a = np.array([1.0], dtype=np.float64) if m == 0 else np.concatenate([[1.0], np.asarray(active_vals, dtype=np.float64)])
        if self._rls_P is None or self._rls_P.shape != (m + 1, m + 1):
            self._rls_P = np.eye(m + 1, dtype=np.float64) * 1e4
        theta = np.array([self.intercept], dtype=np.float64) if m == 0 else np.concatenate([[self.intercept], [self.active_weights[j] for j in self.active_indices]])
        lam = self.forgetting
        Pa = self._rls_P @ a
        denom = lam + float(np.dot(a, Pa))
        K = Pa / max(denom, 1e-12)
        err = float(y_obs) - float(np.dot(a, theta))
        theta_new = theta + K * err
        self._rls_P = (self._rls_P - np.outer(K, Pa)) / lam

        if self.weight_clip_bound is not None:
            b_lim = self.weight_clip_bound
            self.intercept = float(np.clip(theta_new[0], -b_lim, b_lim))
            for k, j in enumerate(self.active_indices):
                self.active_weights[j] = float(np.clip(theta_new[k + 1], -b_lim, b_lim))
        else:
            self.intercept = float(theta_new[0])
            for k, j in enumerate(self.active_indices):
                self.active_weights[j] = float(theta_new[k + 1])

        self.rls_updates += 1
        self.fit_mode = self._current_fit_mode()

    def to_dict(self) -> Dict[str, object]:
        return {
            "feature_dim": self.feature_dim, "intercept": round(self.intercept, 10),
            "active_indices": list(self.active_indices),
            "active_weights": {str(k): round(float(v), 10) for k, v in self.active_weights.items()},
            "forgetting": self.forgetting, "ridge_eps": self.ridge_eps,
            "weight_clip_bound": self.weight_clip_bound, "fit_mode": self.fit_mode,
            "rls_updates": self.rls_updates,
            "rls_P": np.round(self._rls_P, 10).tolist() if self._rls_P is not None else None,
        }

    def load_dict(self, data: Dict[str, object]) -> None:
        self.feature_dim = int(data.get("feature_dim", 0))
        self.intercept = float(data.get("intercept", 0.0))
        self.active_indices = [int(i) for i in data.get("active_indices", [])]
        self.active_weights = {int(k): float(v) for k, v in data.get("active_weights", {}).items()}
        self.forgetting = float(data.get("forgetting", 0.99))
        self.ridge_eps = float(data.get("ridge_eps", 0.0))
        wcb = data.get("weight_clip_bound")
        self.weight_clip_bound = None if wcb is None else float(wcb)
        self.fit_mode = str(data.get("fit_mode", "NONE"))
        self.rls_updates = int(data.get("rls_updates", 0))
        p_raw = data.get("rls_P")
        self._rls_P = np.asarray(p_raw, dtype=np.float64) if p_raw is not None else None
