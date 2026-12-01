"""
dkb_sdk/structure_matcher.py — Tied-Rank Spearman, Ambiguity Rejection & Intervention Matcher (v6.0.0)
======================================================================================================
Section III Fixes:
  1. Exact average-rank tie handling in `_average_ranks` (closes GPT's counterexample
     where actual corr=0.0 was miscomputed as 0.80 due to `argsort` tie-breaking!).
  2. Explicit ambiguity detection & transfer rejection: if top-1 and top-2 target
     feature distances differ by `< ambiguity_margin`, REJECTS the ambiguous match
     instead of guessing!
  3. Distinguishes statistical correlation vs active action-intervention response.
"""

from typing import Dict, List, Sequence, Tuple
import numpy as np


def average_ranks(x: np.ndarray) -> np.ndarray:
    """Exact average-rank tie handling (equivalent to scipy.stats.rankdata(x, method='average'))."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1)
        for k in range(i, j):
            ranks[order[k]] = avg_r
        i = j
    return ranks


def spearman_corr_exact(a: np.ndarray, b: np.ndarray) -> float:
    """Exact Spearman rank correlation with proper tied-rank averaging & constant-vector guard."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 2 or float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return 0.0
    ra, rb = average_ranks(a), average_ranks(b)
    if float(np.std(ra)) < 1e-12 or float(np.std(rb)) < 1e-12:
        return 0.0
    c = float(np.corrcoef(ra, rb)[0, 1])
    return c if np.isfinite(c) else 0.0


def compute_causal_fingerprints(
    X: np.ndarray, y: np.ndarray, action_is_displacement: np.ndarray = None
) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    fps = np.zeros((d, 6), dtype=np.float64)
    has_int = action_is_displacement is not None and len(action_is_displacement) == n
    if has_int:
        m_disp = np.asarray(action_is_displacement, dtype=bool)
        m_manip = ~m_disp

    for j in range(d):
        col = X[:, j]
        nz = float(np.mean(np.abs(col) > 1e-6))
        uniq = np.unique(np.round(col, 3))
        is_bin = 1.0 if len(uniq) <= 2 and np.all((uniq >= -1e-3) & (uniq <= 1.0 + 1e-3)) else 0.0
        signed_dir = 1.0 if (float(np.min(col)) < -0.10 and float(np.max(col)) > 0.10) else 0.0
        sc = spearman_corr_exact(col, y)
        if has_int and np.any(m_disp) and np.any(m_manip):
            a_disp = float(np.mean(np.abs(col[m_disp])))
            a_manip = float(np.mean(np.abs(col[m_manip])))
            int_c = (a_disp - a_manip) / max(a_disp + a_manip, 1e-6)
        else:
            int_c = 0.0
        fps[j] = [nz, is_bin, signed_dir, sc, abs(sc), int_c]
    return fps


class AutonomousStructureMatcher:
    """Tied-rank safe, ambiguity-rejecting causal-intervention structure matcher."""

    @staticmethod
    def discover_mapping(
        src_fingerprints: np.ndarray,
        tgt_fingerprints: np.ndarray,
        src_active_indices: Sequence[int],
        max_pairs: int = 8,
        ambiguity_margin: float = 0.05,
    ) -> Tuple[Dict[int, int], List[Dict[str, object]]]:
        src_fp = np.asarray(src_fingerprints, dtype=np.float64)
        tgt_fp = np.asarray(tgt_fingerprints, dtype=np.float64)
        n_s, _ = src_fp.shape
        n_t, _ = tgt_fp.shape

        w = np.array([1.0, 1.4, 2.5, 2.0, 1.5, 2.2], dtype=np.float64)
        used_t = set()
        mapping: Dict[int, int] = {}
        log: List[Dict[str, object]] = []

        active_set = set(int(i) for i in src_active_indices)
        order = list(sorted(active_set)) + sorted(
            [j for j in range(n_s) if j not in active_set],
            key=lambda j: float(src_fp[j, 4]),
            reverse=True,
        )

        for s_idx in order:
            if len(mapping) >= min(max_pairs, n_t):
                break
            cands = []
            for t_idx in range(n_t):
                if t_idx in used_t:
                    continue
                dist = float(np.linalg.norm(w * (src_fp[s_idx] - tgt_fp[t_idx])))
                cands.append((dist, t_idx))
            cands.sort(key=lambda x: x[0])
            if not cands or cands[0][0] >= 2.6:
                continue
            best_dist, best_t = cands[0]
            # Ambiguity detection: reject if top-2 target candidates have nearly identical fingerprints!
            if len(cands) >= 2 and (cands[1][0] - best_dist) < ambiguity_margin:
                log.append({
                    "src_idx": int(s_idx), "status": "AMBIGUOUS_REJECTED",
                    "top1_t": int(best_t), "top1_dist": round(best_dist, 4),
                    "top2_t": int(cands[1][1]), "top2_dist": round(cands[1][0], 4),
                })
                continue
            mapping[int(s_idx)] = int(best_t)
            used_t.add(int(best_t))
            log.append({
                "src_idx": int(s_idx), "tgt_idx": int(best_t), "status": "MATCHED",
                "is_src_active": s_idx in active_set, "fingerprint_dist": round(best_dist, 4),
            })
        return mapping, log
