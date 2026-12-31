"""Paired per-sample comparisons (Wilcoxon signed-rank, Holm, bootstrap CI of the median difference)."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, wilcoxon


def per_sample_rel_l2(pred, y):
    """(N, C): ||pred - y||_2 / ||y - mean_x y||_2 per sample and field (rel_l2_var of field_metrics)."""
    e = (pred - y).reshape(len(y), y.shape[1], -1)
    t = y.reshape(len(y), y.shape[1], -1)
    t = t - t.mean(2, keepdims=True)
    return np.linalg.norm(e, axis=2) / np.maximum(np.linalg.norm(t, axis=2), 1e-30)


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni adjusted p-values (step-down, monotone, capped at 1)."""
    keys = sorted(pvals, key=pvals.get)
    m, run, out = len(keys), 0.0, {}
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        out[k] = run
    return out


def paired(a, b, n_boot: int = 2000, seed: int = 0) -> dict:
    """Two-sided Wilcoxon signed-rank on a - b, median(a - b) with a bootstrap percentile 95 % CI,
    win rate mean(a < b). b is the reference run.

    Relative effect (reference = b): rel_vs_ref = median(a - b) / median(b). See median_ratio for the
    scale-free per-sample version (errors only).

    Also the two estimates that match the signed-rank test itself: the matched-pairs rank-biserial correlation
    (R+ - R-) / (R+ + R-) over the non-zero differences (average ranks of |a - b|; -1 = every non-zero difference
    favours a, i.e. a < b), and the Hodges-Lehmann pseudo-median of a - b (median of all Walsh averages, the
    location estimand of the signed-rank test) with a bootstrap percentile 95 % CI on the same resamples as the
    median CI."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"paired: shapes {a.shape} vs {b.shape}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("paired: non-finite input")
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = np.median(d[idx], axis=1)
    p = float(wilcoxon(a, b, zero_method="wilcox").pvalue)
    if not np.isfinite(p):
        raise ValueError("paired: Wilcoxon p is not finite (all differences zero?)")
    md = float(np.median(d))
    nz = d[d != 0]
    rk = rankdata(np.abs(nz))
    rp, rm = float(rk[nz > 0].sum()), float(rk[nz < 0].sum())
    # Hodges-Lehmann: n(n+1)/2 Walsh averages (i <= j), O(n^2) memory per evaluation (n = 320 -> 51,360 values);
    # the bootstrap evaluates it in chunks of resamples to bound memory.
    iu = np.triu_indices(len(d))
    hl = float(np.median((d[iu[0]] + d[iu[1]]) / 2))
    hl_boot = np.empty(n_boot)
    for c0 in range(0, n_boot, 50):
        db = d[idx[c0:c0 + 50]]
        hl_boot[c0:c0 + 50] = np.median((db[:, iu[0]] + db[:, iu[1]]) / 2, axis=1)
    return {"p": p, "median_diff": md,
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "win_rate": float((a < b).mean()), "n": int(len(d)),
            "median_a": float(np.median(a)), "median_b": float(np.median(b)),
            "rel_vs_ref": md / float(np.median(b)),
            "rank_biserial": (rp - rm) / (rp + rm), "hodges_lehmann": hl,
            "hl_ci95": [float(np.percentile(hl_boot, 2.5)), float(np.percentile(hl_boot, 97.5))]}


def median_ratio(a, b) -> float:
    """exp(median(log(a / b))) - 1: the median per-sample relative change of error a against reference error b.
    Scale-free and bounded below by -1. Defined for errors only: a zero or negative error raises."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("median_ratio: shape mismatch or non-finite input")
    if (a <= 0).any() or (b <= 0).any():
        raise ValueError("median_ratio: zero or negative error (the log ratio needs strictly positive errors)")
    return float(np.exp(np.median(np.log(a / b))) - 1.0)
