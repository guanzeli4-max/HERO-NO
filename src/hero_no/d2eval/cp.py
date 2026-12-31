"""Plan 2b conformal library on D2 arrays: one split-conformal harness, only the score varies
(shipped protocol: scripts/a10_conformal_compare.py, scripts/r1_coverage_types.py)."""
from __future__ import annotations

import numpy as np
import torch

from hero_no.d2nn.baselines import afl_residual


def repartitions(n_pool: int, n_cal: int, K: int = 50, seed: int = 0) -> np.ndarray:
    if not 0 < n_cal < n_pool:
        raise ValueError("need 0 < n_cal < n_pool")
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(n_pool) for _ in range(K)])


def _rank(n: int, alpha: float) -> int:
    return int(np.ceil((n + 1) * (1 - alpha)))


def cp_quantile(scores: np.ndarray, alpha: float) -> float:
    s = np.asarray(scores, dtype=np.float64).ravel()
    k = _rank(len(s), alpha)
    return float("inf") if k > len(s) else float(np.partition(s, k - 1)[k - 1])


def cell_quantile(r_cal: np.ndarray, alpha: float) -> np.ndarray:
    n = r_cal.shape[0]
    k = _rank(n, alpha)
    if k > n:
        return np.full(r_cal.shape[1:], np.inf)
    return np.partition(r_cal, k - 1, axis=0)[k - 1]


def median_bandwidth(a: np.ndarray) -> float:
    d = np.linalg.norm(a[:, None, :] - a[None, :, :], axis=-1)
    return float(np.median(d[np.triu_indices(len(a), k=1)]))


def _sup(a):
    return a.reshape(a.shape[0], -1).max(1)


def _need_sigma(s, m):
    if s is None:
        raise ValueError(f"{m}: sigma_ens required (single-seed model has none)")
    return s


def _need(x, method, name):
    if x is None:
        raise ValueError(f"{method}: {name} required")
    return x


def _weighted_q(d_cal, w, alpha):
    order = np.argsort(d_cal)
    cw = np.cumsum(w[order]) / (w.sum() + 1.0)               # +1: the test point's own weight at +inf
    k = np.searchsorted(cw, 1 - alpha)
    return np.inf if k >= len(order) else float(d_cal[order][k])


def fit_eval(method, r_cal, r_test, alpha, *, sig_cal=None, sig_test=None, w_cal=None, w_test=None,
             a_cal=None, a_test=None, c=None, h=None) -> dict:
    for name, v in (("r_cal", r_cal), ("r_test", r_test), ("sig_cal", sig_cal), ("sig_test", sig_test),
                    ("w_cal", w_cal), ("w_test", w_test), ("a_cal", a_cal), ("a_test", a_test), ("c", c)):
        if v is not None and not np.isfinite(v).all():
            raise ValueError(f"non-finite values in {name}")
    if method == "pooled":
        q = cp_quantile(r_cal.ravel(), alpha)
        return {"cov": float((r_test <= q).mean()), "hw": q}
    if method == "cellwise":
        qc = cell_quantile(r_cal, alpha)
        return {"cov": float((r_test <= qc[None]).mean()), "hw": float(qc.mean())}
    if method == "supnorm":
        q = cp_quantile(_sup(r_cal), alpha)
        return {"cov": float((_sup(r_test) <= q).mean()), "hw": q}
    if method == "sigma_ens":
        sc, st = _need_sigma(sig_cal, method), _need_sigma(sig_test, method)
        q = cp_quantile((r_cal / sc).ravel(), alpha)
        return {"cov": float((r_test <= q * st).mean()), "hw": float((q * st).mean())}
    if method == "pde_weighted":
        wc, wt = _need(w_cal, method, "w_cal"), _need(w_test, method, "w_test")
        q = cp_quantile(_sup(r_cal / wc), alpha)
        return {"cov": float((_sup(r_test / wt) <= q).mean()), "hw": float((q * wt).mean())}
    if method == "uqno":
        sc, st = _need_sigma(sig_cal, method), _need_sigma(sig_test, method)
        z = (r_cal / sc).reshape(len(r_cal), -1)
        k = int(np.ceil((1 - alpha) * z.shape[1]))
        per = np.partition(z, k - 1, axis=1)[:, k - 1]
        lam = cp_quantile(per, alpha)
        inside = (r_test <= lam * st).reshape(len(r_test), -1).mean(1)
        return {"cov": float(inside.mean()), "hw": float((lam * st).mean()),
                "func_frac": float((inside >= 1 - alpha).mean())}
    if method == "lsci":
        sc, st = _need_sigma(sig_cal, method), _need_sigma(sig_test, method)
        ac, at = _need(a_cal, method, "a_cal"), _need(a_test, method, "a_test")
        if h is None or h <= 0:
            raise ValueError("lsci: bandwidth h required (positive)")
        dc, dt = _sup(r_cal / sc), _sup(r_test / st)
        qs = np.array([_weighted_q(dc, np.exp(-np.linalg.norm(ac - at[j], axis=1) / h), alpha)
                       for j in range(len(r_test))])
        fin = np.isfinite(qs)
        hw = qs[fin] * st.reshape(len(st), -1).mean(1)[fin]
        return {"cov": float((dt <= qs).mean()), "hw": float(hw.mean()) if fin.any() else float("inf"),
                "n_inf": int((~fin).sum())}
    if method in ("joint_naive", "joint_bonferroni"):
        a = alpha if method == "joint_naive" else alpha / r_cal.shape[1]
        qs = [cp_quantile(_sup(r_cal[:, f]), a) for f in range(r_cal.shape[1])]
        ok = np.all([_sup(r_test[:, f]) <= qs[f] for f in range(r_cal.shape[1])], axis=0)
        return {"cov": float(ok.mean()), "hw": [float(q) for q in qs]}
    if method == "joint_max":
        c = np.asarray(_need(c, method, "c"), dtype=np.float64)
        jc = np.max([_sup(r_cal[:, f]) / c[f] for f in range(len(c))], axis=0)
        jt = np.max([_sup(r_test[:, f]) / c[f] for f in range(len(c))], axis=0)
        q = cp_quantile(jc, alpha)
        return {"cov": float((jt <= q).mean()), "hw": [float(q * cf) for cf in c]}
    raise ValueError(f"unknown method {method}")


def afl_res_abs(eta, jt, sigma, J, la) -> np.ndarray:
    t = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float64))  # noqa: E731
    R = afl_residual(t(eta), t(jt), t(sigma), t(J), t(la)).numpy()
    out = np.full(np.shape(eta), np.nan)
    out[:, 1:-1, 1:-1] = np.abs(R)
    return out


def pde_weight(eta, jt, sigma, J, la, r_scale: float, lam: float = 2.0) -> np.ndarray:
    w = 1.0 + lam * afl_res_abs(eta, jt, sigma, J, la) / r_scale
    w[:, [0, -1], :] = 1.0
    w[:, :, [0, -1]] = 1.0
    if not np.isfinite(w).all():
        raise ValueError("non-finite PDE weight")
    return w
