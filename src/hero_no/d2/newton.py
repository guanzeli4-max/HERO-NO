"""Damped Newton with diagonal-scaled residual norm and fast sparse LU (spec 4.1, R1)."""
from __future__ import annotations

import numpy as np
import scipy.sparse.linalg as spla


def _solve(Jc, rhs):
    return spla.splu(Jc.tocsc(), permc_spec="MMD_AT_PLUS_A").solve(rhs)


def newton(fun, u0, tol: float = 1e-10, max_iter: int = 60, unit=(), positive=()):
    """fun(u) -> (R, J). `unit`: indices kept in (0, 1); `positive`: indices kept > 0.
    Converged when max|du| < tol AND the scaled residual after the step < 1e-8.
    Returns (u, converged, n_iter, scaled residual norm) on every path."""
    unit = np.asarray(unit, dtype=int)
    positive = np.asarray(positive, dtype=int)
    u = np.array(u0, dtype=float)
    R, Jc = fun(u)

    def ok_bounds(v):
        return (np.all(v[unit] > 0.0) and np.all(v[unit] < 1.0) and np.all(v[positive] > 0.0))

    f0 = float("nan")
    for it in range(1, max_iter + 1):
        scale = 1.0 / np.maximum(np.abs(Jc.diagonal()), 1e-300)
        f0 = float(np.linalg.norm(scale * R))
        try:
            du = _solve(Jc, -R)
        except RuntimeError:
            return u, False, it, f0
        if not np.all(np.isfinite(du)):
            return u, False, it, f0
        if np.max(np.abs(du)) < tol:
            un = u + du
            if not ok_bounds(un):
                return u, False, it, f0
            Rn, _ = fun(un)
            fn = float(np.linalg.norm(scale * Rn))
            return un, bool(fn < 1e-8), it, fn
        alpha = 1.0
        while alpha >= 1.0 / 1024:
            un = u + alpha * du
            if ok_bounds(un):
                Rn, Jn = fun(un)
                if np.all(np.isfinite(Rn)) and np.linalg.norm(scale * Rn) <= (1 - 1e-4 * alpha) * f0:
                    break
            alpha *= 0.5
        else:
            return u, False, it, f0
        u, R, Jc = un, Rn, Jn
    scale = 1.0 / np.maximum(np.abs(Jc.diagonal()), 1e-300)
    return u, False, max_iter, float(np.linalg.norm(scale * R))
