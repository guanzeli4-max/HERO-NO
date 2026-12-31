"""Binary dusty-gas-model support layer (spec 2.1, revision R1).

Species k in {H2, H2O} (Fu 2015 Eq. 4; Kulikovsky 2025 Eq. 1):
  sum_j (y_j N_k - y_k N_j)/D_kj + N_k/D_K,k = -(1/RT) grad(y_k p) - (y_k p B0/(RT mu D_K,k)) grad p
solved on every face as a 2x2 linear system for (N_H2, N_H2O). Unknowns y = x_H2 and
q = p/P_ATM. All residual operations are complex-safe (complex-step Jacobian)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import scipy.sparse as sp

from hero_no.d2 import physics as ph
from hero_no.d2.newton import newton

F2 = 2.0 * ph.F_FARADAY
H_CS = 1e-30          # complex step
N_COLORS = 12


@dataclass(frozen=True)
class SupportGas:
    eps_tau: np.ndarray   # (n, n)
    d_pore: float
    T: float
    chan: np.ndarray      # (n,) open-channel fraction of top faces
    x_in: float
    dx: float
    dz: float


def _hmean(a, b):
    return 2.0 * a * b / (a + b)


def dgm_flux(ya, qa, yb, qb, dist, et, d_pore, T, mu=ph.MU_GAS):
    """Molar fluxes (N_H2, N_H2O) [mol m^-2 s^-1] from state a to state b."""
    RT = ph.R_GAS * T
    y = 0.5 * (ya + yb)
    p = 0.5 * (qa + qb) * ph.P_ATM
    gy = (yb - ya) / dist
    gp = (qb - qa) * ph.P_ATM / dist
    DKh = et * ph.d_knudsen(d_pore, T, ph.M_H2)
    DKw = et * ph.d_knudsen(d_pore, T, ph.M_H2O)
    B0 = et * d_pore ** 2 / 32.0
    a = 1.0 / (et * ph.d_binary(T, p))
    yw = 1.0 - y
    Gh = -(p * gy + y * gp) / RT - y * p * B0 / (RT * mu * DKh) * gp
    Gw = -(-p * gy + yw * gp) / RT - yw * p * B0 / (RT * mu * DKw) * gp
    M11, M12 = a * yw + 1.0 / DKh, -a * y
    M21, M22 = -a * yw, a * y + 1.0 / DKw
    det = M11 * M22 - M12 * M21
    return (M22 * Gh - M12 * Gw) / det, (-M21 * Gh + M11 * Gw) / det


def _split(z, n):
    N = n * n
    return (z[:N].reshape(n, n), z[N:2 * N].reshape(n, n), z[2 * N:2 * N + n], z[2 * N + n:])


def support_residual(z, sg: SupportGas, jcol):
    """[R_H2 (N), R_H2O (N), R_int,H2 (n), R_int,H2O (n)], outflow sums [mol m^-1 s^-1].
    jcol[i] may depend only on column i's interface state; cross-column dependence breaks the colouring."""
    n = sg.chan.size
    y, q, yi, qi = _split(z, n)
    et, d, T = sg.eps_tau, sg.d_pore, sg.T
    Rh = np.zeros((n, n), dtype=z.dtype)
    Rw = np.zeros((n, n), dtype=z.dtype)
    fh, fw = dgm_flux(y[:, :-1], q[:, :-1], y[:, 1:], q[:, 1:], sg.dx, _hmean(et[:, :-1], et[:, 1:]), d, T)
    Rh[:, :-1] += fh * sg.dz
    Rh[:, 1:] -= fh * sg.dz
    Rw[:, :-1] += fw * sg.dz
    Rw[:, 1:] -= fw * sg.dz
    fh, fw = dgm_flux(y[:-1], q[:-1], y[1:], q[1:], sg.dz, _hmean(et[:-1], et[1:]), d, T)
    Rh[:-1] += fh * sg.dx
    Rh[1:] -= fh * sg.dx
    Rw[:-1] += fw * sg.dx
    Rw[1:] -= fw * sg.dx
    fh, fw = dgm_flux(y[-1], q[-1], sg.x_in, 1.0, 0.5 * sg.dz, et[-1], d, T)       # channel faces
    Rh[-1] += sg.chan * fh * sg.dx
    Rw[-1] += sg.chan * fw * sg.dx
    fbh, fbw = dgm_flux(y[0], q[0], yi, qi, 0.5 * sg.dz, et[0], d, T)            # interface faces
    Rh[0] += fbh * sg.dx
    Rw[0] += fbw * sg.dx
    Rih = fbh * sg.dx - sg.dx * jcol / F2
    Riw = fbw * sg.dx + sg.dx * jcol / F2
    return np.concatenate([Rh.ravel(), Rw.ravel(), Rih, Riw])


@lru_cache(maxsize=8)
def _pattern(n: int):
    """Sparsity pattern (rows, cols) of the support Jacobian and the colour of every unknown."""
    N = n * n
    idx = np.arange(N).reshape(n, n)
    R, C = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    rows, cols = [], []
    for dr, dc in ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)):
        nr, nc = R + dr, C + dc
        ok = (nr >= 0) & (nr < n) & (nc >= 0) & (nc < n)
        cell, nb = idx[R[ok], C[ok]], idx[nr[ok], nc[ok]]
        for ro in (0, N):
            for co in (0, N):
                rows.append(cell + ro)
                cols.append(nb + co)
    ar = np.arange(n)
    for ro in (0, N):                       # row-0 cells depend on the interface state
        for co in (2 * N, 2 * N + n):
            rows.append(ar + ro)
            cols.append(ar + co)
    for ro in (2 * N, 2 * N + n):           # interface rows depend on cell (0, i) and the interface state
        for co in (0, N, 2 * N, 2 * N + n):
            rows.append(ar + ro)
            cols.append(ar + co)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    cell_colour = ((C + 2 * R) % 5).ravel()
    colour = np.concatenate([cell_colour, cell_colour + 5, np.full(n, 10), np.full(n, 11)])
    return rows, cols, colour


def support_jacobian(z, sg: SupportGas, jcol_fn):
    """Exact Jacobian by complex step with a distance-2 colouring (12 residual evaluations).
    `jcol_fn(z)` returns the column reaction current; it may depend on the interface state.
    jcol_fn(z)[i] (and jcol[i]) may depend only on column i's interface state; cross-column dependence
    breaks the colouring."""
    n = sg.chan.size
    rows, cols, colour = _pattern(n)
    vals = np.empty(rows.size)
    col_colour = colour[cols]
    for k in range(N_COLORS):
        zc = z.astype(complex) + 1j * H_CS * (colour == k)
        Rk = support_residual(zc, sg, jcol_fn(zc)).imag / H_CS
        sel = col_colour == k
        vals[sel] = Rk[rows[sel]]
    size = z.size
    return sp.csc_matrix((vals, (rows, cols)), shape=(size, size))


def initial_state(sg: SupportGas, jcol) -> np.ndarray:
    """Isobaric Bosanquet estimate, uniform pressure."""
    n = sg.chan.size
    K = ph.c_total(sg.T) * float(np.mean(sg.eps_tau)) * 1.0 / (
        1.0 / ph.d_knudsen(sg.d_pore, sg.T) + 1.0 / ph.d_binary(sg.T))
    open_frac = max(float(sg.chan.mean()), 1e-3)
    zs = (np.arange(n) + 0.5) * sg.dz
    Ls = n * sg.dz
    x_col = sg.x_in - float(np.mean(jcol)) / F2 * (Ls - zs) / K / open_frac
    y = np.clip(np.repeat(x_col[:, None], n, axis=1), 0.05, 0.999)
    return np.concatenate([y.ravel(), np.ones(n * n), y[0].copy(), np.ones(n)])


def solve_support_dgm(sg: SupportGas, jcol, z0=None, tol: float = 1e-10, max_iter: int = 60):
    n = sg.chan.size
    N = n * n
    jcol = np.asarray(jcol, dtype=float)
    z0 = initial_state(sg, jcol) if z0 is None else z0
    unit = np.concatenate([np.arange(N), np.arange(2 * N, 2 * N + n)])
    positive = np.concatenate([np.arange(N, 2 * N), np.arange(2 * N + n, 2 * N + 2 * n)])
    fun = lambda z: (support_residual(z, sg, jcol), support_jacobian(z, sg, lambda zz: jcol))
    z, ok, _, _ = newton(fun, z0, tol, max_iter, unit=unit, positive=positive)
    y, q, yi, qi = _split(z, n)
    return y.copy(), q.copy(), yi.copy(), qi.copy(), ok


def channel_fluxes(z, sg: SupportGas) -> tuple[float, float]:
    """H2 inflow and H2O outflow through the channel faces per unit depth [mol m^-1 s^-1]."""
    n = sg.chan.size
    y, q, _, _ = _split(z, n)
    fh, fw = dgm_flux(y[-1], q[-1], sg.x_in, 1.0, 0.5 * sg.dz, sg.eps_tau[-1], sg.d_pore, sg.T)
    return float(-np.sum(sg.chan * fh) * sg.dx), float(np.sum(sg.chan * fw) * sg.dx)
