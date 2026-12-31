"""Cell-centred finite-volume operator for div(k grad u) on a rectangle.

Harmonic-mean face coefficients (flux continuity across coefficient jumps;
LC Section 4 sources). Row-major unknown index = row * nx + col."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass(frozen=True)
class FVOperator:
    L: sp.csr_matrix
    t_first: np.ndarray
    t_last: np.ndarray
    nz: int
    nx: int
    dx: float
    dz: float

    def boundary_vector(self, g_first, g_last) -> np.ndarray:
        v = np.zeros(self.nz * self.nx)
        v[: self.nx] += self.t_first * np.broadcast_to(g_first, (self.nx,))
        v[-self.nx:] += self.t_last * np.broadcast_to(g_last, (self.nx,))
        return v


def _hmean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 2.0 * a * b / (a + b)


def build_operator(k: np.ndarray, dx: float, dz: float, w_first, w_last) -> FVOperator:
    nz, nx = k.shape
    idx = np.arange(nz * nx).reshape(nz, nx)
    rows, cols, vals = [], [], []

    def add_faces(i0, i1, t):
        i0, i1, t = i0.ravel(), i1.ravel(), t.ravel()
        rows.extend([i0, i1, i0, i1])
        cols.extend([i1, i0, i0, i1])
        vals.extend([t, t, -t, -t])

    add_faces(idx[:, :-1], idx[:, 1:], _hmean(k[:, :-1], k[:, 1:]) * dz / dx)
    add_faces(idx[:-1, :], idx[1:, :], _hmean(k[:-1, :], k[1:, :]) * dx / dz)
    t_first = np.asarray(w_first, dtype=float) * k[0, :] * dx / (0.5 * dz)
    t_last = np.asarray(w_last, dtype=float) * k[-1, :] * dx / (0.5 * dz)
    rows.extend([idx[0], idx[-1]])
    cols.extend([idx[0], idx[-1]])
    vals.extend([-t_first, -t_last])
    L = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(nz * nx, nz * nx),
    ).tocsr()
    return FVOperator(L, t_first, t_last, nz, nx, dx, dz)


def solve_linear(op: FVOperator, g_first=0.0, g_last=0.0, source=None, flux_first=None) -> np.ndarray:
    """Solve L u + boundary_vector(g_first, g_last) = s dx dz + flux_first dx.

    flux_first is k du/dz at z = 0 (the +z-directed flux in this residual convention),
    applied to the whole row-0 face. Callers with partial Dirichlet weights w_first < 1
    must pre-scale it by (1 - w) so that only the Neumann part of the face contributes.
    """
    rhs = -op.boundary_vector(g_first, g_last)
    if source is not None:
        rhs += np.asarray(source, dtype=float).ravel() * op.dx * op.dz
    if flux_first is not None:
        rhs[: op.nx] += np.asarray(flux_first, dtype=float) * op.dx
    return spla.spsolve(op.L.tocsc(), rhs).reshape(op.nz, op.nx)
