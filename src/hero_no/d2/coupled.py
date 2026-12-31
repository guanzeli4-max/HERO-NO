"""Monolithic Newton solver, DGM support + AFL ionic/Butler-Volmer (spec 2, 4.1, revision R1)."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
from scipy.optimize import brentq

from hero_no.d2 import physics as ph
from hero_no.d2.fv import build_operator
from hero_no.d2.grid import Grid, channel_fraction
from hero_no.d2.newton import newton
from hero_no.d2.sampling import SampleSpec, evaluate_inputs
from hero_no.d2.support_dgm import (SupportGas, channel_fluxes, solve_support_dgm, support_jacobian,
                                    support_residual)

F2 = 2.0 * ph.F_FARADAY


@dataclass(frozen=True)
class Problem:
    grid: Grid
    gas: SupportGas
    sigma: np.ndarray    # (nza, n)
    istar: np.ndarray    # (nza, n) at T
    x_in: float
    J: float
    b_h: float
    b_w: float


@dataclass(frozen=True)
class SolveResult:
    x_s: np.ndarray
    p_s: np.ndarray
    x_int: np.ndarray
    p_int: np.ndarray
    eta: np.ndarray
    eta_el: float
    jt: np.ndarray
    jt_face: np.ndarray
    converged: bool
    n_iter: int
    res_norm: float


def build_problem(spec: SampleSpec, n: int, fine=None) -> Problem:
    grid, inp = evaluate_inputs(spec, n, fine=fine)
    gas = SupportGas(eps_tau=inp.eps_tau, d_pore=spec.d_pore, T=spec.T, chan=inp.chan,
                     x_in=spec.x_in, dx=grid.dx, dz=grid.dzs)
    bh, bw = ph.tafel_slopes(spec.T)
    return Problem(grid=grid, gas=gas, sigma=inp.sigma, istar=ph.i_star_at(spec.i_ref, spec.T) * inp.lam,
                   x_in=spec.x_in, J=spec.J, b_h=bh, b_w=bw)


def _sizes(prob):
    n = prob.grid.n
    N = n * n
    return n, N, 2 * N + 2 * n, prob.grid.nza * n


def _afl_op(prob):
    g, n = prob.grid, prob.grid.n
    return build_operator(prob.sigma, g.dx, g.dza, w_first=np.zeros(n), w_last=np.ones(n))


def _source(prob, eta, yi, qi):
    """S, dS/deta, dS/dy_int, dS/dq_int per AFL cell (partial-pressure Butler-Volmer)."""
    nza = prob.grid.nza
    yc, qc = np.tile(yi, nza), np.tile(qi, nza)
    S, dSe, dSy = ph.bv_source(eta, yc, prob.istar.ravel() * qc, prob.b_h, prob.b_w, prob.x_in)
    return S, dSe, dSy, S / qc


def _jcol(prob, eta, yi, qi):
    n, nza = prob.grid.n, prob.grid.nza
    return (_source(prob, eta, yi, qi)[0].reshape(nza, n) * prob.grid.dza).sum(axis=0)


def _full_system(prob: Problem, u: np.ndarray, opa=None):
    g = prob.grid
    n, N, Z, Na = _sizes(prob)
    opa = _afl_op(prob) if opa is None else opa
    z, eta, eel = u[:Z], u[Z:Z + Na], u[-1]
    yi, qi = z[2 * N:2 * N + n], z[2 * N + n:Z]
    S, dSe, dSy, dSq = _source(prob, eta, yi, qi)
    jcol = (S.reshape(g.nza, n) * g.dza).sum(axis=0)
    vol = g.dx * g.dza
    Rz = support_residual(z, prob.gas, jcol)
    Ra = opa.L @ eta + opa.boundary_vector(0.0, eel) - S * vol
    Rg = np.array([np.sum(opa.t_last * (eel - eta[-n:])) - prob.J * g.W])
    R = np.concatenate([Rz, Ra, Rg])

    Jzz = support_jacobian(z, prob.gas, lambda zc: _jcol(prob, eta, zc[2 * N:2 * N + n], zc[2 * N + n:Z]))
    cells = np.arange(Na)
    col_of = cells % n
    k = g.dx * dSe * g.dza / F2
    Jza = sp.csr_matrix((np.concatenate([-k, k]), (np.concatenate([2 * N + col_of, 2 * N + n + col_of]),
                                                   np.concatenate([cells, cells]))), shape=(Z, Na))
    Jaz = sp.csr_matrix((np.concatenate([-dSy * vol, -dSq * vol]),
                         (np.concatenate([cells, cells]), np.concatenate([2 * N + col_of, 2 * N + n + col_of]))),
                        shape=(Na, Z))
    Jaa = opa.L - sp.diags(dSe * vol)
    last = np.arange(Na - n, Na)
    Jag = sp.csr_matrix((opa.t_last, (last, np.zeros(n, int))), shape=(Na, 1))
    Jga = sp.csr_matrix((-opa.t_last, (np.zeros(n, int), last)), shape=(1, Na))
    Jgg = sp.csr_matrix([[opa.t_last.sum()]])
    Jac = sp.bmat([[Jzz, Jza, None], [Jaz, Jaa, Jag], [None, Jga, Jgg]], format="csc")
    return R, Jac


def _bounds(prob):
    n, N, Z, _ = _sizes(prob)
    unit = np.concatenate([np.arange(N), np.arange(2 * N, 2 * N + n)])
    positive = np.concatenate([np.arange(N, 2 * N), np.arange(2 * N + n, Z)])
    return unit, positive


def _eta_guess(prob, ym):
    istar_col = float(np.mean(prob.istar)) * prob.grid.la

    def f(e):
        return float(ph.bv_source(np.array([e]), np.array([ym]), istar_col, prob.b_h, prob.b_w,
                                  prob.x_in)[0][0]) - prob.J

    return brentq(f, -1.0, 3.0)


def _initial_guess(prob):
    n, N, Z, Na = _sizes(prob)
    y, q, yi, qi, _ = solve_support_dgm(prob.gas, np.full(n, prob.J))
    z = np.concatenate([y.ravel(), q.ravel(), yi, qi])
    eta0 = _eta_guess(prob, float(np.mean(yi)))
    return np.concatenate([z, np.full(Na, eta0), [eta0]])


def _result(prob, u, ok, it, rn) -> SolveResult:
    g = prob.grid
    n, N, Z, Na = _sizes(prob)
    z, eta, eel = u[:Z], u[Z:Z + Na], float(u[-1])
    y, q, yi, qi = z[:N], z[N:2 * N], z[2 * N:2 * N + n], z[2 * N + n:Z]
    S = _source(prob, eta, yi, qi)[0]
    scale = prob.J / g.la
    Sf = ph.bv_source(np.full(n, eel), yi, prob.istar[-1] * qi, prob.b_h, prob.b_w, prob.x_in)[0]
    return SolveResult(x_s=y.reshape(n, n), p_s=q.reshape(n, n) * ph.P_ATM, x_int=yi.copy(),
                       p_int=qi * ph.P_ATM, eta=eta.reshape(g.nza, n), eta_el=eel,
                       jt=(S / scale).reshape(g.nza, n), jt_face=Sf / scale, converged=ok, n_iter=it,
                       res_norm=rn)


def solve_coupled(prob: Problem, tol: float = 1e-10, max_iter: int = 60) -> SolveResult:
    opa = _afl_op(prob)
    unit, positive = _bounds(prob)
    u0 = _initial_guess(prob)
    u, ok, it, rn = newton(lambda v: _full_system(prob, v, opa), u0, tol, max_iter, unit=unit, positive=positive)
    total = it
    if not ok:
        u = u0
        for frac in (0.25, 0.5, 0.75, 1.0):
            pf = replace(prob, J=frac * prob.J)
            u, ok, it, rn = newton(lambda v, pf=pf: _full_system(pf, v, opa), u, tol, max_iter,
                                   unit=unit, positive=positive)
            total += it
            if not ok:
                break
    return _result(prob, u, ok, total, rn)


def solve_afl(prob: Problem, y_int, q_int, tol: float = 1e-10, max_iter: int = 60):
    """AFL alone (galvanostatic) with a frozen interface state."""
    g = prob.grid
    n, N, Z, Na = _sizes(prob)
    opa = _afl_op(prob)
    vol = g.dx * g.dza
    last = np.arange(Na - n, Na)

    def fun(v):
        eta, eel = v[:Na], v[-1]
        S, dSe, _, _ = _source(prob, eta, y_int, q_int)
        Ra = opa.L @ eta + opa.boundary_vector(0.0, eel) - S * vol
        Rg = np.array([np.sum(opa.t_last * (eel - eta[-n:])) - prob.J * g.W])
        Jac = sp.bmat([[opa.L - sp.diags(dSe * vol),
                        sp.csr_matrix((opa.t_last, (last, np.zeros(n, int))), shape=(Na, 1))],
                       [sp.csr_matrix((-opa.t_last, (np.zeros(n, int), last)), shape=(1, Na)),
                        sp.csr_matrix([[opa.t_last.sum()]])]], format="csc")
        return np.concatenate([Ra, Rg]), Jac

    eta0 = _eta_guess(prob, float(np.mean(y_int)))
    v, ok, _, _ = newton(fun, np.full(Na + 1, eta0), tol, max_iter)
    return v[:Na].reshape(g.nza, n), float(v[-1]), ok


def solve_one_way(prob: Problem) -> SolveResult:
    """Old-style split (uniform reaction -> support -> AFL, no feedback), for the splitting error."""
    n, N, Z, Na = _sizes(prob)
    y, q, yi, qi, ok1 = solve_support_dgm(prob.gas, np.full(n, prob.J))
    eta, eel, ok2 = solve_afl(prob, yi, qi)
    u = np.concatenate([y.ravel(), q.ravel(), yi, qi, eta.ravel(), [eel]])
    return replace(_result(prob, u, ok1 and ok2, -1, float("nan")))


def channel_inflow(prob: Problem, res: SolveResult) -> tuple[float, float]:
    z = np.concatenate([res.x_s.ravel(), res.p_s.ravel() / ph.P_ATM, res.x_int, res.p_int / ph.P_ATM])
    return channel_fluxes(z, prob.gas)


def is_feasible(spec: SampleSpec, n: int = 64, x_min: float = 0.05) -> tuple[bool, float]:
    """Pre-check against the limiting current: uniform nominal-mean eps/tau, uniform reaction, DGM.

    Returns (feasible, m) where m is the minimum interface mole fraction; m = -1.0 means the
    support solve failed (treated as infeasible)."""
    g = Grid(n, spec.la)
    gas = SupportGas(eps_tau=np.full((n, n), spec.eps_tau_mean), d_pore=spec.d_pore, T=spec.T,
                     chan=channel_fraction(g, spec.rib_frac), x_in=spec.x_in, dx=g.dx, dz=g.dzs)
    _, _, yi, _, ok = solve_support_dgm(gas, np.full(n, spec.J))
    m = float(yi.min()) if ok else -1.0
    return ok and m >= x_min, m


def qoi(res: SolveResult) -> dict[str, float]:
    return {"eta_el": res.eta_el, "x_min": float(res.x_int.min()), "x_int_mean": float(res.x_int.mean()),
            "jt_max": float(res.jt_face.max()), "dp_max": float(res.p_int.max() / ph.P_ATM - 1.0)}
