"""Monolithic Newton solver for the coupled two-layer anode model (spec Sec. 2, 4.1).

No operator splitting: support gas transport, interface composition, AFL
ionic potential and the galvanostatic constraint are one Newton system."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import brentq

from hero_no.d2 import physics as ph
from hero_no.d2.fv import FVOperator, build_operator
from hero_no.d2.grid import Grid, channel_fraction
from hero_no.d2.newton import newton
from hero_no.d2.sampling import SampleSpec, evaluate_inputs

F2 = 2.0 * ph.F_FARADAY


@dataclass(frozen=True)
class Problem:
    grid: Grid
    K: np.ndarray        # (n,n) c_tot * D_eff [mol m^-1 s^-1]
    sigma: np.ndarray    # (nza,n) [S/m]
    istar: np.ndarray    # (nza,n) [A/m^3] at T
    chan: np.ndarray     # (n,) open-channel fraction of top faces
    x_in: float
    J: float             # [A/m^2]
    b_h: float
    b_w: float


@dataclass(frozen=True)
class SolveResult:
    x_s: np.ndarray      # (n,n) support H2 mole fraction
    x_int: np.ndarray    # (n,) interface H2 mole fraction
    eta: np.ndarray      # (nza,n) AFL overpotential [V]
    eta_el: float        # overpotential at the electrolyte [V]
    jt: np.ndarray       # (nza,n) S / (J / l_a)
    jt_face: np.ndarray  # (n,) S at the electrolyte face / (J / l_a)
    converged: bool
    n_iter: int
    res_norm: float


def _jt_face(prob: Problem, eta_el: float, x_int: np.ndarray) -> np.ndarray:
    n = prob.grid.n
    S = ph.bv_source(np.full(n, eta_el), x_int, prob.istar[-1], prob.b_h, prob.b_w, prob.x_in)[0]
    return S / (prob.J / prob.grid.la)


def build_problem(spec: SampleSpec, n: int) -> Problem:
    grid, inp = evaluate_inputs(spec, n)
    K = ph.c_total(spec.T) * ph.d_bosanquet(spec.d_pore, spec.T) * inp.eps_tau
    bh, bw = ph.tafel_slopes(spec.T)
    return Problem(grid=grid, K=K, sigma=inp.sigma, istar=ph.i_star_at(spec.i_ref, spec.T) * inp.lam,
                   chan=inp.chan, x_in=spec.x_in, J=spec.J, b_h=bh, b_w=bw)


def _ops(prob: Problem) -> tuple[FVOperator, FVOperator]:
    g, n = prob.grid, prob.grid.n
    ops = build_operator(prob.K, g.dx, g.dzs, w_first=np.ones(n), w_last=prob.chan)
    opa = build_operator(prob.sigma, g.dx, g.dza, w_first=np.zeros(n), w_last=np.ones(n))
    return ops, opa


def _source(prob: Problem, eta: np.ndarray, x_int: np.ndarray):
    n = prob.grid.n
    return ph.bv_source(eta, np.tile(x_int, prob.grid.nza), prob.istar.ravel(), prob.b_h, prob.b_w, prob.x_in)


def _full_system(prob: Problem, ops: FVOperator, opa: FVOperator, u: np.ndarray):
    g, n = prob.grid, prob.grid.n
    N, Na = n * n, g.nza * n
    xs, xi, eta, eel = u[:N], u[N:N + n], u[N + n:N + n + Na], u[-1]
    S, dSe, dSx = _source(prob, eta, xi)
    vol = g.dx * g.dza
    jcol = (S.reshape(g.nza, n) * g.dza).sum(axis=0)
    djcol_dx = (dSx.reshape(g.nza, n) * g.dza).sum(axis=0)
    Rs = ops.L @ xs + ops.boundary_vector(xi, prob.x_in)
    Ri = ops.t_first * (xs[:n] - xi) - g.dx * jcol / F2
    Ra = opa.L @ eta + opa.boundary_vector(0.0, eel) - S * vol
    Rg = np.array([np.sum(opa.t_last * (eel - eta[-n:])) - prob.J * g.W])
    R = np.concatenate([Rs, Ri, Ra, Rg])

    cells = np.arange(N)
    acells = np.arange(Na)
    col_of = acells % n
    ar_n = np.arange(n)
    A_si = sp.csr_matrix((ops.t_first, (ar_n, ar_n)), shape=(N, n))
    A_is = sp.csr_matrix((ops.t_first, (ar_n, ar_n)), shape=(n, N))
    A_ii = sp.diags(-ops.t_first - g.dx * djcol_dx / F2)
    A_ia = sp.csr_matrix((-g.dx / F2 * dSe * g.dza, (col_of, acells)), shape=(n, Na))
    A_ai = sp.csr_matrix((-dSx * vol, (acells, col_of)), shape=(Na, n))
    A_aa = opa.L - sp.diags(dSe * vol)
    last = np.arange(Na - n, Na)
    A_ag = sp.csr_matrix((opa.t_last, (last, np.zeros(n, int))), shape=(Na, 1))
    A_ga = sp.csr_matrix((-opa.t_last, (np.zeros(n, int), last)), shape=(1, Na))
    A_gg = sp.csr_matrix([[opa.t_last.sum()]])
    Jac = sp.bmat([[ops.L, A_si, None, None],
                   [A_is, A_ii, A_ia, None],
                   [None, A_ai, A_aa, A_ag],
                   [None, None, A_ga, A_gg]], format="csc")
    return R, Jac


def _initial_guess(prob: Problem) -> np.ndarray:
    g, n = prob.grid, prob.grid.n
    Na = g.nza * n
    Kbar = float(np.mean(prob.K))
    open_frac = max(float(prob.chan.mean()), 1e-3)
    x_col = prob.x_in - (prob.J / F2) * (g.Ls - g.zs) / Kbar / open_frac
    xs = np.clip(np.repeat(x_col[:, None], n, axis=1), 0.05, 0.999)
    xi = xs[0].copy()
    istar_col = float(np.mean(prob.istar)) * g.la
    xm = float(xi.mean())

    def f(e):
        return float(ph.bv_source(np.array([e]), np.array([xm]), istar_col, prob.b_h, prob.b_w, prob.x_in)[0][0]) - prob.J

    eta0 = brentq(f, -1.0, 3.0)
    return np.concatenate([xs.ravel(), xi, np.full(Na, eta0), [eta0]])


def _result(prob, u, converged, n_iter, res_norm) -> SolveResult:
    g, n = prob.grid, prob.grid.n
    N, Na = n * n, g.nza * n
    xs, xi, eta, eel = u[:N], u[N:N + n], u[N + n:N + n + Na], float(u[-1])
    S = _source(prob, eta, xi)[0]
    return SolveResult(x_s=xs.reshape(n, n), x_int=xi, eta=eta.reshape(g.nza, n), eta_el=eel,
                       jt=(S / (prob.J / g.la)).reshape(g.nza, n), jt_face=_jt_face(prob, eel, xi), converged=converged,
                       n_iter=n_iter, res_norm=res_norm)


def solve_coupled(prob: Problem, tol: float = 1e-10, max_iter: int = 60) -> SolveResult:
    ops, opa = _ops(prob)
    n = prob.grid.n
    bounded = np.arange(n * n + n)
    u0 = _initial_guess(prob)
    u, ok, it, rn = newton(lambda v: _full_system(prob, ops, opa, v), u0, tol, max_iter, unit=bounded)
    total = it
    if not ok:                                   # continuation in J
        u = u0
        for frac in (0.25, 0.5, 0.75, 1.0):
            pf = replace(prob, J=frac * prob.J)
            u, ok, it, rn = newton(lambda v, pf=pf: _full_system(pf, ops, opa, v), u, tol, max_iter, unit=bounded)
            total += it
            if not ok:
                break
    return _result(prob, u, ok, total, rn)


def solve_support(prob: Problem, j_col: np.ndarray):
    """Support alone with a prescribed reaction current per column (Neumann interface)."""
    g, n = prob.grid, prob.grid.n
    op = build_operator(prob.K, g.dx, g.dzs, w_first=np.zeros(n), w_last=prob.chan)
    flux = np.asarray(j_col, float) / F2
    rhs = -op.boundary_vector(0.0, prob.x_in)
    rhs[:n] += flux * g.dx
    xs = spla.spsolve(op.L.tocsc(), rhs).reshape(n, n)
    x_int = xs[0] - (0.5 * g.dzs) * flux / prob.K[0]
    return xs, x_int


def solve_afl(prob: Problem, x_int: np.ndarray, tol: float = 1e-10, max_iter: int = 60):
    """AFL alone (galvanostatic) with a frozen interface composition."""
    g, n = prob.grid, prob.grid.n
    N = g.nza * n
    _, opa = _ops(prob)
    vol = g.dx * g.dza
    last = np.arange(N - n, N)

    def fun(v):
        eta, eel = v[:N], v[-1]
        S, dSe, _ = _source(prob, eta, x_int)
        Ra = opa.L @ eta + opa.boundary_vector(0.0, eel) - S * vol
        Rg = np.array([np.sum(opa.t_last * (eel - eta[-n:])) - prob.J * g.W])
        Jac = sp.bmat([[opa.L - sp.diags(dSe * vol),
                        sp.csr_matrix((opa.t_last, (last, np.zeros(n, int))), shape=(N, 1))],
                       [sp.csr_matrix((-opa.t_last, (np.zeros(n, int), last)), shape=(1, N)),
                        sp.csr_matrix([[opa.t_last.sum()]])]], format="csc")
        return np.concatenate([Ra, Rg]), Jac

    eta0 = _initial_guess(prob)[n * n + n]
    v, ok, it, rn = newton(fun, np.full(N + 1, eta0), tol, max_iter)
    return v[:N].reshape(g.nza, n), float(v[-1]), ok


def solve_one_way(prob: Problem) -> SolveResult:
    """Old-style split: uniform reaction -> support -> interface composition -> AFL, no feedback.
    Used only to quantify the splitting error that the monolithic solver removes."""
    g, n = prob.grid, prob.grid.n
    xs, xi = solve_support(prob, np.full(n, prob.J))
    eta, eel, ok = solve_afl(prob, xi)
    S = _source(prob, eta.ravel(), xi)[0]
    return SolveResult(x_s=xs, x_int=xi, eta=eta, eta_el=eel,
                       jt=(S / (prob.J / prob.grid.la)).reshape(g.nza, n),
                       jt_face=_jt_face(prob, eel, xi),
                       converged=ok, n_iter=-1, res_norm=float("nan"))


def channel_inflow(prob: Problem, x_s: np.ndarray) -> float:
    """H2 molar inflow per unit depth through the channel faces [mol m^-1 s^-1]."""
    ops, _ = _ops(prob)
    return float(np.sum(ops.t_last * (prob.x_in - x_s[-1])))


def is_feasible(spec: SampleSpec, n: int = 64, x_min: float = 0.05) -> tuple[bool, float]:
    """Pre-check against the limiting current with uniform nominal-mean transport."""
    g = Grid(n, spec.la)
    K = ph.c_total(spec.T) * ph.d_bosanquet(spec.d_pore, spec.T) * spec.eps_tau_mean
    bh, bw = ph.tafel_slopes(spec.T)
    prob = Problem(grid=g, K=np.full((n, n), K), sigma=np.ones((g.nza, n)), istar=np.ones((g.nza, n)),
                   chan=channel_fraction(g, spec.rib_frac), x_in=spec.x_in, J=spec.J, b_h=bh, b_w=bw)
    _, xi = solve_support(prob, np.full(n, prob.J))
    m = float(xi.min())
    return m >= x_min, m


def qoi(res: SolveResult) -> dict[str, float]:
    return {"eta_el": res.eta_el, "x_min": float(res.x_int.min()),
            "x_int_mean": float(res.x_int.mean()), "jt_max": float(res.jt_face.max())}
