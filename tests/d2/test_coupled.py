import numpy as np
import pytest

from hero_no.d2 import physics as ph
from hero_no.d2.coupled import (Problem, build_problem, channel_inflow, is_feasible, qoi, solve_coupled,
                                solve_afl, solve_one_way, _full_system)
from hero_no.d2.dgm1d import drop_dgm
from hero_no.d2.gci import gci_three
from hero_no.d2.grid import Grid
from hero_no.d2.sampling import draw_sample
from hero_no.d2.support_dgm import SupportGas

F2 = 2 * ph.F_FARADAY


def _uniform(n, J, et=0.1, d=1e-6, x_in=0.9, sigma=0.1, istar=1e9, la=10e-6, chan=None):
    g = Grid(n, la)
    bh, bw = ph.tafel_slopes(1073.0)
    gas = SupportGas(eps_tau=np.full((n, n), et), d_pore=d, T=1073.0,
                     chan=np.ones(n) if chan is None else chan, x_in=x_in, dx=g.dx, dz=g.dzs)
    return Problem(grid=g, gas=gas, sigma=np.full((g.nza, n), sigma), istar=np.full((g.nza, n), istar),
                   x_in=x_in, J=J, b_h=bh, b_w=bw)


def test_uniform_no_rib_matches_dgm_ode():
    n, J = 128, 5e3
    res = solve_coupled(_uniform(n, J))
    assert res.converged
    drop, dp = drop_dgm(J / F2, 0.5e-3, 0.1, 1e-6, 1073.0, 0.9)
    assert np.allclose(0.9 - res.x_int, drop, rtol=1e-4)
    assert np.allclose(res.p_int - ph.P_ATM, dp, rtol=1e-3)


def test_afl_low_current_matches_cosh_solution():
    n, J, sigma, istar, la = 32, 1.0, 0.1, 1e9, 10e-6
    prob = _uniform(n, J, et=0.2, d=1.5e-6, x_in=0.5, sigma=sigma, istar=istar, la=la)
    res = solve_coupled(prob)
    # partial-pressure kinetics linearised about eta = 0 at the solved interface state: the support
    # depletion (y_int < x_in) shifts the equilibrium by -S0/k, which is 3 % of eta_el at J = 1 A/m^2
    y, q = res.x_int.mean(), res.p_int.mean() / ph.P_ATM
    S0 = istar * q * (y / 0.5 - (1 - y) / 0.5)
    k = istar * q * (y / 0.5 / prob.b_h + (1 - y) / 0.5 / prob.b_w)
    lam = np.sqrt(sigma / k)
    assert res.eta_el == pytest.approx(J * lam / sigma / np.tanh(la / lam) - S0 / k, rel=1e-3)


@pytest.mark.parametrize("seed,rib", [(1, None), (2, 0.3337)])
def test_species_conservation(seed, rib):
    spec = draw_sample(seed) if rib is None else draw_sample(seed, rib_frac=rib, J=3e3)
    prob = build_problem(spec, 64)
    res = solve_coupled(prob)
    assert res.converged
    target = prob.J * prob.grid.W / F2
    h2_in, h2o_out = channel_inflow(prob, res)
    assert h2_in == pytest.approx(target, rel=1e-8)
    assert h2o_out == pytest.approx(target, rel=1e-8)
    assert res.jt.mean() == pytest.approx(1.0, rel=1e-8)


def test_full_jacobian_matches_finite_differences():
    n = 4
    rng = np.random.default_rng(2)
    prob = _uniform(n, 3e3)
    g = prob.grid
    N, Na = n * n, g.nza * n
    u = np.concatenate([0.8 + 0.05 * rng.random(N), 1.0 + 0.01 * rng.random(N), 0.75 + 0.05 * rng.random(n),
                        1.0 + 0.01 * rng.random(n), 0.2 + 0.05 * rng.random(Na), [0.25]])
    R, Ja = _full_system(prob, u)
    Ja = Ja.toarray()
    Jf = np.zeros_like(Ja)
    for k in range(u.size):
        h = 1e-7 * max(1.0, abs(u[k]))
        up, um = u.copy(), u.copy()
        up[k] += h
        um[k] -= h
        Jf[:, k] = (_full_system(prob, up)[0] - _full_system(prob, um)[0]) / (2 * h)
    for rows in (slice(0, 2 * N + 2 * n), slice(2 * N + 2 * n, None)):
        scale = np.max(np.abs(Jf[rows]))
        assert np.max(np.abs(Ja[rows] - Jf[rows])) < 1e-6 * scale


def test_random_samples_converge_and_one_way_differs():
    for s in range(4):
        spec = draw_sample(100 + s)
        if not is_feasible(spec)[0]:
            continue
        prob = build_problem(spec, 64)
        res = solve_coupled(prob)
        assert res.converged and res.n_iter < 40
        ow = solve_one_way(prob)
        assert ow.converged
        assert abs(ow.eta_el - res.eta_el) > 0 or np.max(np.abs(ow.x_s - res.x_s)) > 0
        assert set(qoi(res)) == {"eta_el", "x_min", "x_int_mean", "jt_max", "dp_max"}


def test_fast_kinetics_thin_zone_converges():
    spec = draw_sample(7, i_ref=3.5e9, sigma_mean=0.02, la=20e-6, J=8e3)
    res = solve_coupled(build_problem(spec, 64))
    assert res.converged and np.all(np.isfinite(res.eta))


def test_near_limiting_stays_positive():
    J_hi = 1e3
    for J in np.linspace(1e3, 1.2e4, 23):
        if not is_feasible(draw_sample(8, eps_tau_mean=0.05, d_pore=0.6e-6, rib_frac=0.65, x_in=0.6, J=J))[0]:
            break
        J_hi = J
    res = solve_coupled(build_problem(draw_sample(8, eps_tau_mean=0.05, d_pore=0.6e-6, rib_frac=0.65,
                                                  x_in=0.6, J=J_hi), 64))
    assert res.converged and res.x_s.min() > 0 and res.p_s.min() > 0


def test_infeasible_corner_rejected():
    ok, xmin = is_feasible(draw_sample(0, eps_tau_mean=0.03, d_pore=0.5e-6, rib_frac=0.7, J=1.2e4, x_in=0.5))
    assert not ok and xmin < 0.05


@pytest.mark.slow
def test_qoi_grid_convergence():
    spec = draw_sample(1)
    q = {n: qoi(solve_coupled(build_problem(spec, n))) for n in (64, 128, 256)}
    for key in ("eta_el", "x_min", "jt_max"):
        r = gci_three(q[256][key], q[128][key], q[64][key])
        assert not r["diverging"] and r["gci_fine"] < 0.01, (key, r)


def test_afl_uses_interface_pressure_factor():
    prob = _uniform(32, 8e3, et=0.05, d=0.5e-6, x_in=0.7)
    res = solve_coupled(prob)
    assert res.converged
    y_int, q_int = res.x_int, res.p_int / ph.P_ATM
    assert np.allclose(q_int, q_int[0])
    _, e_with, ok1 = solve_afl(prob, y_int, q_int)
    _, e_ones, ok2 = solve_afl(prob, y_int, np.ones_like(q_int))
    assert ok1 and ok2
    print(f"eta_el coupled={res.eta_el!r} afl(q_int)={e_with!r} afl(q=1)={e_ones!r}")
    assert abs(res.eta_el - e_with) <= 1e-9 * abs(e_with)
    assert abs(res.eta_el - e_ones) > 1e-4 * abs(e_with)
