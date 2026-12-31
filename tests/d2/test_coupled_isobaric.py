import numpy as np
import pytest

from hero_no.d2 import physics as ph
from hero_no.d2.coupled_isobaric import (Problem, build_problem, channel_inflow, is_feasible, qoi,
                                solve_coupled, solve_one_way)
from hero_no.d2.gci import gci_three
from hero_no.d2.grid import Grid
from hero_no.d2.sampling import draw_sample


def _uniform_problem(n, K, chan, J, x_in=0.9, sigma=0.1, istar=1e9, la=10e-6):
    g = Grid(n, la)
    bh, bw = ph.tafel_slopes(1073.0)
    return Problem(grid=g, K=np.full((n, n), K), sigma=np.full((g.nza, n), sigma),
                   istar=np.full((g.nza, n), istar), chan=np.asarray(chan, float),
                   x_in=x_in, J=J, b_h=bh, b_w=bw)


def test_uniform_no_rib_matches_1d_analytic():
    n, K, J = 32, 1e-4, 5e3
    res = solve_coupled(_uniform_problem(n, K, np.ones(n), J))
    assert res.converged
    expected = 0.9 - (J / (2 * ph.F_FARADAY)) * 0.5e-3 / K
    assert np.allclose(res.x_int, expected, atol=1e-9)


def test_afl_low_current_matches_cosh_solution():
    n, J, sigma, istar, la = 32, 1.0, 0.1, 1e9, 10e-6
    prob = _uniform_problem(n, 1e3, np.ones(n), J, x_in=0.5, sigma=sigma, istar=istar, la=la)
    res = solve_coupled(prob)
    k = istar * (1 / prob.b_h + 1 / prob.b_w)
    lam = np.sqrt(sigma / k)
    exact = J * lam / sigma / np.tanh(la / lam)
    assert res.eta_el == pytest.approx(exact, rel=1e-3)


@pytest.mark.parametrize("seed,rib", [(1, None), (2, 0.3337)])
def test_conservation(seed, rib):
    spec = draw_sample(seed) if rib is None else draw_sample(seed, rib_frac=rib, J=3e3)
    prob = build_problem(spec, 64)
    res = solve_coupled(prob)
    assert res.converged
    target = prob.J * prob.grid.W / (2 * ph.F_FARADAY)
    assert channel_inflow(prob, res.x_s) == pytest.approx(target, rel=1e-8)
    assert (res.jt.mean() == pytest.approx(1.0, rel=1e-8))


def test_conservation_unaligned_rib():
    test_conservation(3, 0.3337)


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
        assert set(qoi(res)) == {"eta_el", "x_min", "x_int_mean", "jt_max"}


def test_fast_kinetics_thin_zone_converges():
    spec = draw_sample(7, i_ref=3.5e9, sigma_mean=0.02, la=20e-6, J=8e3)
    res = solve_coupled(build_problem(spec, 64))
    assert res.converged
    assert np.all(np.isfinite(res.eta))


def test_near_limiting_stays_positive():
    spec = draw_sample(8, eps_tau_mean=0.05, d_pore=0.6e-6, rib_frac=0.65, x_in=0.6)
    J_hi = spec.J
    # raise J until the feasibility estimate approaches its limit
    for J in np.linspace(1e3, 1.2e4, 23):
        ok, xmin = is_feasible(draw_sample(8, eps_tau_mean=0.05, d_pore=0.6e-6,
                                           rib_frac=0.65, x_in=0.6, J=J))
        if not ok:
            break
        J_hi = J
    res = solve_coupled(build_problem(draw_sample(8, eps_tau_mean=0.05, d_pore=0.6e-6,
                                                  rib_frac=0.65, x_in=0.6, J=J_hi), 64))
    assert res.converged
    assert res.x_s.min() > 0 and np.all(np.isfinite(res.x_s))


def test_infeasible_corner_rejected():
    spec = draw_sample(0, eps_tau_mean=0.03, d_pore=0.5e-6, rib_frac=0.7, J=1.2e4, x_in=0.5)
    ok, xmin = is_feasible(spec)
    assert not ok and xmin < 0.05


@pytest.mark.slow
def test_qoi_grid_convergence():
    spec = draw_sample(1)
    q = {n: qoi(solve_coupled(build_problem(spec, n))) for n in (64, 128, 256)}
    for key in ("x_min", "x_int_mean", "jt_max"):
        g = gci_three(q[256][key], q[128][key], q[64][key])
        print(key, g)
        assert g["gci_fine"] < 0.01


def test_isobaric_reference_runs_with_refined_afl():
    res = solve_coupled(build_problem(draw_sample(1), 64))
    assert res.converged and res.eta.shape == (256, 64)
