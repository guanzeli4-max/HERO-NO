import numpy as np
import pytest

from hero_no.d2 import physics as ph
from hero_no.d2.dgm1d import drop_dgm
from hero_no.d2.support_dgm import (SupportGas, channel_fluxes, solve_support_dgm, support_jacobian,
                                    support_residual)

F2 = 2 * ph.F_FARADAY


def _gas(n, et=0.1, d=1e-6, chan=None, x_in=0.9, T=1073.0, rng=None):
    eps = np.full((n, n), et) if rng is None else et * np.exp(0.3 * rng.normal(size=(n, n)))
    return SupportGas(eps_tau=eps, d_pore=d, T=T, chan=np.ones(n) if chan is None else chan,
                      x_in=x_in, dx=1e-3 / n, dz=0.5e-3 / n)


def test_one_column_matches_dgm_ode():
    n, J = 128, 6e3
    sg = _gas(n)
    y, q, yi, qi, ok = solve_support_dgm(sg, np.full(n, J))
    assert ok
    drop, dp = drop_dgm(J / F2, 0.5e-3, 0.1, 1e-6, 1073.0, 0.9)
    assert np.allclose(0.9 - yi, drop, rtol=1e-4)
    assert np.allclose((qi - 1.0) * ph.P_ATM, dp, rtol=1e-3)
    assert dp > 0                                  # pressure above 1 atm is allowed


def test_species_conservation_with_rib_and_heterogeneity():
    n, J = 32, 4e3
    rng = np.random.default_rng(0)
    chan = np.clip((np.arange(n) + 1 - 0.37 * n), 0, 1)        # partial face at the rib edge
    sg = _gas(n, chan=chan, rng=rng)
    jcol = J * (1 + 0.2 * np.sin(np.linspace(0, 3, n)))
    y, q, yi, qi, ok = solve_support_dgm(sg, jcol)
    assert ok
    z = np.concatenate([y.ravel(), q.ravel(), yi, qi])
    h2_in, h2o_out = channel_fluxes(z, sg)
    target = float(np.sum(jcol) * sg.dx / F2)
    assert h2_in == pytest.approx(target, rel=1e-8)
    assert h2o_out == pytest.approx(target, rel=1e-8)


def test_jacobian_matches_finite_differences():
    n = 4
    rng = np.random.default_rng(1)
    sg = _gas(n, chan=np.array([0.0, 0.3, 1.0, 1.0]), rng=rng)
    N = n * n
    z = np.concatenate([0.8 + 0.05 * rng.random(N), 1.0 + 0.02 * rng.random(N),
                        0.7 + 0.05 * rng.random(n), 1.0 + 0.02 * rng.random(n)])
    jcol = 5e3 * (1 + rng.random(n))
    Ja = support_jacobian(z, sg, lambda zz: jcol).toarray()
    Jf = np.zeros_like(Ja)
    for k in range(z.size):
        h = 1e-7 * max(1.0, abs(z[k]))
        zp, zm = z.copy(), z.copy()
        zp[k] += h
        zm[k] -= h
        Jf[:, k] = (support_residual(zp, sg, jcol) - support_residual(zm, sg, jcol)) / (2 * h)
    scale = np.max(np.abs(Jf))
    assert np.max(np.abs(Ja - Jf)) < 1e-6 * scale


def test_large_pores_dgm_isobaric_relation_matches_1d():
    from hero_no.d2.coupled_isobaric import Problem, solve_support
    from hero_no.d2.dgm1d import drop_isobaric
    from hero_no.d2.grid import Grid
    n, J, et, d = 64, 3e3, 0.1, 1e-4
    sg = _gas(n, et=et, d=d)
    _, _, yi, _, ok = solve_support_dgm(sg, np.full(n, J))
    assert ok
    g = Grid(n, 10e-6)
    K = ph.c_total(1073.0) * ph.d_bosanquet(d, 1073.0) * et
    prob = Problem(grid=g, K=np.full((n, n), K), sigma=np.ones((g.nza, n)), istar=np.ones((g.nza, n)),
                   chan=np.ones(n), x_in=0.9, J=J, b_h=0.1, b_w=0.3)
    _, xi_iso = solve_support(prob, np.full(n, J))
    rel2d = float(np.mean((0.9 - yi) / (0.9 - xi_iso) - 1.0))
    dd, _ = drop_dgm(J / F2, 0.5e-3, et, d, 1073.0, 0.9)
    rel1d = dd / drop_isobaric(J / F2, 0.5e-3, et, d, 1073.0) - 1.0
    assert abs(rel2d - rel1d) < 0.05 * abs(rel1d) + 1e-6


def test_rib_heterogeneous_columns_match_isobaric_relation():
    """Regression guard for the lateral faces: per-column DGM/isobaric ratio equals the 1-D relation."""
    from hero_no.d2.coupled_isobaric import Problem, solve_support
    from hero_no.d2.dgm1d import drop_isobaric
    from hero_no.d2.grid import Grid
    n, J, d = 32, 3e3, 1e-4
    chan = np.clip(np.arange(n) + 1 - 0.37 * n, 0, 1)
    rng = np.random.default_rng(5)
    eps = 0.1 * np.exp(0.3 * rng.normal(size=(n, n)))
    sg = SupportGas(eps_tau=eps, d_pore=d, T=1073.0, chan=chan, x_in=0.9, dx=1e-3 / n, dz=0.5e-3 / n)
    _, _, yi, _, ok = solve_support_dgm(sg, np.full(n, J))
    assert ok
    g = Grid(n, 10e-6)
    K = ph.c_total(1073.0) * ph.d_bosanquet(d, 1073.0) * eps
    prob = Problem(grid=g, K=K, sigma=np.ones((g.nza, n)), istar=np.ones((g.nza, n)),
                   chan=chan, x_in=0.9, J=J, b_h=0.1, b_w=0.3)
    _, xi_iso = solve_support(prob, np.full(n, J))
    dd, _ = drop_dgm(J / F2, 0.5e-3, 0.1, d, 1073.0, 0.9)
    rel1d = dd / drop_isobaric(J / F2, 0.5e-3, 0.1, d, 1073.0) - 1.0
    ratio = (0.9 - yi) / (0.9 - xi_iso) - 1.0
    assert np.all(np.abs(ratio - rel1d) < 0.05 * abs(rel1d)), (rel1d, ratio)
