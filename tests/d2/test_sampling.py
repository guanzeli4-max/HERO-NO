import numpy as np
import pytest

from hero_no.d2.grid import cell_average
from hero_no.d2.sampling import ID_RANGES, OOD_RANGES, draw_sample, evaluate_inputs, fine_inputs


def test_draw_is_deterministic():
    a, b = draw_sample(5), draw_sample(5)
    assert a.T == b.T and a.J == b.J
    assert np.array_equal(a.f_support.omega, b.f_support.omega)


def test_draws_respect_ranges_and_rib_snap():
    r = ID_RANGES
    for s in range(200):
        sp = draw_sample(s)
        assert r.T[0] <= sp.T <= r.T[1]
        assert r.J[0] <= sp.J <= r.J[1]
        assert r.eps_tau_mean[0] <= sp.eps_tau_mean <= r.eps_tau_mean[1]
        assert sp.rib_frac * 64 == pytest.approx(round(sp.rib_frac * 64), abs=1e-12)


def test_rib_snap_aligned_and_inside_ood_intervals():
    from hero_no.d2.grid import Grid, channel_fraction
    for name, r in OOD_RANGES.items():
        for s in range(100):
            f = draw_sample(s, r).rib_frac
            assert f * 64 == pytest.approx(round(f * 64), abs=1e-12)
            if name == "ood_rib":
                assert (0.2 <= f < 0.3) or (0.7 < f <= 0.8)
    for n in (64, 128, 256, 512):
        ch = channel_fraction(Grid(n, 10e-6), draw_sample(3).rib_frac)
        assert np.all((np.abs(ch) < 1e-9) | (np.abs(ch - 1.0) < 1e-9))


def test_overrides_do_not_shift_other_draws():
    a = draw_sample(9)
    b = draw_sample(9, J=1.2e4)
    assert b.J == 1.2e4 and a.T == b.T and a.la == b.la
    assert np.array_equal(a.f_sigma.a, b.f_sigma.a)


def test_ood_rib_is_two_sided():
    fr = [draw_sample(s, OOD_RANGES["ood_rib"]).rib_frac for s in range(200)]
    assert min(fr) < 0.3 and max(fr) > 0.7
    assert all(not (0.3 < f < 0.7) for f in fr)


def test_evaluate_inputs_shapes_and_clip():
    sp = draw_sample(1)
    grid, inp = evaluate_inputs(sp, 64)
    assert grid.la == sp.la and grid.nza == 256
    assert inp.eps_tau.shape == (64, 64)
    assert inp.sigma.shape == inp.lam.shape == (256, 64)
    assert inp.chan.shape == (64,)
    assert inp.eps_tau.min() >= sp.clip_eps_tau[0] and inp.eps_tau.max() <= sp.clip_eps_tau[1]
    assert inp.sigma.min() >= sp.clip_sigma[0] and inp.lam.max() <= sp.clip_lam[1]
    # columns that never touch the clip bounds are exactly linear in depth (cell averages of a ramp)
    lo, hi = sp.clip_sigma
    free = (inp.sigma.min(axis=0) > lo * 1.01) & (inp.sigma.max(axis=0) < hi * 0.99)
    assert free.any()
    d2 = np.diff(inp.sigma[:, free], n=2, axis=0)
    assert np.all(np.abs(d2) < 1e-12)
    # ramp direction: row 0 is the interface side (s small)
    ramp0 = 1.0 + sp.slope_sigma * (grid.sa[0] / grid.la - 0.5)
    ramp1 = 1.0 + sp.slope_sigma * (grid.sa[-1] / grid.la - 0.5)
    ratio = inp.sigma[0, free] / inp.sigma[-1, free]
    assert np.allclose(ratio, ramp0 / ramp1, rtol=1e-3)


def test_inputs_are_nested_across_resolutions():
    sp = draw_sample(3)
    fine = fine_inputs(sp)
    _, a64 = evaluate_inputs(sp, 64, fine=fine)
    _, a128 = evaluate_inputs(sp, 128, fine=fine)
    assert np.allclose(a64.eps_tau, cell_average(a128.eps_tau, 2), atol=1e-14)
    assert np.allclose(a64.sigma, cell_average(a128.sigma, 2), atol=1e-14)


def test_resolution_must_divide_ref():
    with pytest.raises(ValueError):
        evaluate_inputs(draw_sample(3), 96)
