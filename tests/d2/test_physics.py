import numpy as np
import pytest

from hero_no.d2 import physics as ph


def test_binary_diffusivity_matches_jiang_virkar_table1():
    assert ph.d_binary(1073.0) == pytest.approx(7.704e-4, rel=1e-12)
    assert ph.d_binary(473.0) == pytest.approx(1.819e-4, rel=0.02)   # Table I, 473 K


def test_knudsen_matches_jiang_virkar_text():
    # mean pore radius 0.5 um -> D_K,H2 = 11.3 cm^2/s at 800 C (Jiang & Virkar 2003)
    assert ph.d_knudsen(1.0e-6, 1073.0) == pytest.approx(11.3e-4, rel=0.02)


def test_bosanquet_is_harmonic_sum():
    d = ph.d_bosanquet(1.0e-6, 1073.0)
    assert 1.0 / d == pytest.approx(1.0 / ph.d_knudsen(1e-6, 1073.0) + 1.0 / ph.d_binary(1073.0))


def test_tafel_slopes_scale_with_temperature():
    bh, bw = ph.tafel_slopes(1073.0)
    assert (bh, bw) == pytest.approx((0.1, 0.3))
    assert ph.tafel_slopes(973.0)[0] == pytest.approx(0.1 * 973.0 / 1073.0)


def test_istar_arrhenius_reference():
    assert ph.i_star_at(1e9, 1073.0) == pytest.approx(1e9)
    assert ph.i_star_at(1e9, 973.0) < 1e9


def test_bv_source_zero_at_reference_and_derivatives():
    S, dSe, dSx = ph.bv_source(np.array([0.0]), np.array([0.6]), 1e9, 0.1, 0.3, 0.6)
    assert abs(S[0]) < 1e-6
    eta, x, h = np.array([0.05]), np.array([0.4]), 1e-7
    S0, dSe, dSx = ph.bv_source(eta, x, 2e9, 0.1, 0.3, 0.7)
    Se = (ph.bv_source(eta + h, x, 2e9, 0.1, 0.3, 0.7)[0] - ph.bv_source(eta - h, x, 2e9, 0.1, 0.3, 0.7)[0]) / (2 * h)
    Sx = (ph.bv_source(eta, x + h, 2e9, 0.1, 0.3, 0.7)[0] - ph.bv_source(eta, x - h, 2e9, 0.1, 0.3, 0.7)[0]) / (2 * h)
    assert dSe[0] == pytest.approx(Se[0], rel=1e-6)
    assert dSx[0] == pytest.approx(Sx[0], rel=1e-6)
