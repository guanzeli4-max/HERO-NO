"""FEniCSx D2 solver checks (Amendment B, Task B4). Run on the VM:
    mamba run -n hero-fem python -m pytest tests/d2/test_fenicsx.py -v -m fem"""
import math

import numpy as np
import pytest

from hero_no.d2 import physics as ph
from hero_no.d2.dgm1d import drop_dgm
from hero_no.fem import HAS_DOLFINX

pytestmark = [pytest.mark.fem, pytest.mark.skipif(not HAS_DOLFINX, reason="dolfinx not installed")]

T, D_PORE, LS = 1073.0, 1e-6, 0.5e-3


def _solve(n, J, et=0.1, sigma=0.1, istar=1e9, la=10e-6, x_in=0.9, m=4):
    from hero_no.fem.d2_fenicsx import solve_coupled_fe
    b_h, b_w = ph.tafel_slopes(T)
    return solve_coupled_fe(np.full((n, n), et), np.full((m * n, n), sigma), np.full((m * n, n), istar),
                            0.0, x_in, J, b_h, b_w, la, D_PORE, T), (b_h, b_w)


def test_uniform_no_rib_matches_dgm_ode():
    J, x_in, et = 5e3, 0.9, 0.1
    out, _ = _solve(16, J, et=et, x_in=x_in)
    dy, dp = drop_dgm(J / (2 * ph.F_FARADAY), LS, et, D_PORE, T, x_in)
    np.testing.assert_allclose(out["x_int"], x_in - dy, atol=1e-5)
    np.testing.assert_allclose(out["p_int"] - ph.P_ATM, dp, rtol=1e-3)


def test_low_current_linearized_cosh():
    J, sigma, istar, la, x_in = 1.0, 0.1, 1e9, 10e-6, 0.5
    out, (b_h, b_w) = _solve(16, J, sigma=sigma, istar=istar, la=la, x_in=x_in)
    y, q = float(np.mean(out["x_int"])), float(np.mean(out["p_int"])) / ph.P_ATM
    S = lambda e: istar * q * ((y / x_in) * math.exp(e / b_h) - ((1 - y) / (1 - x_in)) * math.exp(-e / b_w))  # noqa: E731
    from scipy.optimize import brentq
    e0 = brentq(S, -0.5, 0.5)
    k = istar * q * ((y / x_in) / b_h * math.exp(e0 / b_h) + ((1 - y) / (1 - x_in)) / b_w * math.exp(-e0 / b_w))
    lam = math.sqrt(sigma / k)
    expected = e0 + J * lam / (sigma * math.tanh(la / lam))
    assert out["eta_el"] == pytest.approx(expected, rel=1e-3, abs=1e-9)
