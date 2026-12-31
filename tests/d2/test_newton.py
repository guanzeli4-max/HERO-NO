import numpy as np
import scipy.sparse as sp

from hero_no.d2.newton import newton


def test_newton_solves_scalar_system():
    fun = lambda u: (np.array([u[0] ** 2 - 2.0]), sp.csc_matrix([[2 * u[0]]]))
    u, ok, it, res = newton(fun, np.array([1.0]))
    assert ok and abs(u[0] - np.sqrt(2.0)) < 1e-12 and res < 1e-8


def test_newton_respects_positive_bounds():
    # root at u = 3 lies outside (0, 1) but is allowed for a positive-only unknown
    fun = lambda u: (np.array([u[0] - 3.0]), sp.csc_matrix([[1.0]]))
    u, ok, _, _ = newton(fun, np.array([0.5]), positive=np.array([0]))
    assert ok and abs(u[0] - 3.0) < 1e-12
    u2, ok2, _, _ = newton(fun, np.array([0.5]), unit=np.array([0]))
    assert not ok2                     # a unit-bounded unknown may not leave (0, 1)
