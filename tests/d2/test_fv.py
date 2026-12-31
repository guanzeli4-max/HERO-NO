import numpy as np
import pytest
import sympy as sy

from hero_no.d2.fv import build_operator, solve_linear

xs, zs = sy.symbols("x z")
W, H = 1.0, 0.5
K_EXPR = 1 + 0.5 * sy.sin(sy.pi * zs / H) * sy.cos(2 * sy.pi * xs / W)
U_EXPR = sy.cos(sy.pi * xs / W) * (zs / H) ** 2 + 0.3 * zs / H
S_EXPR = sy.diff(K_EXPR * sy.diff(U_EXPR, xs), xs) + sy.diff(K_EXPR * sy.diff(U_EXPR, zs), zs)
k_f, u_f, s_f = (sy.lambdify((xs, zs), e, "numpy") for e in (K_EXPR, U_EXPR, S_EXPR))


def _err(n, neumann_first):
    dx, dz = W / n, H / n
    xc, zc = (np.arange(n) + 0.5) * dx, (np.arange(n) + 0.5) * dz
    X, Z = np.meshgrid(xc, zc)
    k = k_f(X, Z) * np.ones_like(X)
    w_first = np.zeros(n) if neumann_first else np.ones(n)
    op = build_operator(k, dx, dz, w_first=w_first, w_last=np.ones(n))
    flux = k_f(xc, 0.0) * 0.3 / H if neumann_first else None   # k du/dz at z = 0
    u = solve_linear(op, g_first=u_f(xc, 0.0), g_last=u_f(xc, H),
                     source=s_f(X, Z), flux_first=flux)
    return np.max(np.abs(u - u_f(X, Z)))


@pytest.mark.parametrize("neumann_first", [False, True])
def test_mms_second_order(neumann_first):
    e = [_err(n, neumann_first) for n in (32, 64, 128)]
    order = np.log2(e[1] / e[2])
    assert order >= 1.9, f"observed order {order:.3f}, errors {e}"


def test_partial_dirichlet_weight_zero_is_neumann():
    n = 8
    k = np.ones((n, n))
    a = build_operator(k, 0.1, 0.1, w_first=np.ones(n), w_last=np.zeros(n))
    assert np.all(a.t_last == 0.0)
    assert np.allclose(a.L.sum(axis=1).A1[n:-n], 0.0)   # interior rows conserve
