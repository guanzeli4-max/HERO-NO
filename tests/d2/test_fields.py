import math

import numpy as np
import pytest

from hero_no.d2.fields import lognormal_map, make_field
from hero_no.d2.grid import Grid, cell_average


def test_deterministic_given_seed():
    f1 = make_field(np.random.default_rng(3), 1e-4, 2)
    f2 = make_field(np.random.default_rng(3), 1e-4, 2)
    x = np.linspace(0, 1e-3, 7)
    assert np.array_equal(f1(x, x), f2(x, x))


def test_unit_variance_and_correlation_at_ell():
    ell = 1e-4
    v0, v1 = [], []
    for s in range(400):
        f = make_field(np.random.default_rng(s), ell, 1)
        v0.append(f(np.array([0.0]))[0])
        v1.append(f(np.array([ell]))[0])
    v0, v1 = np.array(v0), np.array(v1)
    assert np.var(v0) == pytest.approx(1.0, abs=0.15)
    assert np.mean(v0 * v1) == pytest.approx(math.exp(-0.5), abs=0.1)


def test_same_physical_field_across_resolutions():
    f = make_field(np.random.default_rng(11), 50e-6, 2)
    g256, g64 = Grid(256, 10e-6), Grid(64, 10e-6)
    X, Z = np.meshgrid(g256.xc, g256.zs)
    fine = cell_average(f(X, Z), 4)
    X4, Z4 = np.meshgrid(g64.xc, g64.zs)
    assert np.max(np.abs(fine - f(X4, Z4))) < 0.03


def test_lognormal_map_mean_and_clip():
    g = np.random.default_rng(0).normal(size=200000)
    p = lognormal_map(g, 0.1, 0.2, -np.inf, np.inf)
    assert p.mean() == pytest.approx(0.1, rel=0.01)
    q = lognormal_map(g, 0.1, 0.2, 0.08, 0.12)
    assert q.min() >= 0.08 and q.max() <= 0.12


def test_grid2d_matches_pointwise():
    f = make_field(np.random.default_rng(4), 80e-6, 2)
    x = np.linspace(0, 1e-3, 17)
    z = np.linspace(0, 0.5e-3, 9)
    X, Z = np.meshgrid(x, z)
    assert np.allclose(f.grid2d(x, z), f(X, Z), atol=1e-12)
