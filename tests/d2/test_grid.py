import numpy as np
import pytest

from hero_no.d2.grid import Grid, cell_average, channel_fraction, line_average


def test_grid_spacings():
    g = Grid(64, 10e-6)
    assert g.dx == pytest.approx(1e-3 / 64)
    assert g.dzs == pytest.approx(0.5e-3 / 64)
    assert g.dza == pytest.approx(10e-6 / 256)
    assert g.xc[0] == pytest.approx(0.5 * g.dx)
    assert g.zs[-1] == pytest.approx(0.5e-3 - 0.5 * g.dzs)


@pytest.mark.parametrize("f", [0.3, 0.3337, 0.5, 0.7])
def test_channel_fraction_integrates_exactly(f):
    g = Grid(64, 10e-6)
    ch = channel_fraction(g, f)
    assert ch.sum() * g.dx == pytest.approx((1 - f) * g.W, rel=1e-12)
    assert ch.min() >= 0 and ch.max() <= 1


def test_cell_average_is_exact_for_linear_fields():
    g = Grid(256, 10e-6)
    X, Z = np.meshgrid(g.xc, g.zs)
    a = 2 * X + 3 * Z
    g4 = Grid(64, 10e-6)
    X4, Z4 = np.meshgrid(g4.xc, g4.zs)
    assert np.allclose(cell_average(a, 4), 2 * X4 + 3 * Z4, rtol=0, atol=1e-15)
    assert np.allclose(line_average(g.xc, 4), g4.xc, atol=1e-15)


def test_afl_rows_refined():
    g = Grid(64, 10e-6)
    assert g.nza == 256 and g.sa.size == 256
    assert g.dza == pytest.approx(10e-6 / 256)
    assert Grid(64, 10e-6, m=1).nza == 64


def test_cell_average_two_factors():
    a = np.arange(8 * 4, dtype=float).reshape(8, 4)
    b = cell_average(a, 4, 2)
    assert b.shape == (2, 2)
    assert b[0, 0] == a[:4, :2].mean()
