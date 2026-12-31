import pytest
import torch

from hero_no.d2nn.baselines import MODELS, afl_residual, build
from tests.d2nn.test_prior import _phys


@pytest.mark.parametrize("name", MODELS)
def test_every_model_maps_13_to_3(name):
    m = build(name)
    y = m(torch.rand(2, 13, 32, 32), _phys(n=32))
    assert y.shape == (2, 3, 32, 32) and torch.isfinite(y).all()


def test_fno_lno_any_resolution():
    for name in ("fno", "lno", "deeponet"):
        m = build(name)
        for n in (32, 64):
            assert m(torch.rand(1, 13, n, n), _phys(B=1, n=n)).shape == (1, 3, n, n)


def test_afl_residual_zero_for_exact_solution():
    B, n, la, J, sig = 1, 16, 10e-6, 5e3, 0.1
    s = (torch.arange(n, dtype=torch.float64) + 0.5) / n * la
    c = 3e7
    eta = (c * s ** 2)[None, :, None].expand(B, n, n)           # sigma eta'' = 2 sigma c
    jt = torch.full((B, n, n), 2 * sig * c / (J / la), dtype=torch.float64)
    r = afl_residual(eta, jt, torch.full((B, n, n), sig, dtype=torch.float64),
                     torch.tensor([J], dtype=torch.float64), torch.tensor([la], dtype=torch.float64))
    assert r.shape == (B, n - 2, n - 2) and r.abs().max() < 1e-9
