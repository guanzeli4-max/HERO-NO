import pytest
import torch

from hero_no.d2nn.heronet import HERONOD2, PriorOnly
from tests.d2nn.test_prior import _phys


def _x(B, n):
    return torch.rand(B, 13, n, n)


def test_heronet_any_resolution():
    m = HERONOD2()
    for n in (32, 64, 128):
        assert m(_x(2, n), _phys(n=n)).shape == (2, 3, n, n)


def test_at_init_gate_one_and_k_one():
    m = HERONOD2()
    v0, K = m.prior_fields(_x(2, 32), _phys(n=32))
    assert all(torch.allclose(k, torch.ones(2)) for k in K.values())
    assert m.gate_values() == {"x_h2": 1.0, "eta": 1.0, "jt": 1.0}


def test_gradients_reach_k_head_and_l4():
    m = HERONOD2()
    m(_x(2, 32), _phys(n=32)).pow(2).mean().backward()
    assert m.k_head.mlp[-1].weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.l4.parameters())


def test_prior_only_has_no_parameters():
    m = PriorOnly()
    assert sum(p.numel() for p in m.parameters()) == 0
    y = m(_x(2, 32), _phys(n=32))
    assert y.shape == (2, 3, 32, 32) and torch.isfinite(y).all()


@pytest.mark.parametrize("flags", [dict(l2=False), dict(l3=False), dict(l4=False), dict(gate=False)])
def test_ablation_switches(flags):
    assert HERONOD2(**flags)(_x(1, 32), _phys(B=1, n=32)).shape == (1, 3, 32, 32)


def test_l1_off_has_no_k_head_and_unit_k():
    m = HERONOD2(l1=False)
    assert m.k_head is None
    _, K = m.prior_fields(_x(2, 32), _phys(n=32))
    assert all(torch.allclose(v, torch.ones_like(v)) for v in K.values())


def test_prior_kappa_passed_through():
    assert HERONOD2(prior_kappa_D=3.7).prior.kappa_D == 3.7
    assert PriorOnly(kappa_D=3.7).prior.kappa_D == 3.7
