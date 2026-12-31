import torch

from hero_no.residual.additive import AdditiveResidual
from hero_no.residual.multiplicative import MultiplicativeResidual


def test_forward_aux_matches_legacy_and_accepts_13_channels():
    torch.manual_seed(0)
    v = torch.randn(2, 3, 16, 16)
    e, s1, s2 = torch.rand(3, 2, 16, 16)
    for cls in (MultiplicativeResidual, AdditiveResidual):
        m = cls(n_field_channels=3, n_aux_channels=3)
        assert torch.equal(m(v, e, s1, s2), m.forward_aux(v, torch.stack([e, s1, s2], 1)))
        m13 = cls(n_field_channels=3, n_aux_channels=13)
        assert m13.forward_aux(v, torch.rand(2, 13, 16, 16)).shape == v.shape
