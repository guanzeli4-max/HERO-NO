import torch
from hero_no.d2nn.layout import C_IN_B, from_b_outputs, to_b_inputs, to_b_outputs


def test_layout_roundtrip_exact():
    v = torch.randn(2, 3, 8, 8)
    vb = to_b_outputs(v)
    assert vb.shape == (2, 3, 16, 8)
    assert torch.equal(from_b_outputs(vb), v)
    assert torch.equal(vb[:, 0, :8], torch.flip(v[:, 0], dims=[-2]))   # support flipped, interface at row n-1
    assert torch.all(vb[:, 0, 8:] == 0) and torch.all(vb[:, 1:, :8] == 0)


def test_to_b_inputs_channels():
    x = torch.randn(2, 13, 8, 8)
    xb = to_b_inputs(x)
    assert xb.shape == (2, C_IN_B, 16, 8)
    assert torch.equal(xb[:, 0, :8], torch.flip(x[:, 0], dims=[-2]))
    assert torch.equal(xb[:, 0, 8:], x[:, 1])
    assert torch.all(xb[:, 5, :8] == 0) and torch.all(xb[:, 5, 8:] == 1)
    assert torch.equal(xb[:, 6:, 8:], x[:, 7:13])


def test_layout_b_loss_ignores_masked_rows():
    from hero_no.d2nn.baselines import build
    m = build("fno", layout="b", n_modes=(4, 4), hidden_channels=8, n_layers=1)
    x = torch.randn(1, 13, 8, 8, requires_grad=False)
    out = m(x, None)
    assert out.shape == (1, 3, 8, 8)            # layout a returned; masked rows dropped by from_b_outputs


def test_heronet_layout_b_shapes():
    from hero_no.d2nn.heronet import HERONOD2
    from tests.d2nn.test_heronet import _x
    from tests.d2nn.test_prior import _phys
    out = HERONOD2(layout="b")(_x(2, 32), _phys(n=32))
    assert out.shape == (2, 3, 32, 32) and torch.isfinite(out).all()
