import json

import numpy as np
import pytest
import torch

from hero_no.d2nn.baselines import build, is_pinn
from hero_no.d2nn.fno_res import FNOResD2
from hero_no.d2nn.heronet import PriorOnly
from tests.d2nn.test_prior import _phys

MEAN, STD = [0.7, 0.2, 1.0], [0.01, 0.02, 0.1]


def _model():
    m = FNOResD2()
    m.set_target_stats(MEAN, STD)
    return m


def test_fno_res_identity_at_init():
    x, phys = torch.rand(2, 13, 32, 32), _phys(n=32)
    with torch.no_grad():
        y = _model()(x, phys)
        ref = PriorOnly()(x, phys)
    assert y.shape == (2, 3, 32, 32)
    assert torch.allclose(y, ref.to(y.dtype), atol=1e-6)


def test_fno_res_input_channels():
    m = _model()
    assert m.net.fno.in_channels == 16 and m.net.fno.positional_embedding.in_channels == 16
    for n in (32, 64):
        assert m(torch.rand(2, 13, n, n), _phys(n=n)).shape == (2, 3, n, n)


def test_fno_res_buffers_roundtrip():
    m = _model()
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.01)
    sd = {k: v for k, v in m.state_dict().items() if k != "_metadata"}
    m2 = FNOResD2()
    m2.load_state_dict(sd)
    assert torch.equal(m.y_mean, m2.y_mean) and torch.equal(m.y_std, m2.y_std)
    x, phys = torch.rand(2, 13, 32, 32), _phys(n=32)
    with torch.no_grad():
        assert torch.equal(m(x, phys), m2(x, phys))


def test_build_contract():
    assert isinstance(build("fno_res"), FNOResD2) and not is_pinn(build("fno_res"))
    with pytest.raises(ValueError):
        build("fno_res", layout="b")


def test_load_model_restores_target_stats(tmp_path):
    from scripts.d2_predict import load_model
    m = _model()
    ckpt = tmp_path / "best.pt"
    torch.save({"model": {k: v for k, v in m.state_dict().items() if k != "_metadata"}}, ckpt)
    m2 = load_model("fno_res", None, ckpt)
    assert np.allclose(m2.y_std.numpy(), STD) and np.allclose(m2.y_mean.numpy(), MEAN)


def test_train_sets_target_stats(synth_h5, tmp_path):
    from scripts.d2_train import train
    train("fno_res", 0, tmp_path / "r", data_dir=synth_h5.parent, epochs=1, batch=2, device="cpu")
    d = tmp_path / "r" / "fno_res" / "seed_0"
    sd = torch.load(d / "best.pt", weights_only=False)["model"]
    st = json.loads((d / "target_stats.json").read_text())
    assert np.allclose(sd["y_std"].numpy(), st["std"], rtol=1e-6)
    assert np.allclose(sd["y_mean"].numpy(), st["mean"], rtol=1e-6)
