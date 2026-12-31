import json

import numpy as np
import pytest
import torch

from hero_no.d2nn.metrics import field_metrics, normalized_mse


def test_metrics_perfect_and_scale():
    y = np.random.default_rng(0).normal(size=(4, 3, 8, 8))
    m = field_metrics(y, y)
    assert all(v["r2"] == pytest.approx(1.0) and v["rmse"] == 0.0 for v in m.values())
    t = torch.from_numpy(y).float()
    assert normalized_mse(t + 0.1, t, torch.tensor([0.1, 0.1, 0.1])).item() == pytest.approx(1.0, rel=1e-5)


@pytest.mark.parametrize("model", ["heronet", "fno", "pinn", "prior"])
def test_train_two_epochs_writes_outputs(synth_h5, tmp_path, model):
    from scripts.d2_train import train
    out = tmp_path / "runs"
    s = train(model, 0, out, data_dir=synth_h5.parent, epochs=2, batch=2, device="cpu")
    d = out / model / "seed_0"
    for f in ("summary.json", "pred_val.npz", "pred_test.npz", "target_stats.json"):
        assert (d / f).exists()
    z = np.load(d / "pred_test.npz")
    assert z["pred"].shape == (1, 3, 64, 64) and z["index"].tolist() == [2]
    assert s["n_train"] == 2 and s["dropped_train"] == [3]


def test_selection_uses_val_only(synth_h5, tmp_path, monkeypatch):
    import scripts.d2_train as tr
    seen = []
    real = tr.load_split
    monkeypatch.setattr(tr, "load_split", lambda k, **kw: seen.append(k) or real(k, **kw))
    calls = []
    real_eval = tr._val_loss
    monkeypatch.setattr(tr, "_val_loss", lambda m, loader, *a: calls.append(loader.dataset.indices) or real_eval(m, loader, *a))
    tr.train("fno", 0, tmp_path / "r", data_dir=synth_h5.parent, epochs=2, batch=2, device="cpu")
    assert calls and all(ix == [2] for ix in calls)              # val indices only
    assert seen.index("cal") > seen.index("val")                 # cal loaded only after training, for predictions


def test_stale_checkpoint_is_removed(synth_h5, tmp_path):
    from scripts.d2_train import train
    d = tmp_path / "r" / "fno" / "seed_0"
    d.mkdir(parents=True)
    (d / "best.pt").write_bytes(b"stale")
    train("fno", 0, tmp_path / "r", data_dir=synth_h5.parent, epochs=2, batch=2, device="cpu")
    assert torch.load(d / "best.pt", weights_only=False)["epoch"] in (0, 1)


def test_nan_val_loss_raises(synth_h5, tmp_path, monkeypatch):
    import scripts.d2_train as tr
    monkeypatch.setattr(tr, "_val_loss", lambda *a: float("nan"))
    with pytest.raises(RuntimeError, match="fno"):
        tr.train("fno", 0, tmp_path / "r", data_dir=synth_h5.parent, epochs=2, batch=2, device="cpu")


def test_tag_and_model_kw(synth_h5, tmp_path):
    from scripts.d2_train import train
    train("heronet", 0, tmp_path / "o", data_dir=synth_h5.parent, epochs=1, tag="noL2",
          model_kw={"l2": False}, device="cpu")
    d = tmp_path / "o" / "heronet__noL2" / "seed_0"
    j = json.loads((d / "summary.json").read_text())
    assert j["tag"] == "noL2" and j["model_kw"] == {"l2": False}
    assert set(j["K_test_mean"]) == {"D_eff", "sigma", "i_star"}
    assert (d / "pred_test.npz").exists()


def test_overwrite_guard(synth_h5, tmp_path):
    from scripts.d2_train import train
    d = tmp_path / "r" / "fno" / "seed_0"
    d.mkdir(parents=True)
    (d / "summary.json").write_text("{}")
    with pytest.raises(FileExistsError):
        train("fno", 0, tmp_path / "r", data_dir=synth_h5.parent, epochs=1, batch=2, device="cpu")
    assert (d / "summary.json").read_text() == "{}"              # finished run untouched
    train("fno", 0, tmp_path / "r", data_dir=synth_h5.parent, epochs=1, batch=2, device="cpu", force=True)
    assert json.loads((d / "summary.json").read_text())["model"] == "fno"
