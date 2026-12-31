import numpy as np
import pytest
import torch

from hero_no.d2nn import channels as ch
from hero_no.d2nn.dataset import D2Dataset, load_split, target_stats, valid_indices


def test_pack_shapes_and_ranges():
    n = 16
    x = ch.pack(np.full((n, n), 0.1), np.full((n, n), 0.1), np.ones((n, n)), np.r_[np.zeros(8), np.ones(8)],
                dict(T=1073.0, x_in=0.8, J=5e3, la=10e-6, d_pore=1e-6, i_ref=1e9), la=10e-6)
    assert x.shape == (13, n, n) and x.dtype == np.float32
    assert np.all(x[3, :, :8] == 0) and np.all(x[3, :, 8:] == 1)          # rib mask broadcast in z
    assert x[4, 0, 0] == pytest.approx(0.5 / n) and x[5, 0, 0] == pytest.approx(0.5 / n)
    assert x[6, -1, 0] == pytest.approx((n - 0.5) / n * 10e-6 / ch.LA_REF)  # physical AFL depth
    assert np.all((x[7:] >= 0) & (x[7:] <= 1))


def test_ood_values_not_clipped():
    n = 8
    x = ch.pack(np.full((n, n), 0.012), np.full((n, n), 0.1), np.ones((n, n)), np.ones(n),
                dict(T=1173.0, x_in=0.8, J=5e3, la=10e-6, d_pore=1e-6, i_ref=1e9), la=10e-6)
    assert x[0].max() < 0.1 and x[7, 0, 0] > 1.0            # below / above the ID range, not clipped


def test_unconverged_label_source_excluded(synth_h5):
    kept, dropped = valid_indices(synth_h5, [0, 1, 3])
    assert kept == [0, 1] and dropped == [3]


def test_dataset_item_and_split(synth_h5):
    ds = load_split("train", res=64, data_dir=synth_h5.parent)
    assert len(ds) == 2 and ds.dropped == [3]
    item = ds[0]
    assert item["x"].shape == (13, 64, 64) and item["y"].shape == (3, 64, 64)
    assert item["phys"]["rib_frac"] == pytest.approx(0.5)
    assert item["phys"]["eps_tau"].shape == (64, 64)
    ds128 = D2Dataset(synth_h5, [0], res=128)
    assert ds128[0]["x"].shape == (13, 128, 128)


def test_target_stats(synth_h5):
    st = target_stats(load_split("train", res=64, data_dir=synth_h5.parent))
    assert st["mean"][0] == pytest.approx(0.7, abs=5e-3) and st["std"][2] == pytest.approx(0.1, rel=0.1)
