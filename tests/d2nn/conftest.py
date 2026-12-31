import numpy as np
import pytest

from hero_no.d2.io import create_file
from hero_no.d2.io import SCALARS
import h5py


@pytest.fixture
def synth_h5(tmp_path):
    """4-sample D2 file with deterministic inputs/labels at 32/64/128 and a split file."""
    p = tmp_path / "d2_id.h5"
    create_file(p, 4, "id")
    rng = np.random.default_rng(0)
    with h5py.File(p, "r+") as f:
        for i in range(4):
            vals = dict(T=1073.0, x_in=0.8, J=5e3, rib_frac=32 / 64, la=10e-6, d_pore=1e-6, i_ref=1e9,
                        eps_tau_mean=0.1, sigma_mean=0.1, lam_mean=1.0, log_std=0.2, ell=1e-4,
                        slope_sigma=0.0, slope_lam=0.0)
            for s in SCALARS:
                f[f"scalars/{s}"][i] = vals[s]
            f["scalars/seed"][i] = i
            for n in (32, 64, 128, 256):
                f[f"res{n}/inputs/eps_tau"][i] = 0.1 * np.exp(0.1 * rng.normal(size=(n, n)))
                f[f"res{n}/inputs/sigma"][i] = 0.1
                f[f"res{n}/inputs/lam"][i] = 1.0
                f[f"res{n}/inputs/chan"][i] = (np.arange(n) >= n // 2).astype(float)
            for n in (64, 128):
                f[f"res{n}/labels/x_s"][i] = 0.7 + 0.01 * rng.normal(size=(n, n))
                f[f"res{n}/labels/eta"][i] = 0.2 + 0.01 * rng.normal(size=(n, n))
                f[f"res{n}/labels/jt"][i] = 1.0 + 0.1 * rng.normal(size=(n, n))
            for n in (64, 128, 256):
                f[f"res{n}/native/converged"][i] = True
        f["res256/native/converged"][3] = False          # sample 3: unreliable labels
        f["done"][:] = True
    (tmp_path / "splits_id.json").write_text('{"train": [0, 1, 3], "val": [2], "cal": [], "test": [2]}')
    return p


@pytest.fixture(autouse=True)
def _prior_cache_in_tmp(tmp_path_factory, monkeypatch):
    try:
        import hero_no.d2nn.prior as prior
    except ImportError:
        return
    monkeypatch.setattr(prior, "DATA_DIR", tmp_path_factory.getbasetemp() / "prior_cache")
