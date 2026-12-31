from types import SimpleNamespace

import h5py
import numpy as np

import scripts.d2_generate as g
from hero_no.d2.sampling import ID_RANGES, draw_sample


def test_generator_small_set(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "MAIN_RES", (64,))
    out = tmp_path / "g.h5"
    rep = g.generate("id", 3, out, workers=1)
    assert rep["done"] == 3 and rep["failed"] == []
    with h5py.File(out, "r") as f:
        assert f["done"][:].all()
        assert (f["scalars/rejected"][:] >= 0).all()
        assert (f["scalars/feas_xmin"][:] >= 0.05).all()
        assert f["res64/native/converged"][:].all()
        assert np.isnan(f["res256/native/eta_el"][0])
        seed = int(f["scalars/seed"][1])
        assert f["scalars/rib_frac"][1] == draw_sample(seed, ID_RANGES).rib_frac   # seed reproduces the sample
    assert not (tmp_path / "splits_id.json").exists()


def test_generator_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "MAIN_RES", (64,))
    out = tmp_path / "g.h5"
    g.generate("id", 2, out, workers=1)
    calls = []
    monkeypatch.setattr(g, "_one", lambda *a, **k: calls.append(a))
    rep = g.generate("id", 2, out, workers=1)
    assert calls == [] and rep["done"] == 2


def _fake512():
    z2, z1 = np.zeros((512, 512)), np.full(512, 0.5)
    return SimpleNamespace(x_s=z2, p_s=z2 + 101325.0, eta=np.zeros((2048, 512)), jt=np.zeros((2048, 512)),
                           x_int=z1, p_int=z1 * 0 + 101325.0, jt_face=z1, eta_el=0.1, res_norm=0.0,
                           converged=True, n_iter=3)


def test_stage512_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "MAIN_RES", (64,))
    out = tmp_path / "g.h5"
    g.generate("id", 2, out, workers=1)
    seeds = []
    monkeypatch.setattr(g, "_solve_ref", lambda seed: seeds.append(seed) or _fake512())
    rep = g.generate_512(out, n_ref=1, workers=1)
    assert rep["done512"] == 1 and len(seeds) == 1
    with h5py.File(out, "r") as f:
        assert seeds[0] == int(f["scalars/seed"][0])
        assert f["done512"][:].tolist() == [True, False]
        assert f["res512/native/eta_el"][0] == 0.1
    rep = g.generate_512(out, n_ref=1, workers=1)
    assert len(seeds) == 1 and rep["done512"] == 1
