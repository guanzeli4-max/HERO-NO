import numpy as np

from hero_no.d2eval.qoi import conc_loss, delta90, eta_el


def test_eta_el_takes_electrolyte_row():
    eta = np.zeros((1, 4, 4))
    eta[0, 3] = 0.2
    assert eta_el(eta)[0] == 0.2


def test_conc_loss_zero_when_interface_equals_inlet():
    x = np.full((1, 4, 4), 0.8)
    assert abs(conc_loss(x, np.array([1073.0]), np.array([0.8]))[0]) < 1e-12


def test_conc_loss_positive_when_depleted():
    x = np.full((1, 4, 4), 0.7)
    assert conc_loss(x, np.array([1073.0]), np.array([0.8]))[0] > 0


def test_delta90_uniform_and_concentrated():
    n, la = 10, 10e-6
    uni = np.ones((1, n, n))
    assert abs(delta90(uni, np.array([la]))[0] - 9.0) < 1e-9          # 90% of a uniform profile -> 0.9 la = 9 um
    conc = np.zeros((1, n, n))
    conc[0, n - 1] = 1.0
    assert abs(delta90(conc, np.array([la]))[0] - 0.9) < 1e-9         # all current in the face cell: 0.9 of one 1-um row


def test_delta90_matches_searchsorted_on_monotone_profiles():
    rng = np.random.default_rng(0)
    jt = rng.uniform(0.1, 3.0, size=(20, 16, 16))
    la = rng.uniform(5e-6, 20e-6, size=20)
    p = jt.mean(2)[:, ::-1]
    C = np.cumsum(p, 1) / p.sum(1, keepdims=True)
    ref = np.empty(20)
    for i in range(20):
        m = int(np.searchsorted(C[i], 0.9))
        c0 = 0.0 if m == 0 else C[i, m - 1]
        ref[i] = (m + (0.9 - c0) / (C[i, m] - c0)) / 16 * la[i] * 1e6
    np.testing.assert_allclose(delta90(jt, la), ref, rtol=0, atol=1e-12)
    assert ((delta90(jt, la) > 0) & (delta90(jt, la) <= la * 1e6)).all()


def test_delta90_raises_on_nonpositive_total():
    import pytest
    with pytest.raises(ValueError):
        delta90(np.zeros((1, 4, 4)), np.array([1e-5]))


def test_qoi_funcs_channel_routing():
    from hero_no.d2eval.qoi import QOI_FUNCS
    f = np.zeros((2, 3, 4, 4))
    f[:, 0] = 0.6
    f[:, 0, 0, 1] = 0.4                       # interface row, one cell depleted
    f[:, 1, -1] = 0.3
    f[:, 2] = 1.0
    f[:, 2, -1, 2] = 5.0
    inp = {"T": np.array([1073.0, 1073.0]), "x_in": np.array([0.6, 0.6]), "la": np.array([1e-5, 1e-5])}
    np.testing.assert_allclose(QOI_FUNCS["eta_el"](f, inp), 0.3)
    np.testing.assert_allclose(QOI_FUNCS["x_min"](f, inp), 0.4)
    np.testing.assert_allclose(QOI_FUNCS["jt_max"](f, inp), 5.0)
    assert (QOI_FUNCS["conc_loss"](f, inp) > 0).all()
    assert (QOI_FUNCS["delta90"](f, inp) > 0).all()


def test_qoi_metrics_values():
    from scripts.d2_engineering import qoi_metrics
    lab = np.array([1.0, 2.0, 3.0, 4.0])
    pred = np.array([1.1, 1.8, 3.0, 4.4])
    m = qoi_metrics(pred, lab, mdape=True)
    assert abs(m["mae"] - 0.175) < 1e-12
    assert abs(m["mdape"] - np.median([0.1, 0.1, 0.0, 0.1])) < 1e-12
    assert abs(m["r2"] - (1 - 0.21 / 5.0)) < 1e-12
    assert qoi_metrics(pred, lab, mdape=False)["mdape"] is None


def test_qoi_metrics_raises_on_nan():
    import pytest
    from scripts.d2_engineering import qoi_metrics
    with pytest.raises(ValueError):
        qoi_metrics(np.array([np.nan, 1.0]), np.array([1.0, 1.0]), mdape=True)


def test_per_sample_rel_matches_field_metrics_median():
    from scripts.d2_engineering import per_sample_rel
    from hero_no.d2nn.metrics import field_metrics
    rng = np.random.default_rng(3)
    y = rng.normal(1.0, 0.3, size=(7, 3, 8, 8))
    pred = y + 0.05 * rng.normal(size=y.shape)
    rel, relv = per_sample_rel(pred, y)
    assert rel.shape == (7, 3) and relv.shape == (7, 3)
    fm = field_metrics(pred, y)
    for c, name in enumerate(("x_h2", "eta", "jt")):
        assert abs(np.median(rel[:, c]) - fm[name]["rel_l2"]) < 1e-12
        assert abs(np.median(relv[:, c]) - fm[name]["rel_l2_var"]) < 1e-12


def test_dist_stats():
    from scripts.d2_engineering import dist_stats
    s = dist_stats(np.arange(101, dtype=float))
    assert s == {"median": 50.0, "p25": 25.0, "p75": 75.0, "p95": 95.0, "max": 100.0, "n": 101}


def _write_native64(p, scale=1.01):
    import h5py
    with h5py.File(p, "r+") as f:
        for k in ("x_s", "eta", "jt"):
            f[f"res64/native/{k}"][:] = f[f"res64/labels/{k}"][:] * scale
        f["res64/native/converged"][:] = True


def test_discretization_context_on_synthetic_file(synth_h5):
    import h5py
    import pytest
    from scripts.d2_engineering import discretization
    _write_native64(synth_h5)
    d, lab = discretization(np.array([0, 2]), data_dir=synth_h5.parent)
    for f in ("x_h2", "eta", "jt"):
        assert abs(d[f]["rel_l2"]["median"] - 0.01) < 1e-6
        assert d[f]["rel_l2"]["n"] == 2
    assert lab.shape == (2, 3, 64, 64)
    with h5py.File(synth_h5, "r+") as f:
        f["res64/native/converged"][2] = False
    with pytest.raises(ValueError, match="unconverged"):
        discretization(np.array([0, 2]), data_dir=synth_h5.parent)


def _pred_root_from_h5(h5, root, runs=("heronet", "prior"), idx=(0, 1, 2)):
    import h5py
    idx = np.array(idx)
    with h5py.File(h5, "r") as f:
        y = np.stack([f[f"res64/labels/{k}"][:][idx] for k in ("x_s", "eta", "jt")], 1).astype(np.float32)
    for run in runs:
        for s in ((0,) if run == "prior" else range(5)):
            d = root / run / f"seed_{s}"
            d.mkdir(parents=True)
            np.savez(d / "pred_test.npz", index=idx, y=y, pred=y * (1.0 + 0.01 * (run == "prior")))
    return y


def test_engineering_on_synthetic_file(synth_h5, tmp_path):
    import h5py
    import pytest
    from scripts.d2_engineering import engineering
    with h5py.File(synth_h5, "r+") as f:
        for q in ("eta_el", "x_min", "jt_max"):
            f[f"res256/native/qoi/{q}"][:] = 0.5
    root = tmp_path / "pred"
    _pred_root_from_h5(synth_h5, root)
    r = engineering(models=("heronet", "prior"), root=root, data_dir=synth_h5.parent, sets=("test",))
    for q in ("eta_el", "conc_loss", "x_min", "jt_max", "delta90"):
        assert r["metrics"]["heronet"]["test"][q]["mae"] < 1e-6              # float32 round trip only
        assert r["metrics"]["prior"]["test"][q]["mae"] > 0
    assert r["metrics"]["heronet"]["test"]["conc_loss"]["mdape"] is None
    assert set(r["label_vs_native256"]["test"]) == {"eta_el", "x_min", "jt_max"}
    d = np.load(root / "prior" / "seed_0" / "pred_test.npz")
    np.savez(root / "prior" / "seed_0" / "pred_test.npz", index=d["index"], y=d["y"] + 1, pred=d["pred"])
    with pytest.raises(ValueError, match="labels differ"):
        engineering(models=("heronet", "prior"), root=root, data_dir=synth_h5.parent, sets=("test",))


def test_delta90_non_monotone_profile_takes_first_crossing():
    # rows: 0 = interface ... 3 = electrolyte face; face-first profile p = [0.5, 0.6, -0.3, 0.2] (negative deep row)
    jt = np.zeros((1, 4, 4))
    for row, v in zip((3, 2, 1, 0), (0.5, 0.6, -0.3, 0.2)):
        jt[0, row] = v
    # C = [0.5, 1.1, 0.8, 1.0]; first C >= 0.9 at m = 1 -> (1 + 0.4 / 0.6) / 4 * 12 um = 5 um
    assert abs(delta90(jt, np.array([12e-6]))[0] - 5.0) < 1e-9


def test_per_sample_raises_when_labels_differ_across_models(synth_h5, tmp_path):
    import pytest
    from scripts.d2_engineering import per_sample
    root = tmp_path / "pred"
    _pred_root_from_h5(synth_h5, root)
    out, arrays = per_sample(models=("heronet", "prior"), root=root)
    assert set(out) == {"heronet", "prior"} and arrays["index"].tolist() == [0, 1, 2]
    d = np.load(root / "prior" / "seed_0" / "pred_test.npz")
    np.savez(root / "prior" / "seed_0" / "pred_test.npz", index=d["index"], y=d["y"] + 1, pred=d["pred"])
    with pytest.raises(ValueError, match="labels differ"):
        per_sample(models=("heronet", "prior"), root=root)


def test_gap_statement_lists_models_by_mae():
    from scripts.d2_engineering import gap_statement
    gap = {"mae": 2.0, "median_rel_gap": 0.05, "p95_rel_gap": 0.2, "median_signed_gap": -1.0, "n": 10}
    txt = gap_statement("eta_el", gap, n_below=10, maes={"a": 1.0, "b": 3.0}, scale=1.0, unit="mV")
    assert "below the native value in 10/10 samples" in txt
    assert "larger than the MAE of a" in txt and "smaller than the MAE of b" in txt
    txt_all = gap_statement("jt_max", gap, n_below=7, maes={"a": 1.0}, scale=1.0, unit="-")
    assert "every model" in txt_all and "7/10" in txt_all
