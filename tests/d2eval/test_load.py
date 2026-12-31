import numpy as np
import pytest

from hero_no.d2eval.load import c_f, load_ensemble, qoi_native, sample_inputs


def test_ensemble_mean_std(pred_root):
    e = load_ensemble("heronet", "test", seeds=(0, 1, 2), root=pred_root)
    np.testing.assert_allclose(e.mean, e.y + 0.01, atol=1e-7)
    np.testing.assert_allclose(e.std, 0.01, atol=1e-7)
    assert e.preds.shape[0] == 3 and list(e.index) == [5, 7, 9]


def test_single_seed_has_no_std(pred_root):
    assert load_ensemble("prior", "test", seeds=(0,), root=pred_root).std is None


def test_ensemble_index_mismatch_raises(pred_root):
    p = pred_root / "heronet" / "seed_2" / "pred_test.npz"
    d = dict(np.load(p))
    d["index"] = np.array([5, 7, 11])
    np.savez(p, **d)
    with pytest.raises(ValueError, match="index"):
        load_ensemble("heronet", "test", seeds=(0, 1, 2), root=pred_root)


def test_missing_seed_raises(pred_root):
    with pytest.raises(FileNotFoundError):
        load_ensemble("heronet", "test", seeds=(0, 1, 2, 3), root=pred_root)


def test_c_f(pred_root):
    np.testing.assert_allclose(c_f(pred_root), [0.1, 0.05, 0.5])


def test_sample_inputs(synth_h5):
    d = sample_inputs("test", np.array([2]), data_dir=synth_h5.parent)
    np.testing.assert_allclose(d["J"], [5e3])
    assert d["sigma"].shape == (1, 64, 64) and d["eps_tau_mean"].shape == (1,)


def test_qoi_native_shapes(synth_h5):
    q = qoi_native("test", np.array([0, 2]), data_dir=synth_h5.parent)
    assert set(q) == {"eta_el", "x_min", "x_int_mean", "jt_max", "dp_max"}
    assert all(v.shape == (2,) for v in q.values())


def test_set_file_accepts_128_prediction_keys(synth_h5):
    """Task 6c fix: the 128^2 prediction keys map to the in-distribution file like test_res128."""
    from hero_no.d2eval.load import SET_FILE
    for k in ("test_res128_cpu", "cal_res128"):
        assert SET_FILE[k] == "d2_id"
    ref = sample_inputs("test", np.array([2]), res=128, data_dir=synth_h5.parent)
    for k in ("test_res128", "test_res128_cpu", "cal_res128"):
        d = sample_inputs(k, np.array([2]), res=128, data_dir=synth_h5.parent)
        np.testing.assert_array_equal(d["sigma"], ref["sigma"])
        assert d["sigma"].shape == (1, 128, 128)


def test_set_file_fresh_keys():
    from hero_no.d2eval.load import SET_FILE
    assert SET_FILE["id_fresh_test_res128_cpu"] == "d2_id_fresh" and SET_FILE["ood_epstau_fresh"] == "d2_ood_epstau_fresh"
