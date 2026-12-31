import json

import numpy as np
import pytest


def _synth_res(N=200, n=4, seed=0):
    """i.i.d. (hence exchangeable) residuals with distinct per-field scales."""
    rng = np.random.default_rng(seed)
    return np.abs(rng.normal(size=(N, 3, n, n))) * np.array([0.1, 0.05, 0.5])[None, :, None, None]


C = np.array([0.1, 0.05, 0.5])


@pytest.mark.parametrize("alpha", [0.05, 0.10])
def test_fewshot_k50_reaches_target_on_exchangeable_scores(alpha):
    from scripts.d2_conformal_target import FIELDS, fewshot
    out = fewshot(_synth_res(), 50, alpha, C, K=50, seed=0)
    for s in (*FIELDS, "joint_max"):
        assert out[s]["cov_mean"] >= 1 - alpha - 0.02, (s, out[s]["cov_mean"])
        assert out[s]["n_inf"] == 0 and out[s]["n_rep"] == 50 and out[s]["n_test"] == 150


def test_fewshot_k10_alpha05_threshold_is_infinite_in_every_split():
    from scripts.d2_conformal_target import FIELDS, fewshot
    out = fewshot(_synth_res(), 10, 0.05, C, K=50, seed=0)
    for s in (*FIELDS, "joint_max"):
        assert out[s]["n_inf"] == 50                  # rank ceil(11 * 0.95) = 11 > 10
        assert out[s]["cov_mean"] == 1.0
        assert out[s]["hw_mean_finite"] is None
    out = fewshot(_synth_res(), 10, 0.10, C, K=50, seed=0)   # rank ceil(11 * 0.9) = 10 <= 10: finite
    assert all(out[s]["n_inf"] == 0 for s in (*FIELDS, "joint_max"))


def test_fewshot_splits_are_nested_in_k_and_disjoint():
    from scripts.d2_conformal_target import splits
    P10, P50 = splits(200, 10), splits(200, 50)
    np.testing.assert_array_equal(P10, P50)            # one permutation set per target set, shared over k
    for p in P10:
        assert len(np.unique(p)) == 200


def test_id_calibrated_uses_the_same_test_subsets():
    from scripts.d2_conformal_target import id_calibrated, splits
    r_t, r_id = _synth_res(seed=1), _synth_res(N=100, seed=2)
    P = splits(len(r_t), 20)
    a = id_calibrated(r_id, r_t, P, 20, 0.10, C)
    # brute force: one fixed threshold from r_id, coverage averaged over the test subsets P[:, 20:]
    q = np.sort(r_id[:, 0].reshape(100, -1).max(1))[int(np.ceil(101 * 0.9)) - 1]
    sup = r_t[:, 0].reshape(len(r_t), -1).max(1)
    cov = np.array([(sup[p[20:]] <= q).mean() for p in P])
    assert a["x_h2"]["cov_mean"] == pytest.approx(cov.mean())
    assert a["x_h2"]["hw"] == pytest.approx(q)


def test_predict_overwrite_guard(tmp_path):
    from scripts.d2_predict import guard_overwrite
    f = tmp_path / "pred_cal_res128.npz"
    guard_overwrite(f, force=False)                      # absent: fine
    f.write_bytes(b"dummy")
    with pytest.raises(FileExistsError):
        guard_overwrite(f, force=False)
    guard_overwrite(f, force=True)
    assert f.read_bytes() == b"dummy"                    # the guard never deletes


def test_predict_reproduces_training_time_predictions(synth_h5, tmp_path):
    from scripts.d2_predict import out_path, predict
    from scripts.d2_train import train
    root = tmp_path / "runs"
    train("fno", 0, root, data_dir=synth_h5.parent, epochs=2, batch=2, device="cpu")
    ref = np.load(root / "fno" / "seed_0" / "pred_test_res128.npz")
    p, y, idx = predict("fno", 0, "test", 128, device="cpu", root=root, data_dir=synth_h5.parent)
    np.testing.assert_allclose(p, ref["pred"], atol=1e-5)
    np.testing.assert_array_equal(y, ref["y"])
    np.testing.assert_array_equal(idx, ref["index"])
    assert out_path(root, "fno", 0, "cal", 128).name == "pred_cal_res128.npz"
    assert out_path(root, "fno", 0, "test", 128, "_cpu").name == "pred_test_res128_cpu.npz"


def test_predict_refuses_tagged_runs_without_model_kw(tmp_path):
    """A tagged run whose summary.json has no model_kw (pre-R2 ablation) cannot be rebuilt: ValueError."""
    from scripts.d2_predict import predict
    d = tmp_path / "heronet__noL1" / "seed_0"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"model": "heronet", "tag": "noL1", "seed": 0}))
    with pytest.raises(ValueError, match="model_kw"):
        predict("heronet__noL1", 0, "cal", 128, root=tmp_path)


def test_score_matrix_reproduces_fit_eval_supnorm_and_joint_max():
    from hero_no.d2eval.cp import fit_eval
    from scripts.d2_conformal_target import FIELDS, evaluate_scores, score_matrix
    r = _synth_res(N=120, seed=3)
    n_cal = 70
    P = np.arange(len(r))[None, :]                    # one split: first n_cal = cal
    for alpha in (0.05, 0.10):
        out = evaluate_scores(score_matrix(r, C), P, n_cal, alpha, C)
        for fi, f in enumerate(FIELDS):
            ref = fit_eval("supnorm", r[:n_cal, fi], r[n_cal:, fi], alpha)
            assert out[f]["cov_mean"] == pytest.approx(ref["cov"])
            assert out[f]["hw_mean_finite"] == pytest.approx(ref["hw"])
        ref = fit_eval("joint_max", r[:n_cal], r[n_cal:], alpha, c=C)
        assert out["joint_max"]["cov_mean"] == pytest.approx(ref["cov"])
        assert out["joint_max"]["hw_mean_finite"] == pytest.approx(ref["hw"])


def _fake_predict(arrays):
    return lambda *a, **k: arrays


def test_predict_verify_writes_nothing(tmp_path, monkeypatch):
    import scripts.d2_predict as dp
    rng = np.random.default_rng(0)
    arr = (rng.normal(size=(3, 3, 8, 8)).astype(np.float32), rng.normal(size=(3, 3, 8, 8)).astype(np.float32),
           np.array([4, 5, 6]))
    d = tmp_path / "fno" / "seed_0"
    d.mkdir(parents=True)
    np.savez(d / "pred_test_res128.npz", pred=arr[0], y=arr[1], index=arr[2])
    before = sorted((p.name, p.stat().st_mtime_ns) for p in d.iterdir())
    monkeypatch.setattr(dp, "predict", _fake_predict(arr))
    argv = ["--run", "fno", "--split", "test", "--res", "128", "--seeds", "0", "--root", str(tmp_path)]
    assert dp.main(argv + ["--verify"]) == 0
    assert dp.main(argv + ["--verify", "--suffix", "_cpu"]) == 0      # falls back to the unsuffixed file
    assert sorted((p.name, p.stat().st_mtime_ns) for p in d.iterdir()) == before
    mx = np.abs(arr[0]).max(axis=(0, 2, 3), keepdims=True)
    monkeypatch.setattr(dp, "predict", _fake_predict((arr[0] + 6e-4 * mx, arr[1], arr[2])))
    assert dp.main(argv + ["--verify"]) == 0                          # TF32-level relative difference passes
    monkeypatch.setattr(dp, "predict", _fake_predict((arr[0] + 1e-2 * mx, arr[1], arr[2])))
    assert dp.main(argv + ["--verify"]) == 1
    assert sorted((p.name, p.stat().st_mtime_ns) for p in d.iterdir()) == before


def test_predict_guard_fires_before_any_inference(tmp_path, monkeypatch):
    import scripts.d2_predict as dp

    def boom(*a, **k):
        raise AssertionError("inference must not start")
    monkeypatch.setattr(dp, "predict", boom)
    d = tmp_path / "fno" / "seed_1"
    d.mkdir(parents=True)
    (d / "pred_cal_res128.npz").write_bytes(b"dummy")                 # seed 1 exists, seed 0 does not
    with pytest.raises(FileExistsError):
        dp.main(["--run", "fno", "--split", "cal", "--res", "128", "--seeds", "0,1", "--root", str(tmp_path)])
    assert not (tmp_path / "fno" / "seed_0").exists()


def test_predict_res64_uses_plan2a_names(tmp_path):
    from scripts.d2_predict import out_path
    assert out_path(tmp_path, "fno", 0, "cal", 64).name == "pred_cal.npz"
    assert out_path(tmp_path, "fno", 0, "ood_T", 64).name == "pred_ood_T.npz"
    assert out_path(tmp_path, "fno", 0, "test", 64, "_cpu").name == "pred_test_cpu.npz"


def test_target_and_subgroup_model_lists_and_args():
    from scripts.d2_conformal import target_models
    assert target_models("r1") == ("heronet", "fno")
    assert target_models("r2") == ("heronet", "fno", "fno_res")
    from scripts.d2_conformal_target import LABEL
    assert LABEL["fno_res"] == "FNO-res"
    from scripts.d2_subgroups import LABEL as L2
    assert L2["fno_res"] == "FNO-res"
