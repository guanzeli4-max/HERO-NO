import numpy as np

from scripts.d2_conformal import pool


def test_pool_is_cal_and_test_only(pred_root_full):
    ec, et, r, sig, yhat, idx = pool("heronet", pred_root_full)
    assert len(idx) == len(ec.index) + len(et.index)
    assert np.array_equal(idx, np.concatenate([ec.index, et.index]))
    assert r.shape == yhat.shape and sig.shape == r.shape


def test_pool_sigma_floor_and_residual(pred_root_full):
    ec, et, r, sig, yhat, idx = pool("heronet", pred_root_full)
    floor = 1e-3 * np.array([0.1, 0.05, 0.5])[None, :, None, None]
    assert (sig >= floor - 1e-15).all()
    np.testing.assert_allclose(r, np.abs(yhat - np.concatenate([ec.y, et.y])))
    assert pool("heronet", pred_root_full, seeds=(0,))[3] is None


def test_pool_overlapping_index_raises(pred_root_full):
    import pytest
    for s in range(3):
        p = pred_root_full / "heronet" / f"seed_{s}" / "pred_test.npz"
        d = dict(np.load(p))
        d["index"] = np.array([5, 6, 7, 8])
        np.savez(p, **d)
    with pytest.raises(ValueError, match="overlap"):
        pool("heronet", pred_root_full)


def _add_run(root, run, shift):
    """Copy heronet's labels and index to `run` with predictions shifted by `shift` (distinct residuals and sigma)."""
    rng = np.random.default_rng(7)
    for s in range(3):
        d = root / run / f"seed_{s}"
        d.mkdir(parents=True)
        for k in ("cal", "test"):
            src = np.load(root / "heronet" / f"seed_{s}" / f"pred_{k}.npz")
            np.savez(d / f"pred_{k}.npz", index=src["index"], y=src["y"],
                     pred=src["y"] + shift + 0.3 * rng.normal(size=src["y"].shape))


def test_load_pools_reference_is_heronet_regardless_of_order(pred_root_full):
    from scripts.d2_conformal import load_pools
    _add_run(pred_root_full, "fno", 0.5)
    ha, Ra = load_pools(["heronet", "fno"], pred_root_full, seeds=None)
    hb, Rb = load_pools(["fno", "heronet"], pred_root_full, seeds=None)
    _, _, r, sig, yhat, idx = pool("heronet", pred_root_full)
    _, _, r_fno, sig_fno, _, _ = pool("fno", pred_root_full)
    for h in (ha, hb):
        np.testing.assert_array_equal(h["sig"], sig)
        np.testing.assert_array_equal(h["yhat"], yhat)
        np.testing.assert_array_equal(h["r"], r)
        np.testing.assert_array_equal(h["index"], idx)
        assert h["n_cal"] == 6
        assert not np.allclose(h["sig"], sig_fno)
    for R in (Ra, Rb):
        np.testing.assert_array_equal(R["heronet"], r)
        np.testing.assert_array_equal(R["fno"], r_fno)


def test_load_pools_index_mismatch_raises(pred_root_full):
    import pytest
    from scripts.d2_conformal import load_pools
    _add_run(pred_root_full, "fno", 0.5)
    for s in range(3):
        p = pred_root_full / "fno" / f"seed_{s}" / "pred_test.npz"
        d = dict(np.load(p))
        d["index"] = np.array([6, 7, 8, 11])
        np.savez(p, **d)
    with pytest.raises(ValueError, match="differs from heronet"):
        load_pools(["fno", "heronet"], pred_root_full, seeds=None)


def test_pool_sigma_floor_is_reached(pred_root_full):
    for k in ("cal", "test"):
        ref = np.load(pred_root_full / "heronet" / "seed_0" / f"pred_{k}.npz")["pred"]
        for s in (1, 2):
            p = pred_root_full / "heronet" / f"seed_{s}" / f"pred_{k}.npz"
            d = dict(np.load(p))
            d["pred"][:, 0] = ref[:, 0]          # identical seeds on x_h2 -> std 0
            np.savez(p, **d)
    sig = pool("heronet", pred_root_full)[3]
    np.testing.assert_array_equal(sig[:, 0], 1e-3 * 0.1)
    assert (sig[:, 1:] > 1e-3 * np.array([0.05, 0.5])[None, :, None, None]).all()


def test_shift_table_uses_cpu_128_predictions():
    """Task 6c: the 128^2 shift rows read pred_test_res128_cpu.npz, never the GPU pred_test_res128.npz."""
    import scripts.d2_conformal as dc
    assert dc.SHIFT_SETS[-1] == "test_res128_cpu"
    assert "test_res128" not in dc.SHIFT_SETS
    assert set(dc.SHIFT_SETS[:-1]) == {"ood_epstau", "ood_T", "ood_rib"}


def test_block_mean_2x2():
    import numpy as np
    import scripts.d2_conformal as dc
    a = np.arange(2 * 3 * 4 * 4, dtype=float).reshape(2, 3, 4, 4)
    b = dc.block_mean(a)
    assert b.shape == (2, 3, 2, 2)
    assert b[1, 2, 0, 1] == a[1, 2, 0:2, 2:4].mean()
    assert dc.BLOCK64_KEY not in dc.SHIFT_SETS                 # extra rows only; the shift sets are unchanged


def test_fresh_pool_reads_fresh_keys(pred_root_full):
    from hero_no.d2eval.profiles import FRESH
    for s in range(3):
        d = pred_root_full / "heronet" / f"seed_{s}"
        for k, fk in (("cal", "id_fresh_cal"), ("test", "id_fresh_test")):
            src = dict(np.load(d / f"pred_{k}.npz"))
            src["index"] = src["index"] + 100
            np.savez(d / f"pred_{fk}.npz", **src)
    ec, et, r, sig, yhat, idx = pool("heronet", pred_root_full, keys=(FRESH.key("cal"), FRESH.key("test")))
    assert np.array_equal(idx, np.concatenate([np.arange(0, 6), np.arange(6, 10)]) + 100)
    assert len(ec.index) == 6 and len(et.index) == 4


def test_conformal_cli_defaults():
    from scripts.d2_conformal import parse_args
    a = parse_args([])
    assert (a.profile, a.runs, a.out) == ("dev", "r2", None)
    assert len(a.models) == 9 and "fno_res" in a.models and a.models[0] == "heronet"
    assert "fno_res" in a.shift_models
    a1 = parse_args(["--runs", "r1", "--profile", "fresh", "--out", "x"])
    assert len(a1.models) == 8 and "fno_res" not in a1.models and a1.shift_models == ("heronet", "fno")
    assert a1.profile_obj.name == "fresh" and a1.runs_map["fno"] == "fno" and a1.out == "x"
    assert parse_args(["--models", "heronet,fno"]).models == ["heronet", "fno"]


def test_load_pools_with_run_map(pred_root_full):
    from scripts.d2_conformal import load_pools
    _add_run(pred_root_full, "fno__b18k", 0.5)
    h, R = load_pools(["heronet", "fno"], pred_root_full, seeds=None, runs={"heronet": "heronet", "fno": "fno__b18k"})
    assert set(R) == {"heronet", "fno"} and R["fno"].shape == R["heronet"].shape
