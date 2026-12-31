import json

import pytest

from scripts.d2_ablations import seed_table


def _summ(d, r2):
    d.mkdir(parents=True)
    m = {k: {f: {"r2": r2, "rel_l2_var": 0.1} for f in ("x_h2", "eta", "jt")} for k in ("test",)}
    (d / "summary.json").write_text(json.dumps({"metrics": m, "best_val_nmse": 0.01}))


def test_seed_table_mean_std(tmp_path):
    for s, r2 in ((0, 0.9), (1, 0.8)):
        _summ(tmp_path / "heronet__noL2" / f"seed_{s}", r2)
    t = seed_table("heronet__noL2", (0, 1), keys=("test",), root=tmp_path)
    assert abs(t["test"]["eta"]["r2"][0] - 0.85) < 1e-12 and t["test"]["eta"]["r2"][1] > 0


def test_seed_table_missing_seed_raises(tmp_path):
    _summ(tmp_path / "fno__n120" / "seed_0", 0.9)
    with pytest.raises(FileNotFoundError):
        seed_table("fno__n120", (0, 1), keys=("test",), root=tmp_path)


def _summ128(d, r2_gpu, r2_cpu=None):
    d.mkdir(parents=True)
    blk = lambda r2: {f: {"r2": r2, "rel_l2_var": 0.1} for f in ("x_h2", "eta", "jt")}  # noqa: E731
    (d / "summary.json").write_text(json.dumps({"metrics": {"test": blk(0.5), "test_res128": blk(r2_gpu)},
                                                "best_val_nmse": 0.01}))
    if r2_cpu is not None:
        (d / "metrics_res128_cpu.json").write_text(json.dumps(blk(r2_cpu)))


def test_seed_table_res128_reads_cpu_metrics(tmp_path):
    for s in (0, 1):
        _summ128(tmp_path / "heronet" / f"seed_{s}", 0.1, 0.9)
    t = seed_table("heronet", (0, 1), keys=("test_res128",), root=tmp_path)
    for f in ("x_h2", "eta", "jt"):
        assert abs(t["test_res128"][f]["r2"][0] - 0.9) < 1e-12 and t["test_res128"][f]["r2"][1] == 0.0


def test_seed_table_res128_missing_cpu_file_raises(tmp_path):
    _summ128(tmp_path / "heronet" / "seed_0", 0.1, 0.9)
    _summ128(tmp_path / "heronet" / "seed_1", 0.1)            # GPU block present, CPU file missing
    with pytest.raises(FileNotFoundError):
        seed_table("heronet", (0, 1), keys=("test_res128",), root=tmp_path)


def test_gate_and_k_missing_is_none_partial_raises():
    from scripts.d2_ablations import gate_stats, k_stats
    assert gate_stats([{}, {"gate": {}}], "r") is None and k_stats([{}, {}], "r") is None
    k = {"D_eff": 0.2, "sigma": 1.0, "i_star": 1.3}
    assert abs(k_stats([{"K_test_mean": k}, {"K_test_mean": k}], "r")["D_eff"][0] - 0.2) < 1e-12
    with pytest.raises(ValueError):
        k_stats([{"K_test_mean": k}, {}], "r")
    with pytest.raises(ValueError):
        gate_stats([{"gate": {"x_h2": 1, "eta": 1, "jt": 1}}, {"gate": {}}], "r")


def test_equal_steps_rule_raises():
    from scripts.d2_ablations import _check_steps
    ok = {"seed": 0, "n_train": 120, "epochs": 1200, "dropped_train": [], "batch": 8, "lr": 5e-4}
    ref = [{"seed": 0, "n_train": 960, "epochs": 150, "dropped_train": [], "batch": 8, "lr": 5e-4}]
    assert _check_steps("heronet", 120, [ok], "heronet__n120", ref) == 1200
    with pytest.raises(ValueError):
        _check_steps("fno", 120, [dict(ok, epochs=1200)], "fno__n120", ref)
    with pytest.raises(ValueError):                           # batch differs from the 960 run: steps not equal
        _check_steps("heronet", 120, [dict(ok, batch=16)], "heronet__n120", ref)
    with pytest.raises(ValueError):                           # lr differs from the 960 run
        _check_steps("heronet", 120, [dict(ok, lr=1e-3)], "heronet__n120", ref)


def test_misprior_ratio_none_when_reference_not_logged():
    from scripts.d2_ablations import misprior_k_ratios
    T = {"heronet__misprior": {"K_test_mean": {"D_eff": [0.2, 0.0]}, "K_D_by_seed": {"0": 0.2, "1": 0.2}},
         "heronet": {"K_test_mean": None, "K_D_by_seed": None},
         "heronet__misprior_noL2": {"K_test_mean": {"D_eff": [0.2, 0.0]}, "K_D_by_seed": {"0": 0.2, "1": 0.2}},
         "heronet__noL2": {"K_test_mean": {"D_eff": [0.8, 0.0]}, "K_D_by_seed": {"0": 0.8, "1": 0.8}}}
    r = {x["misprior"]: x["ratio_mean"] for x in misprior_k_ratios(T)}
    assert r["heronet__misprior"] is None and abs(r["heronet__misprior_noL2"] - 0.25) < 1e-12


def test_misprior_ratio_paired_se():
    import numpy as np
    from scripts.d2_ablations import KAPPA_D, misprior_k_ratios
    a = {"0": 0.20, "1": 0.21, "2": 0.19}
    b = {"0": 0.80, "1": 0.82, "2": 0.78}
    T = {"heronet__misprior_noL2": {"K_test_mean": {"D_eff": [0.2, 0.01]}, "K_D_by_seed": a},
         "heronet__noL2": {"K_test_mean": {"D_eff": [0.8, 0.02]}, "K_D_by_seed": b}}
    (r,) = misprior_k_ratios(T)
    rs = np.array([a[k] / b[k] for k in ("0", "1", "2")])
    assert r["seeds"] == [0, 1, 2] and r["n_pairs"] == 3
    assert np.allclose(r["ratio_by_seed"], rs)
    assert abs(r["ratio_mean"] - rs.mean()) < 1e-12
    assert abs(r["ratio_sd"] - rs.std(ddof=1)) < 1e-12
    assert abs(r["ratio_se"] - rs.std(ddof=1) / np.sqrt(3)) < 1e-12        # SE, not the seed s.d.
    assert abs(r["rel_dev_pct"] - 100 * (rs.mean() * KAPPA_D - 1)) < 1e-9
    assert abs(r["z_paired"] - (rs.mean() - 1 / KAPPA_D) / r["ratio_se"]) < 1e-9
    from scipy.stats import t as t_dist
    assert abs(r["p_t_two_sided"] - 2 * t_dist.sf(abs(r["z_paired"]), 2)) < 1e-12
    assert "target_within_2sd" not in r


def test_misprior_ratio_unpaired_seeds_raise():
    from scripts.d2_ablations import misprior_k_ratios
    T = {"heronet__misprior_noL2": {"K_test_mean": {"D_eff": [0.2, 0.0]}, "K_D_by_seed": {"0": 0.2, "1": 0.2}},
         "heronet__noL2": {"K_test_mean": {"D_eff": [0.8, 0.0]}, "K_D_by_seed": {"0": 0.8, "2": 0.8}}}
    with pytest.raises(ValueError, match="not paired"):
        misprior_k_ratios(T)


def test_summaries_seed_mismatch_raises(tmp_path):
    from scripts.d2_ablations import summaries
    d = tmp_path / "heronet__noL3" / "seed_1"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"seed": 0}))
    with pytest.raises(ValueError, match="directory seed"):
        summaries("heronet__noL3", (1,), tmp_path)
