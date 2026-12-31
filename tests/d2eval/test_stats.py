import json

import numpy as np
import pytest

from hero_no.d2eval.stats import holm, median_ratio, paired, per_sample_rel_l2


def test_holm_monotone_and_capped():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == 0.03 and adj["c"] == 0.06 and adj["b"] == 0.06
    assert all(v <= 1 for v in holm({"x": 0.9, "y": 0.8}).values())


def test_paired_detects_shift():
    rng = np.random.default_rng(0)
    b = rng.lognormal(size=300)
    a = b * 0.8
    r = paired(a, b)
    assert r["p"] < 1e-6 and r["median_diff"] < 0 and r["ci95"][1] < 0 and r["win_rate"] == 1.0


def test_paired_null():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=300), rng.normal(size=300)
    assert paired(a, b)["p"] > 0.01


def test_paired_relative_effect():
    b = np.linspace(1.0, 2.0, 101)
    a = b - 0.15
    r = paired(a, b)
    assert r["median_diff"] == pytest.approx(-0.15)
    assert r["rel_vs_ref"] == pytest.approx(-0.15 / np.median(b))
    assert "rel_median_diff" not in r
    assert r["rank_biserial"] == -1.0 and r["hodges_lehmann"] == pytest.approx(-0.15)


def test_median_ratio():
    rng = np.random.default_rng(4)
    b = rng.lognormal(size=200)
    assert median_ratio(b * 0.8, b) == pytest.approx(-0.2)
    assert median_ratio(b * 3.0, b) == pytest.approx(2.0)
    a = b * np.where(np.arange(200) % 2 == 0, 0.5, 4.0)       # half the samples x0.5, half x4
    r = np.log(a / b)
    assert median_ratio(a, b) == pytest.approx(np.exp(np.median(r)) - 1)


def test_median_ratio_raises_on_zero_error():
    b = np.linspace(1.0, 2.0, 50)
    a = b.copy() * 0.9
    a[3] = 0.0
    with pytest.raises(ValueError, match="zero"):
        median_ratio(a, b)
    with pytest.raises(ValueError, match="zero"):
        median_ratio(b, a)


def test_paired_hl_bootstrap_ci():
    rng = np.random.default_rng(5)
    b = rng.lognormal(size=60)
    a = b + rng.normal(-0.3, 0.1, size=60)
    r = paired(a, b, n_boot=300, seed=0)
    d = a - b
    idx = np.random.default_rng(0).integers(0, 60, size=(300, 60))     # same resamples as the median CI
    iu = np.triu_indices(60)
    hls = [np.median((d[i][iu[0]] + d[i][iu[1]]) / 2) for i in idx]
    assert r["hl_ci95"] == pytest.approx([np.percentile(hls, 2.5), np.percentile(hls, 97.5)])
    assert r["hl_ci95"][0] <= r["hodges_lehmann"] <= r["hl_ci95"][1] < 0
    meds = np.median(d[idx], axis=1)
    assert r["ci95"] == pytest.approx([np.percentile(meds, 2.5), np.percentile(meds, 97.5)])


def test_paired_rank_biserial_and_hl():
    d = np.array([-3.0, -1.0, 2.0, 0.0])           # zero dropped (wilcox); ranks |d|: 1->1, 2->2, 3->3
    b = np.full(4, 10.0)
    r = paired(b + d, b)
    assert r["rank_biserial"] == pytest.approx((2 - 4) / 6)
    walsh = [(d[i] + d[j]) / 2 for i in range(4) for j in range(i, 4)]
    assert r["hodges_lehmann"] == pytest.approx(np.median(walsh))


def test_per_sample_rel_l2_matches_field_metrics():
    from hero_no.d2nn.metrics import field_metrics
    rng = np.random.default_rng(2)
    y = rng.normal(size=(7, 3, 6, 6)) + 3.0
    pred = y + 0.1 * rng.normal(size=y.shape)
    e = per_sample_rel_l2(pred, y)
    assert e.shape == (7, 3)
    fm = field_metrics(pred, y)
    for c, f in enumerate(("x_h2", "eta", "jt")):
        assert np.median(e[:, c]) == pytest.approx(fm[f]["rel_l2_var"], rel=1e-6)


# ---- script: family logic (sign convention, Holm within family) ----

def _fake_err(table):
    def err_fn(run, set_):
        return table[(run, set_)], np.arange(len(table[(run, set_)]))
    return err_fn


def test_family_sign_convention_and_holm_within_family():
    from scripts.d2_significance import family
    rng = np.random.default_rng(3)
    base = rng.lognormal(size=(200, 3))
    table = {("full", "test"): base * 0.9, ("var", "test"): base,          # full better
             ("full2", "test"): base * 1.2, ("var2", "test"): base}        # full2 worse
    fam = family([("full", "var"), ("full2", "var2")], ("test",), _fake_err(table))
    r = fam["results"]
    assert len(r) == 2 * 1 * 3
    for f in ("x_h2", "eta", "jt"):
        assert r[f"test|full|var|{f}"]["median_diff"] < 0
        assert r[f"test|full|var|{f}"]["win_rate"] == 1.0
        assert r[f"test|full2|var2|{f}"]["median_diff"] > 0
    adj = holm({k: v["p"] for k, v in r.items()})
    for k, v in r.items():
        assert v["p_holm"] == adj[k]
    # a separate family is corrected on its own: the same raw p gets a smaller m
    fam1 = family([("full", "var")], ("test",), _fake_err(table))
    k = "test|full|var|x_h2"
    assert fam1["results"][k]["p"] == r[k]["p"]
    assert fam1["results"][k]["p_holm"] == holm({kk: v["p"] for kk, v in fam1["results"].items()})[k]
    assert fam1["m"] == 3 and fam["m"] == 6


def test_family_raises_on_misaligned_index():
    from scripts.d2_significance import family

    def err_fn(run, set_):
        return np.ones((5, 3)), (np.arange(5) if run == "a" else np.arange(1, 6))
    with pytest.raises(ValueError, match="index"):
        family([("a", "b")], ("test",), err_fn)


def test_family_raises_on_nan():
    from scripts.d2_significance import family

    def err_fn(run, set_):
        e = np.ones((5, 3))
        if run == "b":
            e[0, 0] = np.nan
        return e, np.arange(5)
    with pytest.raises(ValueError, match="non-finite"):
        family([("a", "b")], ("test",), err_fn)


def test_check_finished_raises_without_summary(tmp_path):
    from scripts.d2_significance import check_finished
    for s in range(2):
        (tmp_path / "m__x" / f"seed_{s}").mkdir(parents=True)
    (tmp_path / "m__x" / "seed_0" / "summary.json").write_text(json.dumps({}))
    with pytest.raises(FileNotFoundError, match="summary.json"):
        check_finished("m__x", (0, 1), tmp_path)
    check_finished("m__x", (0,), tmp_path)


def test_tally_uses_rank_direction_and_holm():
    from scripts.d2_significance import tally
    fam = {"results": {
        "a": {"set": "test", "p_holm": 0.001, "rank_biserial": -0.4, "median_diff": -0.1},
        "b": {"set": "test", "p_holm": 0.001, "rank_biserial": 0.3, "median_diff": -0.01},   # rank says second
        "c": {"set": "test", "p_holm": 0.2, "rank_biserial": -0.9, "median_diff": -0.5},
        "d": {"set": "ood_T", "p_holm": 0.01, "rank_biserial": -0.2, "median_diff": -0.02}}}
    t = tally(fam)
    assert t["test"] == {"first_better": 1, "second_better": 1, "ns": 1}
    assert t["ood_T"] == {"first_better": 1, "second_better": 0, "ns": 0}


def test_missing_res128_cpu_lists_seeds(tmp_path):
    from scripts.d2_significance import missing_res128_cpu
    for s in range(5):
        (tmp_path / "heronet__x" / f"seed_{s}").mkdir(parents=True)
        if s != 3:
            np.savez(tmp_path / "heronet__x" / f"seed_{s}" / "pred_test_res128_cpu.npz", a=np.zeros(1))
    assert missing_res128_cpu(["heronet__x"], tmp_path) == ["heronet__x seed 3"]


def test_family_has_ratio_and_rel_vs_ref():
    from scripts.d2_significance import family
    rng = np.random.default_rng(6)
    base = rng.lognormal(size=(100, 3))
    table = {("f", "test"): base * 0.5, ("v", "test"): base}
    r = family([("f", "v")], ("test",), _fake_err(table), n_boot=200)["results"]["test|f|v|eta"]
    assert r["ratio"] == pytest.approx(-0.5)
    assert r["rel_vs_ref"] == pytest.approx(r["median_diff"] / np.median(base[:, 1]))
    table[("f", "test")] = table[("f", "test")].copy()
    table[("f", "test")][0, 0] = 0.0
    with pytest.raises(ValueError, match="zero"):
        family([("f", "v")], ("test",), _fake_err(table), n_boot=200)


def test_flag_rules():
    from scripts.d2_significance import flag
    v = {"p_holm": 0.01, "ci95": [-0.1, 0.01], "hl_ci95": [-0.1, -0.01]}
    assert flag(v) == "†"
    assert flag({**v, "hl_ci95": [-0.1, 0.02]}) == "‡"         # HL CI also covers 0: not a dagger
    assert flag({**v, "ci95": [-0.1, -0.01]}) == ""
    assert flag({**v, "p_holm": 0.2}) == ""


def test_p_display():
    from scripts.d2_significance import _p
    assert _p(3e-54) == "< 1e-10" and _p(1e-10) == "1.00e-10" and _p(2e-4) == "2.00e-04" and _p(0.032) == "0.032"
