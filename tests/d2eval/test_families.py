"""Round 2 Task 8: R2 significance families, W1 ablation rows, DE runs, model-config budget, engineering run map,
fno_res in the 128^2 recompute."""
import json

import numpy as np
import pytest
import torch

from hero_no.d2eval.load import FIELDS
from hero_no.d2eval.profiles import DEV, FRESH, RUNS


def _fam_size(pairs, sets):
    return len(pairs) * len(FIELDS) * len(sets)


def test_family_sizes():
    from scripts.d2_significance import ABL_SETS, FAMILIES, MAIN_SETS
    (m1, a1), (m2, a2) = FAMILIES["r1"], FAMILIES["r2"]
    assert (_fam_size(m1, MAIN_SETS), _fam_size(a1, ABL_SETS)) == (105, 132)
    assert (_fam_size(m2, MAIN_SETS), _fam_size(a2, ABL_SETS)) == (135, 180)
    assert m2 == tuple([("heronet", b) for b in ("prior", "mlp", "unet", "deeponet", "fno", "lno", "pinn", "fno_res")]
                       + [("fno_res", "fno")])
    assert a2[:len(a1)] == a1
    assert a2[len(a1):] == tuple(("heronet", f"heronet__{t}") for t in ("S1", "S2", "T1", "T2"))


def _write_run(root, run, off, seeds=range(5), keys=("test",), n=4, g=64):
    rng = np.random.default_rng(3)
    y = rng.normal(size=(n, 3, g, g))
    for s in seeds:
        d = root / run / f"seed_{s}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "summary.json").write_text(json.dumps({"seed": s}))
        for k in keys:
            np.savez(d / f"pred_{k}.npz", index=np.arange(n), y=y, pred=y + off * (1 + 0.1 * s))


def test_ablation_pairs_use_run_dirs(tmp_path):
    from scripts.d2_significance import make_err_fn, resolvers
    main_r, abl_r = resolvers("r2")
    assert main_r("fno") == "fno__b18k" and abl_r("fno") == "fno"
    assert main_r("fno_res") == "fno_res" and abl_r("heronet__S1") == "heronet__S1"
    m1, a1 = resolvers("r1")
    assert m1("fno") == "fno" and a1("fno") == "fno"
    _write_run(tmp_path, "fno", 0.1)
    _write_run(tmp_path, "fno__b18k", 0.5)
    e_main, _ = make_err_fn(tmp_path, main_r)("fno", "test")
    e_abl, _ = make_err_fn(tmp_path, abl_r)("fno", "test")
    assert (e_main > e_abl).all()                    # the main family read fno__b18k, the ablation family fno


def test_err_fn_fresh_profile_maps_keys(tmp_path):
    from scripts.d2_significance import make_err_fn
    _write_run(tmp_path, "fno", 0.1, keys=("test", "id_fresh_test", "ood_T_fresh"))
    _write_run(tmp_path, "fno", 0.4, keys=("id_fresh_test",))        # overwrite the fresh file only
    e_dev, _ = make_err_fn(tmp_path, None, DEV)("fno", "test")
    e_fr, _ = make_err_fn(tmp_path, None, FRESH)("fno", "test")
    e_ood, _ = make_err_fn(tmp_path, None, FRESH)("fno", "ood_T")
    assert (e_fr > e_dev).all() and e_ood.shape == e_dev.shape
    with pytest.raises(FileNotFoundError):                            # ood_epstau_fresh is not there
        make_err_fn(tmp_path, None, FRESH)("fno", "ood_epstau")


def test_significance_cli_defaults():
    from scripts.d2_significance import parse_args
    a = parse_args([])
    assert (a.profile, a.runs, a.out) == ("dev", "r2", None)
    b = parse_args(["--profile", "fresh", "--runs", "r1", "--out", "x"])
    assert b.profile_obj.name == "fresh" and str(b.out_dir) == "x"


def test_ablation_rows_and_de_runs():
    from scripts.d2_ablations import ABL_ROWS, ABL_ROWS_R2, BASE_EPOCHS, DE_RUNS
    assert ABL_ROWS_R2 == ABL_ROWS + ("prior__S1", "prior__S2", "prior__T1", "prior__T2",
                                      "heronet__S1", "heronet__S2", "heronet__T1", "heronet__T2")
    assert DE_RUNS["r1"]["fno"] == {120: "fno__n120", 240: "fno__n240", 480: "fno__n480", 960: "fno"}
    assert DE_RUNS["r2"]["heronet"] == {120: "heronet__n120", 240: "heronet__n240", 480: "heronet__n480",
                                        960: "heronet"}
    for m in ("fno", "unet"):
        assert DE_RUNS["r2"][m] == {120: f"{m}__b18k_n120", 240: f"{m}__b18k_n240", 480: f"{m}__b18k_n480",
                                    960: f"{m}__b18k"}
    assert BASE_EPOCHS["r2"] == {"heronet": 150, "fno": 150, "unet": 150}
    assert BASE_EPOCHS["r1"] == {"heronet": 150, "fno": 100, "unet": 100}


def _de_summ(root, run, n, epochs, seeds=range(5)):
    for s in seeds:
        d = root / run / f"seed_{s}"
        d.mkdir(parents=True)
        m = {"test": {f: {"r2": 0.9, "rel_l2_var": 0.1} for f in FIELDS}}
        (d / "summary.json").write_text(json.dumps({"seed": s, "n_train": n, "epochs": epochs, "lr": 1e-3, "batch": 8,
                                                    "dropped_train": [], "best_val_nmse": 0.01, "metrics": m}))


def test_data_efficiency_r2_reads_b18k_runs(tmp_path):
    from scripts.d2_ablations import DE_RUNS, N_FULL, data_efficiency
    for m in ("heronet", "fno", "unet"):
        for n, run in DE_RUNS["r2"][m].items():
            _de_summ(tmp_path, run, n, 150 * N_FULL // n)
    T = data_efficiency(tmp_path, "r2")
    assert T["fno"]["120"]["run"] == "fno__b18k_n120" and T["fno"]["960"]["run"] == "fno__b18k"
    assert T["heronet"]["480"]["run"] == "heronet__n480" and T["unet"]["240"]["epochs"] == 600
    with pytest.raises(FileNotFoundError):                 # r1 rows (12k fno) are not on disk here
        data_efficiency(tmp_path, "r1")


def test_check_steps_uses_run_map_base_epochs():
    from scripts.d2_ablations import _check_steps
    ref = [{"seed": 0, "n_train": 960, "epochs": 150, "dropped_train": [], "batch": 8, "lr": 1e-3}]
    ok = {"seed": 0, "n_train": 120, "epochs": 1200, "dropped_train": [], "batch": 8, "lr": 1e-3}
    assert _check_steps("fno", 120, [ok], "fno__b18k_n120", ref, "r2") == 1200
    with pytest.raises(ValueError):
        _check_steps("fno", 120, [ok], "fno__n120", ref, "r1")      # r1 base is 100: 960 x 100 != 120 x 1200


def _cfg_summ(root, run, epochs, seeds=range(5)):
    for s in seeds:
        d = root / run / f"seed_{s}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "summary.json").write_text(json.dumps({"epochs": epochs, "lr": 1e-3, "batch": 8, "n_train": 960,
                                                    "n_parameters": 7}))


def _cfg_root(root, bad=None):
    r1, r2 = RUNS["r1"], RUNS["r2"]
    for m in ("heronet", "fno", "deeponet", "unet", "lno", "mlp", "pinn", "fno_res"):
        e = 150 if m in ("heronet", "fno", "deeponet", "unet", "lno", "fno_res") else 100
        if bad == m:
            e = 100 if e == 150 else 150
        _cfg_summ(root, r2[m], e)
    for m in ("unet", "deeponet", "fno", "lno"):
        _cfg_summ(root, r1[m], 100)
    return root


def test_model_config_r2_steps(tmp_path):
    from scripts.d2_model_config import compute
    c = compute("r2", _cfg_root(tmp_path))
    steps = {m: v["train"]["optimizer_steps"] for m, v in c["models"].items()}
    assert steps == {"heronet": 18000, "fno": 18000, "deeponet": 18000, "unet": 18000, "lno": 18000,
                     "fno_res": 18000, "mlp": 12000, "pinn": 12000}
    assert c["models"]["fno"]["run"] == "fno__b18k" and c["models"]["fno_res"]["run"] == "fno_res"
    assert set(c["budget_12k"]) == {"unet", "deeponet", "fno", "lno"}
    assert all(v["train"]["optimizer_steps"] == 12000 and v["run"] == RUNS["r1"][m]
               for m, v in c["budget_12k"].items())
    assert c["budget_12k"]["fno"]["run"] == "fno"


@pytest.mark.parametrize("bad", ["heronet", "fno_res", "mlp", "unet"])
def test_model_config_r2_wrong_steps_raise(tmp_path, bad):
    from scripts.d2_model_config import compute
    with pytest.raises(ValueError, match="optimizer steps"):
        compute("r2", _cfg_root(tmp_path, bad))


def test_model_config_r1_has_no_r2_blocks(tmp_path):
    from scripts.d2_model_config import compute
    root = tmp_path
    for m, e in (("heronet", 150), ("fno", 100), ("deeponet", 100), ("unet", 100), ("lno", 100), ("mlp", 100),
                 ("pinn", 100)):
        _cfg_summ(root, m, e)
    c = compute("r1", root)
    assert set(c) == {"common", "models", "steps_ratio_heronet_vs_baselines"}
    assert c["steps_ratio_heronet_vs_baselines"] == 1.5 and "run" not in c["models"]["fno"]


def test_engineering_run_map(tmp_path):
    from scripts.d2_engineering import CTX_MODELS, per_sample
    _write_run(tmp_path, "heronet", 0.1, seeds=(0, 1, 2, 3, 4))
    _write_run(tmp_path, "fno__b18k", 0.3)
    out, arrays = per_sample(("heronet", "fno"), tmp_path, "test", runs={"heronet": "heronet", "fno": "fno__b18k"})
    assert set(out) == {"heronet", "fno"} and "fno__rel_l2" in arrays and "fno__b18k__rel_l2" not in arrays
    assert CTX_MODELS == ("heronet", "fno")
    assert out["fno"]["eta"]["rel_l2"]["median"] > out["heronet"]["eta"]["rel_l2"]["median"]


def test_recompute_builds_and_loads_fno_res(synth_h5, tmp_path):
    """fno_res: built from summary model/model_kw, target-stat buffers restored through load_state_dict."""
    import scripts.d2_recompute_res128 as rr
    from hero_no.d2nn.baselines import build
    assert "fno_res" in rr.FFT_MODELS
    kw = {"n_modes": [4, 4], "hidden_channels": 8, "n_layers": 1}
    m = build("fno_res", **kw)
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.01)
    m.set_target_stats([0.1, 0.2, 0.3], [1.5, 2.5, 3.5])
    d = tmp_path / "runs" / "fno_res" / "seed_0"
    d.mkdir(parents=True)
    torch.save({"model": {k: v for k, v in m.state_dict().items() if k != "_metadata"}}, d / "best.pt")
    (d / "summary.json").write_text(json.dumps({"model": "fno_res", "model_kw": kw, "seed": 0, "metrics": {}}))
    row = rr.recompute_seed(d, data_dir=synth_h5.parent, batch=2)
    assert row["status"] == "computed" and row["model"] == "fno_res"
    z = np.load(d / rr.PRED_NAME)
    assert z["pred"].shape[-1] == 128 and np.isfinite(z["pred"]).all()
    from scripts.d2_predict import infer, load_model
    twin = load_model("fno_res", kw, d / "best.pt", "cpu")
    assert torch.equal(twin.y_mean, torch.tensor([0.1, 0.2, 0.3])) and torch.equal(twin.y_std, torch.tensor([1.5, 2.5, 3.5]))
    p, _, _ = infer(twin, "test", 128, "cpu", synth_h5.parent, 2)
    np.testing.assert_allclose(z["pred"], p, atol=1e-6)


def test_significance_fresh_main_family_only(tmp_path, monkeypatch):
    import scripts.d2_significance as sg
    monkeypatch.setattr(sg, "RES", {"test_res128": 16})
    monkeypatch.setattr(sg, "N_BOOT", 50)
    orig = sg.family
    monkeypatch.setattr(sg, "family", lambda *a, **k: orig(*a, n_boot=50, **k))
    keys = ("id_fresh_test", "ood_epstau_fresh", "ood_T_fresh", "ood_rib_fresh")
    for i, run in enumerate(RUNS["r2"].values()):
        seeds = (0,) if run == "prior" else range(5)
        _write_run(tmp_path, run, 0.05 * (i + 1), seeds=seeds, keys=keys, n=12)
        _write_run(tmp_path, run, 0.05 * (i + 1), seeds=seeds, keys=("id_fresh_test_res128_cpu",), n=12, g=16)
    out = tmp_path / "out"
    sg.main(["--profile", "fresh", "--runs", "r2", "--out", str(out)], root=tmp_path)
    d = json.loads((out / "significance.json").read_text(encoding="utf-8"))
    assert d["profile"] == "fresh" and d["runs"]["fno"] == "fno__b18k" and d["main"]["m"] == 135
    assert "ablations" not in d and "seed_level_test_r2" not in d and "tally_ablations" not in d
    assert "test|fno_res|fno|eta" in d["main"]["results"] and "test|fno|eta" in d["main"]["results"]
    assert d["main"]["results"]["test|fno_res|fno|eta"]["first"] == "fno_res"
    md = (out / "significance.md").read_text(encoding="utf-8")
    assert "Family 2" not in md and "Seed-level" not in md and "m = 135" in md



def test_tally_separates_fno_res_vs_fno():
    from scripts.d2_significance import split_main, tally

    def v(first, second, rb, p):
        return {"set": "test", "first": first, "second": second, "rank_biserial": rb, "p_holm": p}
    fam = {"m": 4, "results": {
        "a": v("heronet", "fno", -0.5, 0.01), "b": v("heronet", "unet", 0.5, 0.01),
        "c": v("fno_res", "fno", -0.5, 0.01), "d": v("fno_res", "fno", 0.5, 0.5)}}
    hero, other = split_main(fam)
    assert tally(hero) == {"test": {"first_better": 1, "second_better": 1, "ns": 0}}
    assert tally(other) == {"test": {"first_better": 1, "second_better": 0, "ns": 1}}
    assert tally(fam)["test"]["first_better"] == 2            # the unsplit family would have mislabelled the pair


def test_significance_r2_tallies_split(tmp_path, monkeypatch):
    import scripts.d2_significance as sg
    monkeypatch.setattr(sg, "RES", {"test_res128": 16})
    orig = sg.family
    monkeypatch.setattr(sg, "family", lambda *a, **k: orig(*a, n_boot=50, **k))
    keys = ("id_fresh_test", "ood_epstau_fresh", "ood_T_fresh", "ood_rib_fresh")
    for i, run in enumerate(RUNS["r2"].values()):
        seeds = (0,) if run == "prior" else range(5)
        _write_run(tmp_path, run, 0.05 * (i + 1), seeds=seeds, keys=keys, n=12)
        _write_run(tmp_path, run, 0.05 * (i + 1), seeds=seeds, keys=("id_fresh_test_res128_cpu",), n=12, g=16)
    out = tmp_path / "out"
    sg.main(["--profile", "fresh", "--runs", "r2", "--out", str(out)], root=tmp_path)
    d = json.loads((out / "significance.json").read_text(encoding="utf-8"))
    assert d["main"]["m"] == 135
    n_hero = sum(sum(t.values()) for t in d["tally_main"].values())
    n_pair = sum(sum(t.values()) for t in d["tally_fno_res_vs_fno"].values())
    assert (n_hero, n_pair) == (120, 15)
    md = (out / "significance.md").read_text(encoding="utf-8")
    assert "### FNO-res vs FNO" in md and "FNO-res lower error" in md


def test_significance_r2_dev_main_passes_verbatim_dir_resolver_to_ablation_family(tmp_path, monkeypatch):
    import scripts.d2_significance as sg
    calls = []

    def fake_make(root, resolve=None, profile=DEV):
        calls.append((resolve, profile))
        return lambda label, set_: None

    fam_calls = []

    def fake_family(pairs, sets, err_fn, key=None, n_boot=50):
        fam_calls.append((tuple(pairs), tuple(sets)))
        return {"m": 0, "results": {}}
    monkeypatch.setattr(sg, "make_err_fn", fake_make)
    monkeypatch.setattr(sg, "family", fake_family)
    monkeypatch.setattr(sg, "seed_block", lambda runs, root=None: {})
    monkeypatch.setattr(sg, "missing_res128_cpu", lambda runs, root=None: [])
    sg.main(["--profile", "dev", "--runs", "r2", "--out", str(tmp_path)], root=tmp_path)
    assert len(calls) == 2
    (main_res, main_prof), (abl_res, abl_prof) = calls
    assert main_res("fno") == "fno__b18k" and abl_res("fno") == "fno" and abl_res("heronet__S1") == "heronet__S1"
    assert main_prof.name == abl_prof.name == "dev"
    assert fam_calls[0][0] == sg.MAIN_PAIRS_R2 and fam_calls[1][0] == sg.ABL_PAIRS_R2
    d = json.loads((tmp_path / "significance.json").read_text(encoding="utf-8"))
    assert d["test_res128_source"] == "pred_test_res128_cpu.npz" and d["profile"] == "dev"


def test_significance_fresh_provenance_names_fresh_file(tmp_path, monkeypatch):
    import scripts.d2_significance as sg
    monkeypatch.setattr(sg, "make_err_fn", lambda *a, **k: (lambda label, set_: None))
    monkeypatch.setattr(sg, "family", lambda *a, **k: {"m": 0, "results": {}})
    sg.main(["--profile", "fresh", "--runs", "r2", "--out", str(tmp_path)], root=tmp_path)
    d = json.loads((tmp_path / "significance.json").read_text(encoding="utf-8"))
    md = (tmp_path / "significance.md").read_text(encoding="utf-8")
    assert d["test_res128_source"] == "pred_id_fresh_test_res128_cpu.npz"
    assert "pred_id_fresh_test_res128_cpu.npz" in md and "(pred_test_res128_cpu.npz)" not in md


def _abl_fake_run(root, run, seeds, rng, n_cal=6, n_test=4):
    blk = lambda r2: {f: {"r2": r2, "rel_l2_var": 0.1} for f in FIELDS}  # noqa: E731
    sets = {"cal": np.arange(0, n_cal), "test": np.arange(n_cal, n_cal + n_test)}
    y = {k: rng.normal(size=(len(i), 3, 8, 8)) for k, i in sets.items()}
    for s in seeds:
        d = root / run / f"seed_{s}"
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps({
            "seed": s, "n_parameters": 5, "model_kw": {"l1": False} if run == "heronet__noL1" else None,
            "K_test_mean": ({"D_eff": 0.3, "sigma": 1.0, "i_star": 1.0}
                            if run.startswith("heronet__") and run != "heronet__noL1" else None),
            "metrics": {k: blk(0.9) for k in ("test", "ood_epstau", "ood_T", "ood_rib", "test_res128")}}))
        (d / "metrics_res128_cpu.json").write_text(json.dumps(blk(0.8)))
        for k, i in sets.items():
            np.savez(d / f"pred_{k}.npz", index=i, y=y[k], pred=y[k] + 0.1 * rng.normal(size=y[k].shape))


def test_ablation_table_r2_rows_prior_variants_single_seed(tmp_path):
    from scripts.d2_ablations import ABL_ROWS_R2, ablation_md, ablation_table, run_seeds
    rng = np.random.default_rng(0)
    for run in ABL_ROWS_R2:
        _abl_fake_run(tmp_path, run, run_seeds(run), rng)
    (tmp_path / "heronet" / "seed_0" / "target_stats.json").write_text(json.dumps({"std": [0.1, 0.05, 0.5]}))
    T = ablation_table(tmp_path, ABL_ROWS_R2)
    assert list(T) == list(ABL_ROWS_R2)
    for r in ("prior", "prior__misprior", "prior__S1", "prior__S2", "prior__T1", "prior__T2"):
        assert T[r]["seeds"] == [0], r
    for r in ("heronet", "heronet__S1", "heronet__T2", "fno", "fno__layoutb"):
        assert T[r]["seeds"] == [0, 1, 2, 3, 4], r
    md = ablation_md(T, "r2")
    assert "prior, prior__misprior, prior__S1, prior__S2, prior__T1, and prior__T2: 1 deterministic run" in md
    assert "(prior, prior__misprior, heronet__noL1, fno, fno__layoutb, prior__S1, prior__S2, prior__T1, prior__T2)" in md
    assert "12k-update runs" in md
    assert "12k-update runs" not in ablation_md(T, "r1")


def test_data_efficiency_md_seed_text():
    from scripts.d2_ablations import DE_SEEDS, data_efficiency_md
    assert DE_SEEDS == (0, 1, 2, 3, 4)
    assert "Seeds 0–4" in data_efficiency_md({}, "r2") and "Seeds 0–2" not in data_efficiency_md({}, "r2")
    assert "Seeds 0–2" in data_efficiency_md({}, "r1")


def test_recompute_builds_and_loads_tagged_heronet_with_prior_kw(synth_h5, tmp_path):
    """Tagged heronet runs (W1: heronet__S1) carry model_kw = {"prior_kw": {"d_profile": ...}}."""
    import scripts.d2_recompute_res128 as rr
    from hero_no.d2nn.baselines import build
    from scripts.d2_predict import load_model
    kw = {"prior_kw": {"d_profile": "S1"}}
    m = build("heronet", **kw)
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.01)
    d = tmp_path / "runs" / "heronet__S1" / "seed_0"
    d.mkdir(parents=True)
    torch.save({"model": {k: v for k, v in m.state_dict().items() if k != "_metadata"}}, d / "best.pt")
    (d / "summary.json").write_text(json.dumps({"model": "heronet", "model_kw": kw, "seed": 0, "metrics": {}}))
    twin = load_model("heronet", kw, d / "best.pt", "cpu")
    assert twin.prior.d_profile == "S1"
    row = rr.recompute_seed(d, data_dir=synth_h5.parent, batch=2)
    assert row["status"] == "computed" and row["tag"] is None
    z = np.load(d / rr.PRED_NAME)
    assert z["pred"].shape[-1] == 128 and np.isfinite(z["pred"]).all()
