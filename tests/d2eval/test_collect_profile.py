import json

import numpy as np
import pytest

from hero_no.d2eval.profiles import DEV, FRESH
from hero_no.d2nn.metrics import field_metrics


def _make_run(root, run, label, seeds, fresh=False):
    rng = np.random.default_rng(3)
    y = rng.normal(size=(4, 3, 8, 8))
    key = "id_fresh_test" if fresh else "test"
    for s in seeds:
        d = root / run / f"seed_{s}"
        d.mkdir(parents=True)
        p = y + 0.1 * (s + 1) * rng.normal(size=y.shape)
        np.savez(d / f"pred_{key}.npz", index=np.arange(4), y=y, pred=p)
        summ = {"model": label, "seed": s, "n_parameters": 10, "wall_s": 60.0,
                "metrics": {"test": field_metrics(p, y)}}
        (d / "summary.json").write_text(json.dumps(summ))


def test_collect_from_preds_matches_summary(tmp_path):
    from scripts.d2_collect import collect, collect_from_preds

    _make_run(tmp_path, "fno", "fno", (0, 1))
    runs = {"fno": "fno"}
    a = collect(tmp_path, runs, DEV, out=tmp_path / "o")["models"]["fno"]
    b = collect_from_preds(runs, DEV, tmp_path)["models"]["fno"]
    for f in ("x_h2", "eta", "jt"):
        for k, st in a["metrics"]["test"][f].items():
            assert b["metrics"]["test"][f][k]["mean"] == pytest.approx(st["mean"])
            assert b["metrics"]["test"][f][k]["std"] == pytest.approx(st["std"])
    assert b["n_seeds"] == 2 and b["seeds"] == [0, 1] and b["n_parameters"] == 10
    assert (tmp_path / "o" / "main_table.json").exists()


def _fresh_run(root, run, label, drop=None):
    rng = np.random.default_rng(4)
    y = rng.normal(size=(4, 3, 8, 8))
    for s in range(5):
        d = root / run / f"seed_{s}"
        d.mkdir(parents=True)
        for key, shift in (("id_fresh_test", 0.1), ("id_fresh_test_res128_cpu", 0.2), ("ood_T_fresh", 0.3),
                           ("ood_epstau_fresh", 0.3), ("ood_rib_fresh", 0.3)):
            if (s, key) != drop:
                np.savez(d / f"pred_{key}.npz", index=np.arange(4), y=y, pred=y + shift)
        np.savez(d / "pred_test.npz", index=np.arange(4), y=y, pred=y + 9.0)            # dev key: must be ignored
        np.savez(d / "pred_test_res128_cpu.npz", index=np.arange(4), y=y, pred=y + 9.0)
        (d / "summary.json").write_text(json.dumps({"model": label, "seed": s, "n_parameters": 7, "wall_s": 60.0,
                                                    "metrics": {}}))
    return y


def test_collect_name_runmap_and_fresh_keys(tmp_path):
    from scripts.d2_collect import collect

    _fresh_run(tmp_path, "fno__b18k", "fno")
    runs = {"fno": "fno__b18k"}
    r = collect(tmp_path, runs, FRESH, name="t", out=tmp_path / "o")
    assert r["profile"] == "fresh" and r["runs"] == runs
    m = r["models"]["fno"]
    assert set(m["metrics"]) == {"test", "test_res128", "ood_epstau", "ood_T", "ood_rib"}
    assert m["n_seeds"] == 5 and m["n_parameters"] == 7
    # entries are read from the fresh keys, not the dev ones (dev pred files are shifted by 9.0)
    assert m["metrics"]["test"]["eta"]["rmse"]["mean"] == pytest.approx(0.1)
    assert m["metrics"]["test_res128"]["eta"]["rmse"]["mean"] == pytest.approx(0.2)
    assert m["metrics"]["ood_T"]["eta"]["rmse"]["mean"] == pytest.approx(0.3)
    assert (tmp_path / "o" / "t.json").exists() and (tmp_path / "o" / "t.md").exists()
    # dev path: summary.json under the run directory, label must equal summary model
    r = collect(tmp_path, runs, DEV, out=tmp_path / "o2")
    assert r["models"]["fno"]["n_seeds"] == 5 and r["runs"] == runs


@pytest.mark.parametrize("missing", [(3, "id_fresh_test"), (2, "id_fresh_test_res128_cpu"), (4, "ood_rib_fresh")])
def test_fresh_collect_missing_file_raises(tmp_path, missing):
    from scripts.d2_collect import collect_from_preds

    _fresh_run(tmp_path, "fno", "fno", drop=missing)
    with pytest.raises(FileNotFoundError, match=f"seed {missing[0]}.*pred_{missing[1]}"):
        collect_from_preds({"fno": "fno"}, FRESH, tmp_path)
