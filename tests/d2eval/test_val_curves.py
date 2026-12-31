import json

import numpy as np
import pytest

from scripts.d2_val_curves import compute


def _write(root, run, seed, hist, best_epoch, n_params=10, epochs=None, n_train=100, batch=32):
    d = root / run / f"seed_{seed}"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({
        "epochs": epochs or len(hist), "n_train": n_train, "batch": batch, "n_parameters": n_params,
        "best_epoch": best_epoch, "best_val_nmse": float(min(hist)) if hist else 0.0, "val_history": hist}))


def _fake(root):
    h = {0: [3.0, 2.0, 1.0], 1: [5.0, 4.0, 3.0], 2: [4.0, 1.0, 2.0]}
    for s, v in h.items():
        _write(root, "fno", s, v, int(np.argmin(v)))
        _write(root, "fno__b18k", s, [x / 2 for x in v], int(np.argmin(v)), epochs=3, n_train=200)
    return h


def test_val_curves_mean_sd_and_ratio(tmp_path):
    h = _fake(tmp_path)
    out = compute(["fno", "fno__b18k"], root=tmp_path, seeds=lambda run: (0, 1, 2))
    r = out["runs"]["fno"]
    A = np.array(list(h.values()))
    assert r["seeds"] == [0, 1, 2] and r["epochs"] == 3
    assert r["mean"] == pytest.approx(A.mean(0))
    assert r["sd"] == pytest.approx(A.std(0, ddof=1))
    assert r["budget_updates"] == 3 * 4                      # ceil(100/32)=4
    assert out["runs"]["fno__b18k"]["budget_updates"] == 3 * 7
    assert r["best_val_nmse"]["mean"] == pytest.approx(A.min(1).mean())
    assert r["best_val_nmse"]["sd"] == pytest.approx(A.min(1).std(ddof=1))
    assert r["best_epoch"] == {"0": 2, "1": 2, "2": 1}
    assert out["ratio_b18k_vs_12k"]["fno"] == pytest.approx(0.5)
    json.dumps(out)


def test_single_seed_sd_null_and_prior_budget_zero(tmp_path):
    _write(tmp_path, "prior", 0, [0.7], -1, n_params=0, epochs=100)
    out = compute(["prior"], root=tmp_path, seeds=lambda run: (0,))
    r = out["runs"]["prior"]
    assert r["budget_updates"] == 0 and r["mean"] == [0.7] and r["sd"] is None
    assert r["best_val_nmse"]["sd"] is None and r["best_epoch"] == {"0": -1}


def test_length_mismatch_raises(tmp_path):
    _write(tmp_path, "fno", 0, [1.0, 2.0], 0)
    _write(tmp_path, "fno", 1, [1.0, 2.0, 3.0], 0)
    with pytest.raises(ValueError, match="val_history"):
        compute(["fno"], root=tmp_path, seeds=lambda run: (0, 1))


def test_missing_run_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope"):
        compute(["nope"], root=tmp_path, seeds=lambda run: (0,))
