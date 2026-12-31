"""Synthetic dev + fresh world for fresh-profile main() smoke tests (minimal h5 files and prediction files).

Dev d2_id.h5 has 30 samples (train 0-19, val 20-24); the fresh set d2_id_fresh.h5 has 60 (cal 0-35, test 36-59),
so the fresh pool indices overlap the dev val indices numerically (different index spaces).
"""
import json

import h5py
import numpy as np

N_DEV, N_FRESH, N_OOD = 30, 60, 20
SPLITS = {"train": list(range(20)), "val": list(range(20, 25)), "cal": [25, 26], "test": [27, 28]}


def _h5(path, n, seed):
    rng = np.random.default_rng(seed)
    with h5py.File(path, "w") as f:
        def sp(lo, hi):                       # evenly spread values (balanced terciles), random order
            return rng.permutation(np.linspace(lo, hi, n))

        sc = {"rib_frac": sp(0.3, 0.7), "T": sp(1000, 1150), "x_in": sp(0.5, 0.9), "J": sp(2e3, 8e3),
              "la": sp(5e-6, 2e-5), "d_pore": sp(5e-7, 2e-6), "i_ref": 10 ** sp(8, 9)}
        for k, v in sc.items():
            f[f"scalars/{k}"] = v
        f["res64/inputs/sigma"] = 0.1 + 0.01 * rng.random((n, 64, 64))
        f["res64/inputs/eps_tau"] = sp(0.05, 0.2)[:, None, None] * np.exp(0.1 * rng.normal(size=(n, 64, 64)))
        f["done"] = np.ones(n, dtype=bool)
        f["res256/native/converged"] = np.ones(n, dtype=bool)


def _preds(root, run, key, idx, grid, rng):
    y = rng.normal(size=(len(idx), 3, grid, grid)).astype(np.float32)
    for s in range(5):
        d = root / run / f"seed_{s}"
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / f"pred_{key}.npz", index=np.asarray(idx), y=y,
                 pred=(y + 0.1 * rng.normal(size=y.shape)).astype(np.float32))


def build(tmp, runs=("heronet", "fno")):
    data, pred = tmp / "data", tmp / "pred"
    data.mkdir()
    _h5(data / "d2_id.h5", N_DEV, 0)
    _h5(data / "d2_id_fresh.h5", N_FRESH, 1)
    (data / "splits_id.json").write_text(json.dumps(SPLITS))
    rng = np.random.default_rng(5)
    cal, test = np.arange(0, 36), np.arange(36, 60)
    for run in runs:
        _preds(pred, run, "val", SPLITS["val"], 64, rng)
        _preds(pred, run, "id_fresh_cal", cal, 64, rng)
        _preds(pred, run, "id_fresh_test", test, 64, rng)
        _preds(pred, run, "id_fresh_cal_res128_cpu", cal, 128, rng)
        _preds(pred, run, "id_fresh_test_res128_cpu", test, 128, rng)
    oy = {s: rng.normal(size=(N_OOD, 3, 64, 64)).astype(np.float32) for s in ("ood_epstau", "ood_T", "ood_rib")}
    for run in runs:
        for s, y in oy.items():
            for sd in range(5):
                d = pred / run / f"seed_{sd}"
                np.savez(d / f"pred_{s}_fresh.npz", index=np.arange(N_OOD), y=y,
                         pred=(y + 0.1 * rng.normal(size=y.shape)).astype(np.float32))
    (pred / "heronet" / "seed_0" / "target_stats.json").write_text(json.dumps({"std": [0.1, 0.05, 0.5]}))
    return data, pred


def patch(monkeypatch, mod, data, pred):
    monkeypatch.setattr(mod, "PRED_ROOT", pred)
    if hasattr(mod, "DATA_DIR"):
        monkeypatch.setattr(mod, "DATA_DIR", data)
    monkeypatch.setattr(mod, "c_f", lambda root=None: np.array([0.1, 0.05, 0.5]))
