"""Plan 2b: load Plan 2a prediction files, build seed ensembles, read per-sample inputs and native QoIs."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from hero_no.d2nn.dataset import DATA_DIR

ROOT = Path(__file__).resolve().parents[3]
PRED_ROOT = ROOT / "outputs" / "d2nn"
OUT_ROOT = ROOT / "outputs" / "d2eval"
FIELDS = ("x_h2", "eta", "jt")
SET_FILE = {"train": "d2_id", "cal": "d2_id", "test": "d2_id", "val": "d2_id", "test_res128": "d2_id",
            "test_res128_cpu": "d2_id", "cal_res128": "d2_id",
            "ood_epstau": "d2_ood_epstau", "ood_T": "d2_ood_T", "ood_rib": "d2_ood_rib",
            "id_fresh_cal": "d2_id_fresh", "id_fresh_test": "d2_id_fresh",
            "id_fresh_cal_res128_cpu": "d2_id_fresh", "id_fresh_test_res128_cpu": "d2_id_fresh",
            "ood_epstau_fresh": "d2_ood_epstau_fresh", "ood_T_fresh": "d2_ood_T_fresh",
            "ood_rib_fresh": "d2_ood_rib_fresh"}
SCAL = ("rib_frac", "T", "x_in", "J", "la", "d_pore", "i_ref")
QOIS = ("eta_el", "x_min", "x_int_mean", "jt_max", "dp_max")


@dataclass
class Ens:
    mean: np.ndarray
    std: np.ndarray | None
    y: np.ndarray
    index: np.ndarray
    seeds: tuple
    preds: np.ndarray


def load_ensemble(run: str, key: str, seeds=(0, 1, 2, 3, 4), root=PRED_ROOT) -> Ens:
    P, y0, i0 = [], None, None
    for s in seeds:
        p = Path(root) / run / f"seed_{s}" / f"pred_{key}.npz"
        if not p.exists():
            raise FileNotFoundError(p)
        d = np.load(p)
        if i0 is None:
            y0, i0 = d["y"].astype(np.float64), d["index"]
        elif not np.array_equal(d["index"], i0):
            raise ValueError(f"{run}/{key}: index differs between seeds")
        elif not np.array_equal(d["y"].astype(np.float64), y0):
            raise ValueError(f"{run}/{key}: labels differ between seeds")
        P.append(d["pred"].astype(np.float64))
    P = np.stack(P)
    if not np.isfinite(P).all():
        raise ValueError(f"{run}/{key}: non-finite predictions")
    return Ens(mean=P.mean(0), std=P.std(0, ddof=1) if len(seeds) > 1 else None, y=y0, index=i0,
               seeds=tuple(seeds), preds=P)


def c_f(root=PRED_ROOT) -> np.ndarray:
    st = json.loads((Path(root) / "heronet" / "seed_0" / "target_stats.json").read_text(encoding="utf-8"))
    return np.asarray(st["std"], dtype=np.float64)


def _h5(key, data_dir):
    return Path(data_dir) / f"{SET_FILE[key]}.h5"


def sample_inputs(key: str, index, res: int = 64, data_dir=DATA_DIR) -> dict:
    idx = np.asarray(index, dtype=np.int64)
    with h5py.File(_h5(key, data_dir), "r") as f:
        out = {k: f[f"scalars/{k}"][:][idx].astype(np.float64) for k in SCAL}
        out["sigma"] = f[f"res{res}/inputs/sigma"][:][idx].astype(np.float64)
        out["eps_tau_mean"] = f[f"res{res}/inputs/eps_tau"][:][idx].astype(np.float64).mean(axis=(1, 2))
    return out


def qoi_native(key: str, index, res: int = 256, data_dir=DATA_DIR) -> dict:
    idx = np.asarray(index, dtype=np.int64)
    with h5py.File(_h5(key, data_dir), "r") as f:
        return {q: f[f"res{res}/native/qoi/{q}"][:][idx].astype(np.float64) for q in QOIS}
