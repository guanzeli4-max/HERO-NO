"""D2 HDF5 dataset for operator learning (spec 4.6, 5.1-5.3). Opens the file per access (safe with
DataLoader workers); samples whose label source (256^2 solve) did not converge are dropped and counted."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from hero_no.d2nn import channels as ch

DATA_DIR = Path(__file__).resolve().parents[3].parent / "data" / "d2"
FRESH_FILE = "d2_id_fresh.h5"
FRESH_SPLITS = "splits_id_fresh.json"
SCAL_KEYS = ("rib_frac", "T", "x_in", "J", "la", "d_pore", "i_ref")


def valid_indices(h5_path, indices) -> tuple[list[int], list[int]]:
    with h5py.File(h5_path, "r") as f:
        done = f["done"][:]
        conv = f["res256/native/converged"][:]
    kept = [int(i) for i in indices if done[i] and conv[i]]
    dropped = [int(i) for i in indices if not (done[i] and conv[i])]
    return kept, dropped


class D2Dataset(Dataset):
    def __init__(self, h5_path, indices, res: int = 64, target: str = "labels"):
        self.h5_path = Path(h5_path)
        self.res = res
        self.indices, self.dropped = valid_indices(self.h5_path, indices)
        self.tgroup = "native" if res == 256 else target
        with h5py.File(self.h5_path, "r") as f:
            self.scal = {k: f[f"scalars/{k}"][:] for k in SCAL_KEYS}
            self.has_labels = f"res{res}/{self.tgroup}/x_s" in f

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, k: int) -> dict:
        i = self.indices[k]
        n = self.res
        with h5py.File(self.h5_path, "r") as f:
            g = f[f"res{n}/inputs"]
            et, sig, lam, chan = (g[name][i].astype(np.float64) for name in ("eps_tau", "sigma", "lam", "chan"))
            if self.has_labels:
                t = f[f"res{n}/{self.tgroup}"]
                y = np.stack([t["x_s"][i], t["eta"][i], t["jt"][i]]).astype(np.float32)
            else:
                y = np.full((3, n, n), np.nan, np.float32)
        s = {k_: float(v[i]) for k_, v in self.scal.items()}
        x = ch.pack(et, sig, lam, chan, s, la=s["la"])
        phys = {"eps_tau": torch.from_numpy(et).float(), "sigma": torch.from_numpy(sig).float(),
                "lam": torch.from_numpy(lam).float(), "index": i}
        phys.update({k_: torch.tensor(v, dtype=torch.float64) for k_, v in s.items()})
        return {"x": torch.from_numpy(x), "y": torch.from_numpy(y), "phys": phys}


def _splits(data_dir) -> dict:
    return json.loads((Path(data_dir) / "splits_id.json").read_text(encoding="utf-8"))


def load_split(split_key: str, res: int = 64, data_dir=DATA_DIR) -> D2Dataset:
    return D2Dataset(Path(data_dir) / "d2_id.h5", _splits(data_dir)[split_key], res=res)


def load_fresh_split(split_key: str, res: int = 64, data_dir=DATA_DIR) -> D2Dataset:
    splits = json.loads((Path(data_dir) / FRESH_SPLITS).read_text(encoding="utf-8"))
    return D2Dataset(Path(data_dir) / FRESH_FILE, splits[split_key], res=res)


def load_set(set_name: str, res: int = 64, data_dir=DATA_DIR) -> D2Dataset:
    p = Path(data_dir) / f"d2_{set_name}.h5"
    with h5py.File(p, "r") as f:
        n = f["done"].shape[0]
    return D2Dataset(p, list(range(n)), res=res)


def load_key(key: str, res: int = 64, data_dir=DATA_DIR) -> D2Dataset:
    if key in ("train", "val", "cal", "test"):
        return load_split(key, res, data_dir)
    if key in ("id_fresh_cal", "id_fresh_test"):
        return load_fresh_split(key.removeprefix("id_fresh_"), res, data_dir)
    if key.startswith("ood_"):
        return load_set(key, res, data_dir)
    raise KeyError(key)


def target_stats(ds: D2Dataset) -> dict:
    ys = np.stack([ds[k]["y"].numpy() for k in range(len(ds))]).astype(np.float64)   # (N, 3, n, n)
    return {"mean": ys.mean(axis=(0, 2, 3)).tolist(), "std": ys.std(axis=(0, 2, 3)).tolist(),
            "res": ds.res, "n": len(ds)}


def save_stats(st: dict, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(st, indent=2), encoding="utf-8")


def load_stats(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
