"""HDF5 layout for the D2 dataset (spec 4.6; Amendment B, Task B2).

AFL fields (eta, jt) are solved on m*n rows and stored depth-averaged to n x n; the QoIs are
computed from the full solution and stored per resolution. Labels at 64/128 are cell averages of
the full 256^2 solution (AFL from all 4*256 rows). /done is written last (resume marker)."""
from __future__ import annotations

import datetime as _dt
import subprocess
from pathlib import Path

import h5py
import numpy as np

from hero_no.d2.coupled import qoi
from hero_no.d2.grid import cell_average, line_average
from hero_no.d2.sampling import RIB_GRID

SCALARS = ("T", "x_in", "J", "rib_frac", "la", "d_pore", "i_ref", "eps_tau_mean", "sigma_mean",
           "lam_mean", "log_std", "ell", "slope_sigma", "slope_lam")
IN_RES = (32, 64, 128, 256)
SOL_RES = (64, 128, 256, 512)
LABEL_RES = (64, 128)
LABEL_FROM = 256
FIELDS2D = ("x_s", "p_s", "eta", "jt")
FIELDS1D = ("x_int", "p_int", "jt_face")
QOIS = ("eta_el", "x_min", "x_int_mean", "jt_max", "dp_max")
SPEC_PATH = "docs/superpowers/specs/2026-10-10-d2-two-layer-anode-design.md"


def _commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       cwd=Path(__file__).resolve().parent).strip()
    except Exception:
        return "unknown"


def _f(f, name, shape, dtype="f4", fill=np.nan, **kw):
    f.create_dataset(name, shape, dtype, fillvalue=fill, **kw)


def create_file(path, n_samples: int, name: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    N = n_samples
    with h5py.File(path, "w") as f:
        f.attrs.update(name=name, git_commit=_commit(), created=_dt.datetime.now().isoformat(),
                       spec_path=SPEC_PATH, rib_grid=RIB_GRID)
        for s in SCALARS:
            _f(f, f"scalars/{s}", (N,), "f8")
        _f(f, "scalars/seed", (N,), "i8", -1)
        _f(f, "scalars/rejected", (N,), "i4", -1)
        _f(f, "scalars/feas_xmin", (N,), "f8")
        for n in IN_RES:
            for k in ("eps_tau", "sigma", "lam"):
                _f(f, f"res{n}/inputs/{k}", (N, n, n), chunks=(1, n, n), compression="gzip")
            _f(f, f"res{n}/inputs/chan", (N, n))
        for n in SOL_RES:
            groups = ("native", "labels") if n in LABEL_RES else ("native",)
            for g in groups:
                for k in FIELDS2D:
                    _f(f, f"res{n}/{g}/{k}", (N, n, n), chunks=(1, n, n), compression="gzip")
                for k in FIELDS1D:
                    _f(f, f"res{n}/{g}/{k}", (N, n))
                _f(f, f"res{n}/{g}/eta_el", (N,), "f8")
            _f(f, f"res{n}/native/res_norm", (N,), "f8")
            _f(f, f"res{n}/native/converged", (N,), "?", False)
            _f(f, f"res{n}/native/n_iter", (N,), "i4", -1)
            for q in QOIS:
                _f(f, f"res{n}/native/qoi/{q}", (N,), "f8")
        _f(f, "done", (N,), "?", False)
        _f(f, "done512", (N,), "?", False)


def native_arrays(res, m: int) -> dict:
    """Stored native arrays of one solve: AFL fields depth-averaged from m*n to n rows."""
    out = {"x_s": res.x_s, "p_s": res.p_s, "eta": cell_average(res.eta, m, 1), "jt": cell_average(res.jt, m, 1),
           "x_int": res.x_int, "p_int": res.p_int, "jt_face": res.jt_face, "eta_el": res.eta_el}
    out["qoi"] = qoi(res)
    return out


def labels_from_fine(res_fine, n: int) -> dict:
    """Cell averages of the full fine solution onto n x n (AFL from all its m*n_fine rows)."""
    nf = res_fine.x_s.shape[1]
    fx = nf // n
    fz_afl = res_fine.eta.shape[0] // n
    out = {"x_s": cell_average(res_fine.x_s, fx), "p_s": cell_average(res_fine.p_s, fx),
           "eta": cell_average(res_fine.eta, fz_afl, fx), "jt": cell_average(res_fine.jt, fz_afl, fx)}
    out.update({k: line_average(getattr(res_fine, k), fx) for k in FIELDS1D})
    out["eta_el"] = res_fine.eta_el
    return out


def _write_native(f, n, idx, res, m):
    a = native_arrays(res, m)
    for k in FIELDS2D + FIELDS1D + ("eta_el",):
        f[f"res{n}/native/{k}"][idx] = a[k]
    for q in QOIS:
        f[f"res{n}/native/qoi/{q}"][idx] = a["qoi"][q]
    f[f"res{n}/native/res_norm"][idx] = res.res_norm
    f[f"res{n}/native/converged"][idx] = res.converged
    f[f"res{n}/native/n_iter"][idx] = res.n_iter


def write_sample(path, idx: int, spec, inputs_by_res: dict, native: dict, rejected: int, feas_xmin: float,
                 m: int = 4, label_from: int = LABEL_FROM) -> None:
    with h5py.File(path, "r+") as f:
        for s in SCALARS:
            f[f"scalars/{s}"][idx] = getattr(spec, s)
        f["scalars/seed"][idx] = spec.seed
        f["scalars/rejected"][idx] = rejected
        f["scalars/feas_xmin"][idx] = feas_xmin
        for n, inp in inputs_by_res.items():
            f[f"res{n}/inputs/eps_tau"][idx] = inp.eps_tau
            f[f"res{n}/inputs/sigma"][idx] = cell_average(inp.sigma, m, 1)
            f[f"res{n}/inputs/lam"][idx] = cell_average(inp.lam, m, 1)
            f[f"res{n}/inputs/chan"][idx] = inp.chan
        for n, r in native.items():
            _write_native(f, n, idx, r, m)
        for n in LABEL_RES:
            if n < label_from:
                for k, v in labels_from_fine(native[label_from], n).items():
                    f[f"res{n}/labels/{k}"][idx] = v
        f["done"][idx] = True
        f.flush()


def write_512(path, idx: int, res512, m: int = 4) -> None:
    if res512.x_s.shape != (512, 512):
        raise ValueError(f"expected a 512^2 solution, got {res512.x_s.shape}")
    with h5py.File(path, "r+") as f:
        _write_native(f, 512, idx, res512, m)
        f["done512"][idx] = True
        f.flush()


def done_mask(path) -> np.ndarray:
    with h5py.File(path, "r") as f:
        return f["done"][:]


def done512_mask(path) -> np.ndarray:
    with h5py.File(path, "r") as f:
        return f["done512"][:]
