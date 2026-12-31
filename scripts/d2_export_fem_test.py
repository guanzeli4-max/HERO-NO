"""Export 16 test-split samples (selected by a pre-registered rule) with their 256^2 FV solutions as
outputs/d2/prototypes/test_XX.npz for the FEniCSx cross-check (Amendment B, Task B6).
Same npz keys/semantics as the prototypes written by scripts/d2_gates.py.

Selection: candidates = splits_id.json["test"] filtered to converged-at-256 samples;
numpy.random.default_rng(2026).choice(candidates, 16, replace=False), sorted. No hand-picking.
Every sample is reconstructed from its stored seed and asserted equal to the stored inputs/scalars
(rtol 1e-10 at the stored float32 precision) before solving; a mismatch raises.

Run:  python scripts/d2_export_fem_test.py"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from hero_no.d2.grid import cell_average  # noqa: E402
from hero_no.d2.sampling import ID_RANGES, draw_sample, evaluate_inputs, fine_inputs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data" / "d2"
OUT = ROOT / "outputs" / "d2" / "prototypes"
N_PICK, PICK_SEED, RES, M = 16, 2026, 256, 4
SCALAR_KEYS = ("T", "x_in", "J", "rib_frac", "la", "d_pore", "i_ref")
RULE = ("candidates = splits_id.json['test'] filtered by valid_indices(d2_id.h5) (converged at 256^2); "
        "numpy.random.default_rng(2026).choice(candidates, 16, replace=False); sorted")


def select_indices(candidates, k: int = N_PICK, seed: int = PICK_SEED) -> list[int]:
    cand = sorted({int(c) for c in candidates})
    if len(cand) < k:
        raise ValueError(f"only {len(cand)} candidates for k={k}")
    return sorted(int(i) for i in np.random.default_rng(seed).choice(cand, k, replace=False))


def check_reconstruction(spec, stored_inputs: dict, stored_scalars: dict, n: int = RES, fine=None,
                         rtol: float = 1e-10) -> dict:
    """Recompute inputs from `spec` and compare with the stored ones; raise ValueError on any mismatch.
    Inputs are stored as float32, so the recomputed arrays are rounded to float32 before comparing.
    stored_inputs: eps_tau, sigma, lam (n x n), chan (n). Returns max relative deviations."""
    _, inp = evaluate_inputs(spec, n, fine=fine if fine is not None else fine_inputs(spec))
    got = {"eps_tau": inp.eps_tau, "sigma": cell_average(inp.sigma, M, 1),
           "lam": cell_average(inp.lam, M, 1), "chan": inp.chan}
    dev = {}
    for k, a in got.items():
        b = np.asarray(stored_inputs[k], dtype=np.float64)
        a32 = np.asarray(a).astype(np.float32).astype(np.float64)
        dev[k] = float(np.abs(a - b).max() / max(float(np.abs(a).max()), 1e-300)) if a.shape == b.shape else np.inf
        if a.shape != b.shape or not np.allclose(a32, b, rtol=rtol, atol=0):
            raise ValueError(f"reconstruction mismatch in input {k!r}: max rel dev {dev[k]:.3e}")
    for k in SCALAR_KEYS:
        a, b = float(getattr(spec, k)), float(stored_scalars[k])
        dev[k] = abs(a - b) / max(abs(a), 1e-300)
        if not np.isclose(a, b, rtol=rtol, atol=0):
            raise ValueError(f"reconstruction mismatch in scalar {k!r}: spec {a!r} vs stored {b!r}")
    return dev


def main() -> int:
    import h5py
    from hero_no.d2.coupled import build_problem, solve_coupled
    from hero_no.d2nn.dataset import valid_indices

    h5 = DATA / "d2_id.h5"
    test = json.loads((DATA / "splits_id.json").read_text(encoding="utf-8"))["test"]
    cand, dropped = valid_indices(h5, test)
    chosen = select_indices(cand)
    print(f"{len(test)} test, {len(cand)} valid candidates ({len(dropped)} dropped); chosen {chosen}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, t_all = [], time.time()
    for j, i in enumerate(chosen):
        with h5py.File(h5, "r") as f:
            seed = int(f["scalars/seed"][i])
            stored_in = {k: f[f"res{RES}/inputs/{k}"][i] for k in ("eps_tau", "sigma", "lam", "chan")}
            stored_sc = {k: float(f[f"scalars/{k}"][i]) for k in SCALAR_KEYS}
            eta_el_stored = float(f[f"res{RES}/native/eta_el"][i])
        spec = draw_sample(seed, ID_RANGES)
        fine = fine_inputs(spec)
        dev = check_reconstruction(spec, stored_in, stored_sc, fine=fine)
        p = build_problem(spec, RES, fine=fine)
        t0 = time.time()
        r = solve_coupled(p)
        dt = time.time() - t0
        if not r.converged:
            raise RuntimeError(f"index {i}: FV solve did not converge at {RES}^2")
        rel_eta_el = abs(r.eta_el - eta_el_stored) / abs(eta_el_stored)
        if rel_eta_el > 1e-8:
            raise ValueError(f"index {i}: eta_el {r.eta_el!r} vs stored {eta_el_stored!r} (rel {rel_eta_el:.2e})")
        np.savez_compressed(OUT / f"test_{j:02d}.npz",
                            eps_tau=p.gas.eps_tau, sigma=p.sigma, istar=p.istar, chan=p.gas.chan,
                            x_in=p.x_in, J=p.J, b_h=p.b_h, b_w=p.b_w, la=p.grid.la, rib_frac=spec.rib_frac,
                            d_pore=p.gas.d_pore, T=spec.T, m=p.grid.m, x_s=r.x_s, p_s=r.p_s,
                            x_int=r.x_int, p_int=r.p_int, eta=r.eta, eta_el=r.eta_el)
        rows.append({"file": f"test_{j:02d}.npz", "dataset_index": i, "seed": seed,
                     "rib_frac": spec.rib_frac, "J": spec.J, "T": spec.T, "x_in": spec.x_in, "la": spec.la,
                     "fv_solve_s": dt, "converged": bool(r.converged), "eta_el": float(r.eta_el),
                     "eta_el_rel_vs_stored": rel_eta_el,
                     "max_input_rel_dev": max(dev[k] for k in ("eps_tau", "sigma", "lam", "chan"))})
        print(f"[{j + 1}/{len(chosen)}] idx {i} seed {seed} solve {dt:.0f}s eta_el rel {rel_eta_el:.1e}", flush=True)
    (OUT / "test_selection.json").write_text(json.dumps(
        {"rule": RULE, "rng_seed": PICK_SEED, "n_test": len(test), "n_candidates": len(cand),
         "chosen_indices": chosen, "total_wall_s": time.time() - t_all, "samples": rows}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
