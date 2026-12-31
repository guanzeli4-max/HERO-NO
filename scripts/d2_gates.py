"""Pre-generation gates on 16 prototypes (spec 4.7, revision R1): converged, G-MAG, GCI
(G-DGM is retired: the solver is now the DGM-coupled one). Also reports the isobaric-vs-DGM
2-D difference and the one-way splitting error. Writes outputs/d2/gates.{json,md}
and outputs/d2/prototypes/proto_XX.npz for the FEniCSx comparison.

Gate 1 (MMS + analytic) is the pytest suite: run tests/d2 first.
Gate 5 (FEniCSx) is scripts/d2_compare_fem.py.

Run:  python scripts/d2_gates.py
Exit status 1 if any gate fails."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from hero_no.d2 import physics as ph
from hero_no.d2.coupled import build_problem, qoi, solve_coupled, solve_one_way
from hero_no.d2 import coupled_isobaric as iso
from hero_no.d2.gci import gci_three
from hero_no.d2.prototypes import field_ratio, prototype_specs
from hero_no.d2.sampling import fine_inputs

OUT = Path(__file__).resolve().parents[1] / "outputs" / "d2"


def _rel_l2(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b - b.mean()), 1e-30))


def _js(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def main() -> int:
    (OUT / "prototypes").mkdir(parents=True, exist_ok=True)
    specs, notes = prototype_specs()
    rows, within = [], {"x_s": [], "eta": [], "jt": []}
    means = {"x_s": [], "eta": [], "jt": []}
    for k, (sp, note) in enumerate(zip(specs, notes)):
        fine = fine_inputs(sp)
        sols, times = {}, {}
        for n in (64, 128, 256):
            t0 = time.time()
            res = solve_coupled(build_problem(sp, n, fine=fine))
            times[n] = time.time() - t0
            if not res.converged:
                rows.append({"proto": k, "note": note, "failed_at": n})
                break
            sols[n] = res
        if len(sols) < 3:
            continue
        q = {n: qoi(sols[n]) for n in sols}
        gci = {name: gci_three(q[256][name], q[128][name], q[64][name]) for name in q[64]}
        r64 = sols[64]
        for f in within:
            arr = getattr(r64, f)
            within[f].append(float(arr.std()))
            means[f].append(float(arr.mean()))
        ri = iso.solve_coupled(iso.build_problem(sp, 64))
        iso_row = {
            "x_s_relL2": _rel_l2(ri.x_s, r64.x_s),
            "eta_el_rel": abs(ri.eta_el - r64.eta_el) / abs(r64.eta_el),
            "x_int_mean_diff": float(ri.x_int.mean() - r64.x_int.mean()),
            "dgm_dp_max_Pa": float(r64.p_int.max() - ph.P_ATM),
        }
        ow = solve_one_way(build_problem(sp, 64, fine=fine))
        rows.append({
            "proto": k, "note": note, "n_iter": {n: sols[n].n_iter for n in sols},
            "runtime_s": times,
            "qoi_256": q[256], "gci": gci, "isobaric_vs_dgm": iso_row,
            "split_error": {"x_s_relL2": _rel_l2(ow.x_s, r64.x_s), "eta_relL2": _rel_l2(ow.eta, r64.eta),
                            "eta_el_rel": abs(ow.eta_el - r64.eta_el) / abs(r64.eta_el)},
        })
        print(f"proto {k} done {times}", flush=True)
        p = build_problem(sp, 256, fine=fine)
        r = sols[256]
        np.savez_compressed(OUT / "prototypes" / f"proto_{k:02d}.npz",
                            eps_tau=p.gas.eps_tau, sigma=p.sigma, istar=p.istar, chan=p.gas.chan,
                            x_in=p.x_in, J=p.J, b_h=p.b_h, b_w=p.b_w, la=p.grid.la, rib_frac=sp.rib_frac,
                            d_pore=p.gas.d_pore, T=sp.T, m=p.grid.m, x_s=r.x_s, p_s=r.p_s,
                            x_int=r.x_int, p_int=r.p_int, eta=r.eta, eta_el=r.eta_el)

    ok_rows = [r for r in rows if "gci" in r]
    gates = {
        "all_converged": len(ok_rows) == len(specs),
        "G_MAG": {f: field_ratio(np.array(within[f]), np.array(means[f])) for f in within},
        "G_MAG_jt_median_within_std": float(np.median(within["jt"])),
        "G_GCI_max": max(max(g["gci_fine"] for g in r["gci"].values()) for r in ok_rows),
        "iso_vs_dgm": {key: {"median": float(np.median([r["isobaric_vs_dgm"][key] for r in ok_rows])),
                             "max": float(np.max(np.abs([r["isobaric_vs_dgm"][key] for r in ok_rows])))}
                       for key in ok_rows[0]["isobaric_vs_dgm"]} if ok_rows else {},
        "runtime_s": {str(n): {"median": float(np.median([r["runtime_s"][n] for r in ok_rows])),
                               "total": float(np.sum([r["runtime_s"][n] for r in ok_rows]))}
                      for n in (64, 128, 256)} if ok_rows else {},
    }
    gates["pass"] = {
        "converged": gates["all_converged"],
        "G_MAG": all(v >= 0.10 for v in gates["G_MAG"].values()) and gates["G_MAG_jt_median_within_std"] >= 0.10,
        "G_GCI": gates["G_GCI_max"] < 0.01,
    }
    (OUT / "gates.json").write_text(json.dumps({"gates": gates, "prototypes": rows}, indent=2, default=_js), encoding="utf-8")
    L = ["# D2 gate report (16 prototypes)\n", "| gate | value | pass |", "|---|---|---|",
         f"| all converged | {gates['all_converged']} | {gates['pass']['converged']} |"]
    for f, v in gates["G_MAG"].items():
        L.append(f"| G-MAG {f} | {v:.3f} | {v >= 0.10} |")
    L += [f"| G-MAG jt median within std | {gates['G_MAG_jt_median_within_std']:.3f} | |",
          f"| G-GCI max (fine) | {gates['G_GCI_max']:.2e} | {gates['pass']['G_GCI']} |",
          ""]
    for key, v in gates["iso_vs_dgm"].items():
        L.append(f"- isobaric vs DGM (64^2) {key}: median {v['median']:.3e}, max |.| {v['max']:.3e}")
    for n, v in gates["runtime_s"].items():
        L.append(f"- runtime {n}^2 DGM solve: median {v['median']:.1f} s, total {v['total']:.0f} s")
    L += ["", "Prototype notes:"] + [f"- {k}: {nt}" for k, nt in enumerate(notes)]
    (OUT / "gates.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0 if all(gates["pass"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
