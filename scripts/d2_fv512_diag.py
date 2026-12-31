"""Gate 5 diagnosis (Amendment B, B4): FV on the SAME piecewise-constant 256^2 coefficients refined to 512^2,
cell-averaged back to 256^2 and Richardson-extrapolated, compared with FEniCSx P2.
Run: python scripts/d2_fv512_diag.py 8 12 0  ->  outputs/d2/fv512_diag.json
     python scripts/d2_fv512_diag.py --prefix test 6  ->  outputs/d2/fv512_diag_test.json (spec from the stored seed)
     python scripts/d2_fv512_diag.py --order [--resolve proto:8,test:6]  ->  outputs/d2/fv512_order.json

The extrapolation in fv512_diag*.json, FV_ext = 2 FV_512 - FV_256, ASSUMES order p = 1 (the solver-internal GCI
order of the QoIs over 64/128/256^2 is ~1, gates.json). FE-referenced order (--order; FE P2 taken as the reference):
error-reduction factor per refinement = (FE vs FV256) / (FE vs FV512), implied order p = log2(factor). From the two
jsons (relL2/var of the 256^2 fields):

    case     field  factor  p
    proto_08 x_s    1.722   0.78     proto_08 eta  1.723  0.78
    proto_12 x_s    1.719   0.78     proto_12 eta  1.720  0.78
    proto_00 x_s    1.729   0.79     proto_00 eta  1.710  0.77
    test_06  x_s    1.720   0.78     test_06  eta  1.721  0.78

i.e. p_obs ~ 0.78 in every diagnosed case, not 1. The extrapolation with the observed order,
FV_ext,p = a512 + (a512 - a256) / (2^p - 1), needs the 512^2 fields; they are not stored by the diagnosis runs, so
--resolve re-solves the 512^2 problem (~3-6 min per case) and caches the cell-averaged 512^2 fields in
outputs/d2/prototypes/<prefix>_<k>_fv512.npz (git-ignored, like all prototype arrays); it is run for proto_08 and
test_06 only, and the other cases have the p = 1 value only. p is estimated against FE itself, so FE vs FV_ext,p
is not independent evidence of FE/FV agreement; it shows how much of the p = 1 residual is the order assumption.
Contrast with the MMS order 1.99 (outputs/d2/verification.md): MMS uses smooth coefficients and no switch between
the Dirichlet (channel) and Neumann (rib) top boundary; here the coefficients are piecewise-constant per cell and the
rib edge switches the boundary condition, a singular point that likely reduces the observed field-norm order (not
proven here).
"""
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hero_no.d2.coupled import build_problem, solve_coupled  # noqa: E402
from hero_no.d2.grid import cell_average  # noqa: E402
from hero_no.d2.prototypes import prototype_specs  # noqa: E402
from hero_no.d2.sampling import ID_RANGES, draw_sample, fine_inputs  # noqa: E402

D = ROOT / "outputs" / "d2" / "prototypes"
OUT = ROOT / "outputs" / "d2"
DIAG = {"proto": OUT / "fv512_diag.json", "test": OUT / "fv512_diag_test.json"}
FIELDS = ("x_s", "eta")


def rel_var(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b - b.mean()), 1e-30))


def up(a):
    return np.kron(a, np.ones((2, 2)))


def _spec(prefix, k):
    if prefix == "proto":
        return prototype_specs()[0][k]
    sel = json.loads((D / "test_selection.json").read_text(encoding="utf-8"))["samples"][k]
    assert sel["file"] == f"{prefix}_{k:02d}.npz"
    return draw_sample(int(sel["seed"]), ID_RANGES)


def solve512(prefix, k):
    """512^2 FV solve on the 256^2 coefficients split 2x2; returns (fv256 npz, fe npz, {field: a512 cell-averaged to
    256^2}, result, wall time). Caches the cell-averaged fields in <prefix>_<k>_fv512.npz."""
    sp = _spec(prefix, k)
    fv = np.load(D / f"{prefix}_{k:02d}.npz")
    fe = np.load(D / f"{prefix}_{k:02d}_fem.npz")
    p256 = build_problem(sp, 256, fine=fine_inputs(sp))
    assert np.allclose(p256.gas.eps_tau, fv["eps_tau"]) and np.allclose(p256.sigma, fv["sigma"])
    p512 = build_problem(sp, 512, fine=fine_inputs(sp))
    assert np.allclose(p512.gas.chan, np.repeat(p256.gas.chan, 2), atol=1e-12)
    p512 = replace(p512, gas=replace(p512.gas, eps_tau=up(p256.gas.eps_tau)), sigma=up(p256.sigma),
                   istar=up(p256.istar))
    t = time.perf_counter()
    r = solve_coupled(p512)
    dt = time.perf_counter() - t
    a512 = {"x_s": cell_average(r.x_s, 2), "eta": cell_average(r.eta, 2)}
    np.savez_compressed(D / f"{prefix}_{k:02d}_fv512.npz", converged=bool(r.converged), eta_el=float(r.eta_el),
                        **a512)
    return fv, fe, a512, r, dt


def main(protos, prefix="proto"):
    out = {}
    for k in protos:
        fv, fe, a512s, r, dt = solve512(prefix, k)
        row = {"converged": bool(r.converged), "t512_s": dt}
        for name in FIELDS:
            a256, a512 = fv[name], a512s[name]
            ext = 2 * a512 - a256
            row[name] = {"FE_vs_FV256": rel_var(fe[name], a256), "FE_vs_FV512": rel_var(fe[name], a512),
                         "FE_vs_FVext": rel_var(fe[name], ext), "FV256_vs_FV512": rel_var(a256, a512)}
        row["eta_el"] = {"FV256": float(fv["eta_el"]), "FV512": float(r.eta_el), "FE": float(fe["eta_el"])}
        out[k] = row
        print(k, json.dumps(row), flush=True)
    (DIAG[prefix] if prefix in DIAG else OUT / f"fv512_diag_{prefix}.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")


def fe_order(d):
    """FE-referenced reduction factor and implied order from one fv512_diag field entry."""
    f = d["FE_vs_FV256"] / d["FE_vs_FV512"]
    return {"factor": f, "p_obs": float(np.log2(f))}


def ext_p(a256, a512, p):
    """Richardson extrapolation for refinement ratio 2 and order p."""
    return a512 + (a512 - a256) / (2.0 ** p - 1.0)


def order_main(resolve=()):
    """FE-referenced order for every diagnosed case (from the two diag jsons); FV_ext,p for the cases in `resolve`
    (re-solved at 512^2 unless the cached cell-averaged fields exist) -> outputs/d2/fv512_order.json."""
    res = {}
    for prefix, path in DIAG.items():
        for k, row in json.loads(path.read_text(encoding="utf-8")).items():
            case = f"{prefix}_{int(k):02d}"
            res[case] = {fld: {**fe_order(row[fld]), "FE_vs_FV256": row[fld]["FE_vs_FV256"],
                               "FE_vs_FV512": row[fld]["FE_vs_FV512"],
                               "FE_vs_FVext_p1": row[fld]["FE_vs_FVext"]} for fld in FIELDS}
    for prefix, k in resolve:
        case = f"{prefix}_{k:02d}"
        cache = D / f"{case}_fv512.npz"
        fv, fe = np.load(D / f"{case}.npz"), np.load(D / f"{case}_fem.npz")
        if cache.exists():
            a512 = {fld: np.load(cache)[fld] for fld in FIELDS}
        else:
            _, _, a512, _, dt = solve512(prefix, k)
            print(f"{case}: 512^2 re-solved in {dt:.0f} s", flush=True)
        for fld in FIELDS:
            o = res[case][fld]
            chk = rel_var(fe[fld], a512[fld])            # must reproduce the stored diag value
            if not np.isclose(chk, o["FE_vs_FV512"], rtol=1e-6):
                raise ValueError(f"{case}/{fld}: re-solved FE vs FV512 {chk} != stored {o['FE_vs_FV512']}")
            o["FE_vs_FVext_p1_recomputed"] = rel_var(fe[fld], ext_p(fv[fld], a512[fld], 1.0))
            o["FE_vs_FVext_pobs"] = rel_var(fe[fld], ext_p(fv[fld], a512[fld], o["p_obs"]))
    meta = {"factor": "(FE vs FV256) / (FE vs FV512), relL2/var of the 256^2 fields (FV512 cell-averaged)",
            "p_obs": "log2(factor); FE P2 taken as the reference, so p_obs is an FE-referenced order",
            "FE_vs_FVext_p1": "stored diag value, FV_ext = 2 FV512 - FV256 (assumes p = 1)",
            "FE_vs_FVext_pobs": "FV_ext,p = a512 + (a512 - a256) / (2^p - 1) with p = p_obs of that case and field; "
                                "p is estimated against FE, so this is not independent evidence",
            "resolved_cases": [f"{p}_{k:02d}" for p, k in resolve]}
    (OUT / "fv512_order.json").write_text(json.dumps({"meta": meta, "cases": res}, indent=2), encoding="utf-8")
    for case, d in res.items():
        print(case, {f: {k: round(v, 5) for k, v in o.items()} for f, o in d.items()}, flush=True)
    return res


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--order"]:
        rs = []
        if args[1:2] == ["--resolve"]:
            rs = [(p, int(k)) for p, k in (x.split(":") for x in args[2].split(","))]
        order_main(rs)
        sys.exit(0)
    prefix = "proto"
    if args[:1] == ["--prefix"]:
        prefix, args = args[1], args[2:]
    main([int(a) for a in args] or [8, 12, 0], prefix)
