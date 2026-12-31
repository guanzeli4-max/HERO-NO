"""D2 code-verification report (spec 4.2, 6.1): turns the unit-test setups into numbers.

Setups are replicated verbatim from tests/d2/test_fv.py (MMS), test_coupled_isobaric.py
(isobaric 1-D analytic), test_coupled.py (DGM ODE, linearised cosh AFL, conservation).
Writes outputs/d2/verification.{json,md}.   Run:  python scripts/d2_verification_report.py [--fast]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import sympy as sy

from hero_no.d2 import physics as ph
from hero_no.d2 import coupled as cp
from hero_no.d2 import coupled_isobaric as iso
from hero_no.d2.dgm1d import drop_dgm
from hero_no.d2.fv import build_operator, solve_linear
from hero_no.d2.grid import Grid
from hero_no.d2.sampling import draw_sample
from hero_no.d2.support_dgm import SupportGas

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "d2"
F2 = 2 * ph.F_FARADAY
TOL, MAX_ITER = 1e-10, 60          # defaults of solve_coupled (both modules)

# --- MMS (test_fv.py) -------------------------------------------------------------------------
xs, zs = sy.symbols("x z")
W, H = 1.0, 0.5
K_EXPR = 1 + 0.5 * sy.sin(sy.pi * zs / H) * sy.cos(2 * sy.pi * xs / W)
U_EXPR = sy.cos(sy.pi * xs / W) * (zs / H) ** 2 + 0.3 * zs / H
S_EXPR = sy.diff(K_EXPR * sy.diff(U_EXPR, xs), xs) + sy.diff(K_EXPR * sy.diff(U_EXPR, zs), zs)
k_f, u_f, s_f = (sy.lambdify((xs, zs), e, "numpy") for e in (K_EXPR, U_EXPR, S_EXPR))


def mms_err(n, neumann_first):
    dx, dz = W / n, H / n
    xc, zc = (np.arange(n) + 0.5) * dx, (np.arange(n) + 0.5) * dz
    X, Z = np.meshgrid(xc, zc)
    k = k_f(X, Z) * np.ones_like(X)
    w_first = np.zeros(n) if neumann_first else np.ones(n)
    op = build_operator(k, dx, dz, w_first=w_first, w_last=np.ones(n))
    flux = k_f(xc, 0.0) * 0.3 / H if neumann_first else None
    u = solve_linear(op, g_first=u_f(xc, 0.0), g_last=u_f(xc, H), source=s_f(X, Z), flux_first=flux)
    return float(np.max(np.abs(u - u_f(X, Z))))


def mms(grids):
    out = {}
    for nf in (False, True):
        e = [mms_err(n, nf) for n in grids]
        orders = [float(np.log2(e[i] / e[i + 1])) for i in range(len(e) - 1)]
        out["neumann_first" if nf else "dirichlet_first"] = {
            "n": list(grids), "max_err": e, "observed_orders": orders, "asymptotic_order": orders[-1]}
    return out


# --- uniform support, no rib -----------------------------------------------------------------
def _uniform_iso(n, K, J, x_in=0.9, sigma=0.1, istar=1e9, la=10e-6):
    g = Grid(n, la)
    bh, bw = ph.tafel_slopes(1073.0)
    return iso.Problem(grid=g, K=np.full((n, n), K), sigma=np.full((g.nza, n), sigma),
                       istar=np.full((g.nza, n), istar), chan=np.ones(n), x_in=x_in, J=J, b_h=bh, b_w=bw)


def _uniform(n, J, et=0.1, d=1e-6, x_in=0.9, sigma=0.1, istar=1e9, la=10e-6):
    g = Grid(n, la)
    bh, bw = ph.tafel_slopes(1073.0)
    gas = SupportGas(eps_tau=np.full((n, n), et), d_pore=d, T=1073.0, chan=np.ones(n),
                     x_in=x_in, dx=g.dx, dz=g.dzs)
    return cp.Problem(grid=g, gas=gas, sigma=np.full((g.nza, n), sigma), istar=np.full((g.nza, n), istar),
                      x_in=x_in, J=J, b_h=bh, b_w=bw)


def isobaric_analytic(grids):
    rows = []
    for n in grids:
        K, J = 1e-4, 5e3
        res = iso.solve_coupled(_uniform_iso(n, K, J))
        expected = 0.9 - (J / F2) * 0.5e-3 / K
        rows.append({"n": n, "converged": bool(res.converged),
                     "max_abs_err": float(np.max(np.abs(res.x_int - expected)))})
    return {"K": 1e-4, "J": 5e3, "rows": rows}


def dgm_ode(grids):
    rows = []
    J = 5e3
    drop, dp = drop_dgm(J / F2, 0.5e-3, 0.1, 1e-6, 1073.0, 0.9)
    for n in grids:
        res = cp.solve_coupled(_uniform(n, J))
        rd = np.abs((0.9 - res.x_int) - drop) / abs(drop)
        rp = np.abs((res.p_int - ph.P_ATM) - dp) / abs(dp)
        rows.append({"n": n, "converged": bool(res.converged),
                     "drop_rel_err_max": float(rd.max()), "dp_rel_err_max": float(rp.max())})
    return {"J": J, "drop_ref": float(drop), "dp_ref_Pa": float(dp), "rows": rows}


def cosh_afl(grids):
    rows = []
    J, sigma, istar, la = 1.0, 0.1, 1e9, 10e-6
    for n in grids:
        prob = _uniform(n, J, et=0.2, d=1.5e-6, x_in=0.5, sigma=sigma, istar=istar, la=la)
        res = cp.solve_coupled(prob)
        y, q = res.x_int.mean(), res.p_int.mean() / ph.P_ATM
        S0 = istar * q * (y / 0.5 - (1 - y) / 0.5)
        k = istar * q * (y / 0.5 / prob.b_h + (1 - y) / 0.5 / prob.b_w)
        lam = np.sqrt(sigma / k)
        exact = J * lam / sigma / np.tanh(la / lam) - S0 / k
        rows.append({"n": n, "converged": bool(res.converged), "eta_el": float(res.eta_el),
                     "eta_exact": float(exact), "rel_err": float(abs(res.eta_el - exact) / abs(exact))})
    return {"J": J, "rows": rows}


def conservation(n):
    out = []
    for seed, rib in [(1, None), (2, 0.3337)]:
        spec = draw_sample(seed) if rib is None else draw_sample(seed, rib_frac=rib, J=3e3)
        prob = cp.build_problem(spec, n)
        res = cp.solve_coupled(prob)
        target = prob.J * prob.grid.W / F2
        h2_in, h2o_out = cp.channel_inflow(prob, res)
        iprob = iso.build_problem(spec, n)
        ires = iso.solve_coupled(iprob)
        itarget = iprob.J * iprob.grid.W / F2
        out.append({
            "seed": seed, "rib_frac": rib, "n": n, "converged": bool(res.converged),
            "dgm_h2_inflow_rel_mismatch": float(abs(h2_in - target) / target),
            "dgm_h2o_outflow_rel_mismatch": float(abs(h2o_out - target) / target),
            "dgm_jt_mean_minus_1": float(abs(res.jt.mean() - 1.0)),
            "isobaric_converged": bool(ires.converged),
            "isobaric_inflow_rel_mismatch": float(abs(iso.channel_inflow(iprob, ires.x_s) - itarget) / itarget),
            "isobaric_jt_mean_minus_1": float(abs(ires.jt.mean() - 1.0))})
    return out


def _commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def report(fast=False):
    mms_grids = (16, 32, 64, 128) if fast else (16, 32, 64, 128, 256)
    return {
        "commit": _commit(), "fast": bool(fast),
        "solver_tolerances": {"newton_tol": TOL, "newton_max_iter": MAX_ITER,
                              "note": "defaults of solve_coupled in hero_no.d2.coupled and coupled_isobaric; MMS uses a direct sparse solve"},
        "mms": mms(mms_grids),
        "isobaric_analytic": isobaric_analytic((16, 32) if fast else (16, 32, 64)),
        "dgm_ode": dgm_ode((16, 32, 64) if fast else (32, 64, 128)),
        "cosh_afl": cosh_afl((16, 32) if fast else (16, 32, 64)),
        "conservation": conservation(32 if fast else 64),
    }


def to_md(r):
    L = ["# D2 code verification", "",
         f"Commit `{r['commit']}`; mode: {'fast' if r['fast'] else 'full'}. "
         f"Newton tol {r['solver_tolerances']['newton_tol']:g}, max_iter {r['solver_tolerances']['newton_max_iter']}.", "",
         "## 1. Method of manufactured solutions (variable-k Poisson FV operator)", "",
         "Verifies the second-order accuracy of the FV discretisation (Dirichlet and Neumann-first boundary variants). "
         "It does not verify the nonlinear coupling.", "",
         "| n | max err (Dirichlet) | order | max err (Neumann-first) | order |", "|---|---|---|---|---|"]
    a, b = r["mms"]["dirichlet_first"], r["mms"]["neumann_first"]
    for i, n in enumerate(a["n"]):
        oa = f"{a['observed_orders'][i-1]:.3f}" if i else "-"
        ob = f"{b['observed_orders'][i-1]:.3f}" if i else "-"
        L.append(f"| {n} | {a['max_err'][i]:.3e} | {oa} | {b['max_err'][i]:.3e} | {ob} |")
    L += ["", f"Asymptotic (finest-pair) order: Dirichlet {a['asymptotic_order']:.3f}, Neumann-first {b['asymptotic_order']:.3f}.", "",
          "## 2. Uniform support, no rib", "",
          "Verifies that the coupled solvers reproduce the 1-D analytic / ODE solution when the problem is x-uniform "
          "(interface-concentration, DGM pressure and species-flux closures). It does not test lateral (rib) coupling.", "",
          "Isobaric 1-D analytic (J = 5e3 A/m^2, K = 1e-4):", "", "| n | max abs err of x_int |", "|---|---|"]
    L += [f"| {x['n']} | {x['max_abs_err']:.3e} |" for x in r["isobaric_analytic"]["rows"]]
    L += ["", "Binary DGM ODE reference (`drop_dgm`), J = 5e3 A/m^2 (max over x):", "",
          "| n | rel err, concentration drop | rel err, pressure rise |", "|---|---|---|"]
    L += [f"| {x['n']} | {x['drop_rel_err_max']:.3e} | {x['dp_rel_err_max']:.3e} |" for x in r["dgm_ode"]["rows"]]
    L += ["", "## 3. Low-current AFL vs linearised cosh solution", "",
          "Verifies the active-functional-layer kinetics/ohmic solve against the closed-form linearised solution "
          "(with the support-depletion equilibrium shift -S0/k). It does not test the nonlinear Butler-Volmer regime.", "",
          "| n | eta_el | eta_exact | rel err |", "|---|---|---|---|"]
    L += [f"| {x['n']} | {x['eta_el']:.6e} | {x['eta_exact']:.6e} | {x['rel_err']:.3e} |" for x in r["cosh_afl"]["rows"]]
    L += ["", "## 4. Conservation", "",
          "Verifies that channel H2 inflow and H2O outflow equal J W/(2F) and that the mean normalised current is 1 "
          "(discrete global conservation); it does not verify local accuracy.", "",
          "| seed | rib | n | DGM H2 in | DGM H2O out | DGM abs(mean jt - 1) | isobaric in | isobaric abs(mean jt - 1) |",
          "|---|---|---|---|---|---|---|---|"]
    L += [f"| {x['seed']} | {x['rib_frac']} | {x['n']} | {x['dgm_h2_inflow_rel_mismatch']:.2e} | "
          f"{x['dgm_h2o_outflow_rel_mismatch']:.2e} | {x['dgm_jt_mean_minus_1']:.2e} | "
          f"{x['isobaric_inflow_rel_mismatch']:.2e} | {x['isobaric_jt_mean_minus_1']:.2e} |" for x in r["conservation"]]
    L += ["", "## Scope", "",
          "Verified here: operator order, 1-D limits, linearised AFL limit and global conservation. "
          "Not verified here: the full coupled nonlinear 2-D problem, which is cross-checked by grid convergence (GCI) "
          "and FEniCSx, see `outputs/d2/dataset_report.md` and `outputs/d2/fem_compare_diag.md`.", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args(argv)
    r = report(a.fast)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "verification.json").write_text(json.dumps(r, indent=2))
    (OUT / "verification.md").write_text(to_md(r), encoding="utf-8")
    print(to_md(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
