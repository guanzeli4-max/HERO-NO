"""Experimental check of the D2 gas-transport law (spec 4.5; Amendment B, Task B1).

The law is the binary dusty-gas model of the dataset (support_dgm / dgm1d), in its 1-D form.

Primary: Jiang & Virkar, J. Electrochem. Soc. 150 (2003) A942, Table II (binary H2-H2O, 800 C):
  p_H2 = 0.2 / 0.34 / 0.5 atm -> limiting current i_as = 1.3 / 2.1 / 3.25 A cm^-2; support 1.1 mm,
  porosity 0.54, mean pore radius 0.5 um, area 1.1 cm^2, 140 mL/min. Bulk depletion by their CSTR
  balance (Eq. 26). eps/tau is fitted on 0.34 atm only; 0.2 and 0.5 atm are predictions.
Secondary: Fu et al., J. Electrochem. Soc. 162 (2015) F613: anode ~1.5 mm, porosity 0.46, mean pore
  radius 0.98 um (mercury porosimetry), tau = 2.30 (their DGM fit at OCV), 800 C; anode diffusion
  resistance R_b at p_H2 ~ 0.983 atm digitized from Fig. 7 (the text gives no number): 0.245 +/- 0.01
  Ohm cm^2. Consistency check only (their tau is itself a DGM fit)."""
from __future__ import annotations

import json
import math
from pathlib import Path

from scipy.optimize import brentq

from hero_no.d2 import physics as ph
from hero_no.d2.dgm1d import drop_dgm

OUT = Path(__file__).resolve().parents[1] / "outputs" / "d2"
F2 = 2.0 * ph.F_FARADAY
JV = dict(L=1.1e-3, d_pore=1.0e-6, T=1073.0, A=1.1e-4, mT=140e-6 / 60.0 / 0.022414)
JV_DATA = {0.2: 1.3e4, 0.34: 2.1e4, 0.5: 3.25e4}          # p_H2 [atm] -> i_as [A m^-2]
FU = dict(L=1.5e-3, d_pore=1.96e-6, T=1073.0, eps=0.46, tau=2.30, x_h=0.983, Rb_meas=0.245, Rb_unc=0.01)
SAMPLED_EPS_TAU = (0.03, 0.20)


def x_int_dgm(N, eps_tau, p0, L, d_pore, T, A, mT) -> float:
    """Interface H2 fraction for H2 flux N [mol m^-2 s^-1]; bulk from the CSTR balance."""
    x_b = p0 - N * A / mT
    return x_b - drop_dgm(N, L, eps_tau, d_pore, T, x_b)[0]


def _iso_flux_limit(eps_tau, p0, L, d_pore, T) -> float:
    res = 1.0 / (eps_tau * ph.d_knudsen(d_pore, T, ph.M_H2)) + 1.0 / (eps_tau * ph.d_binary(T))
    return p0 * ph.P_ATM / (ph.R_GAS * T * L * res)


def limiting_current(eps_tau, p0, L, d_pore, T, A, mT) -> float:
    """2F N at x_int = 0 [A m^-2]."""
    n_cstr = p0 * mT / A                                    # bulk fully depleted
    hi = min(_iso_flux_limit(eps_tau, p0, L, d_pore, T), n_cstr)
    f = lambda N: x_int_dgm(N, eps_tau, p0, L, d_pore, T, A, mT)  # noqa: E731
    while f(hi) > 0.0:
        if hi >= n_cstr:
            raise ValueError("no limiting current below the CSTR limit")
        hi = min(2.0 * hi, n_cstr)
    return F2 * brentq(f, 0.0, hi, xtol=1e-14, rtol=1e-12)


def fit_eps_tau(i_as, p0, L, d_pore, T, A, mT) -> float:
    return brentq(lambda e: limiting_current(e, p0, L, d_pore, T, A, mT) - i_as, 1e-3, 1.0, rtol=1e-12)


def rb_ocv(eps_tau, L, d_pore, T, x_h) -> float:
    """d eta_conc / d i at i -> 0 [Ohm m^2]; eta_conc = (RT/2F) ln[p_H2,ch p_H2O,int / (p_H2,int p_H2O,ch)]."""
    def eta(N):
        y = x_h - drop_dgm(N, L, eps_tau, d_pore, T, x_h)[0]
        return ph.R_GAS * T / F2 * math.log(x_h * (1.0 - y) / ((1.0 - x_h) * y))
    h = 1e-4 * _iso_flux_limit(eps_tau, x_h, L, d_pore, T)
    return (eta(h) - eta(-h)) / (2.0 * F2 * h)


def main() -> None:
    et = fit_eps_tau(JV_DATA[0.34], 0.34, **JV)
    pred = {p: limiting_current(et, p, **JV) for p in JV_DATA}
    err = {p: (pred[p] - JV_DATA[p]) / JV_DATA[p] for p in JV_DATA}
    et_fu = FU["eps"] / FU["tau"]
    rb = rb_ocv(et_fu, FU["L"], FU["d_pore"], FU["T"], FU["x_h"]) * 1e4      # Ohm cm^2
    in_range = SAMPLED_EPS_TAU[0] <= et <= SAMPLED_EPS_TAU[1]
    res = {"law": "binary dusty-gas model, 1-D (dgm1d.drop_dgm)",
           "jiang_virkar": {"eps_tau_fit_on_0.34atm": et, "tau_equiv_at_eps_0.54": 0.54 / et,
                            "pred_A_cm2": {str(p): v / 1e4 for p, v in pred.items()},
                            "meas_A_cm2": {str(p): v / 1e4 for p, v in JV_DATA.items()},
                            "rel_err": {str(p): v for p, v in err.items()},
                            "fit_in_sampled_range": in_range},
           "fu2015": {"eps_tau": et_fu, "Rb_model_Ohm_cm2": rb, "Rb_meas_Ohm_cm2": FU["Rb_meas"],
                      "reading_uncertainty": FU["Rb_unc"], "ratio": rb / FU["Rb_meas"]}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validation.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    L = ["# Experimental check of the gas-transport law (binary DGM)\n",
         f"Jiang & Virkar 2003: eps/tau fitted on 0.34 atm = {et:.4f} (tau = {0.54 / et:.2f} at eps 0.54); "
         f"inside the sampled range {SAMPLED_EPS_TAU}: {in_range}", "",
         "| p_H2 [atm] | measured i_as [A cm-2] | predicted | rel. error |", "|---|---|---|---|"]
    L += [f"| {p} | {JV_DATA[p] / 1e4:.2f} | {pred[p] / 1e4:.3f} | {err[p]:+.1%} |" for p in JV_DATA]
    L += ["", "(0.34 atm is the fitting point; 0.2 and 0.5 atm are predictions.)", "",
          f"Fu 2015 (one binary point, 800 C, eps/tau = 0.46/2.30 = {et_fu:.3f}): model R_b = {rb:.3f} Ohm cm2, "
          f"measured {FU['Rb_meas']:.3f} +/- {FU['Rb_unc']:.3f} (digitized from Fig. 7); ratio {rb / FU['Rb_meas']:.2f}",
          "", "Limits: gas-transport sub-model only (no AFL electrochemistry); button cells (Chick et al. 2011 "
              "dispute button-cell limiting currents); Fu's tau is itself a DGM fit (consistency check)."]
    (OUT / "validation.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
