"""1-D binary H2/H2O transport through the support: isobaric Bosanquet vs
dusty-gas model with pressure (gate G-DGM, spec 2.1).

DGM per species k (Fu 2015 Eq. 4 / Kulikovsky 2025 Eq. 1) with N_H2O = -N_H2:
  N(1/D_hw + 1/D_Kh) = -(p/RT) y' - (y/RT)(1 + p B0/(D_Kh mu)) p'
 -N(1/D_hw + 1/D_Kw) =  (p/RT) y' - ((1-y)/RT)(1 + p B0/(D_Kw mu)) p'
s = distance from the channel; effective D = (eps/tau) D; B0 = (eps/tau) d^2/32
(Kulikovsky 2025 Eq. B1); D_hw scales with 1/p."""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from hero_no.d2 import physics as ph


def drop_isobaric(N: float, L: float, eps_tau: float, d_pore: float, T: float) -> float:
    Dm = eps_tau * ph.d_binary(T)
    DK = eps_tau * ph.d_knudsen(d_pore, T, ph.M_H2)
    return ph.R_GAS * T * N * L * (1.0 / DK + 1.0 / Dm) / ph.P_ATM


def drop_dgm(N: float, L: float, eps_tau: float, d_pore: float, T: float, x_in: float,
             mu: float = ph.MU_GAS) -> tuple[float, float]:
    DKh = eps_tau * ph.d_knudsen(d_pore, T, ph.M_H2)
    DKw = eps_tau * ph.d_knudsen(d_pore, T, ph.M_H2O)
    B0 = eps_tau * d_pore ** 2 / 32.0
    RT = ph.R_GAS * T

    def rhs(_s, v):
        y, p = v
        Dhw = eps_tau * ph.d_binary(T, p)
        A = np.array([[-p / RT, -(y / RT) * (1.0 + p * B0 / (DKh * mu))],
                      [p / RT, -((1.0 - y) / RT) * (1.0 + p * B0 / (DKw * mu))]])
        b = np.array([N * (1.0 / Dhw + 1.0 / DKh), -N * (1.0 / Dhw + 1.0 / DKw)])
        return np.linalg.solve(A, b)

    sol = solve_ivp(rhs, (0.0, L), [x_in, ph.P_ATM], method="LSODA", rtol=1e-10, atol=[1e-14, 1e-8])
    y_end, p_end = sol.y[:, -1]
    return float(x_in - y_end), float(p_end - ph.P_ATM)
