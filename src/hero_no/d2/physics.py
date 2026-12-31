"""Transport and kinetic laws for the D2 model.

Sources (docs/d2_literature_check.md):
  D_H2-H2O(1073 K, 1 atm) = 7.704 cm^2/s, Jiang & Virkar 2003 Table I
  (Chapman-Enskog); exponent 1.76 fitted to the same table (473-1073 K).
  Knudsen D_K = (d/3) sqrt(8RT/(pi M)): Fu 2015 Eq. 6, Jiang & Virkar Eq. 10.
  Bosanquet 1/D = 1/D_K + 1/D_m: Jiang & Virkar Eq. 16; D_eff = (eps/tau) D, Eq. 18.
  b_h = 0.1 V at 1073 K, beta = b_h/b_w = 1/3: Kulikovsky 2025 Table I.
  E_act = 105.04 kJ/mol: Kulikovsky 2025 Eq. 39.  mu = 2e-5 Pa s: Kulikovsky Table I.
Butler-Volmer references = channel composition, so eta includes the
concentration overpotential relative to the channel gas.
"""
from __future__ import annotations

import math

import numpy as np

R_GAS = 8.31446261815324
F_FARADAY = 96485.33212
P_ATM = 101325.0
M_H2 = 2.016e-3
M_H2O = 18.015e-3
T_REF = 1073.0
D_BIN_REF = 7.704e-4
D_BIN_EXP = 1.76
B_H_REF = 0.1
BETA = 1.0 / 3.0
E_ACT = 105.04e3
MU_GAS = 2.0e-5


def c_total(T: float) -> float:
    return P_ATM / (R_GAS * T)


def d_binary(T: float, p: float = P_ATM) -> float:
    return D_BIN_REF * (T / T_REF) ** D_BIN_EXP * (P_ATM / p)


def d_knudsen(d_pore: float, T: float, M: float = M_H2) -> float:
    return d_pore / 3.0 * math.sqrt(8.0 * R_GAS * T / (math.pi * M))


def d_bosanquet(d_pore: float, T: float) -> float:
    return 1.0 / (1.0 / d_knudsen(d_pore, T) + 1.0 / d_binary(T))


def tafel_slopes(T: float) -> tuple[float, float]:
    b_h = B_H_REF * T / T_REF
    return b_h, b_h / BETA


def i_star_at(i_ref: float, T: float) -> float:
    return i_ref * math.exp(-E_ACT / R_GAS * (1.0 / T - 1.0 / T_REF))


def bv_source(eta, x, istar, b_h: float, b_w: float, x_ref: float):
    """Volumetric reaction current S [A/m^3] and its derivatives.

    S = i*[(x/x_ref) e^(eta/b_h) - ((1-x)/(1-x_ref)) e^(-eta/b_w)]
    """
    ea = np.exp(eta / b_h)
    ec = np.exp(-eta / b_w)
    S = istar * ((x / x_ref) * ea - ((1.0 - x) / (1.0 - x_ref)) * ec)
    dS_deta = istar * ((x / x_ref) * ea / b_h + ((1.0 - x) / (1.0 - x_ref)) * ec / b_w)
    dS_dx = istar * (ea / x_ref + ec / (1.0 - x_ref))
    return S, dS_deta, dS_dx
