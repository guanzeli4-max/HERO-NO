"""Butler-Volmer activation kinetics at the triple-phase-boundary (TPB).

Standard SOFC electrochemistry. Provides the local current density as a
function of activation overpotential, plus the exchange current density that
depends on gas partial pressures and temperature.

This module is the boundary source term coupled into the porous-electrode
multi-physics (charge conservation + species transport). Differentiable in
all arguments for end-to-end backprop through the HERO-NO L0 backbone.

Design choice (locked W1 2026-05-08): full nonlinear BV — no small-eta
linearization, because for SOFC anode at i_cell up to 1.5 A/cm^2 the
activation overpotential routinely reaches 0.2-0.3 V, well outside the
linearization regime. PyTorch's exp is cheap and exact; gradients flow.

Refs (see HERO-NO_Research_Plan.docx §4.1):
  Bard & Faulkner — Electrochemical Methods 2nd ed., Ch.3
  Costamagna et al. 2004 — JES on Ni-YSZ exchange current density
  Bessler et al. 2007 — SOFC modeling with detailed kinetics
"""
from __future__ import annotations

import torch
from torch import Tensor

from hero_no.backbone.effective_medium import F_FARADAY, P_REF, R_GAS, T_REF


def butler_volmer_current_density(
    i_0: Tensor,
    eta: Tensor,
    T: Tensor,
    alpha: float = 0.5,
) -> Tensor:
    """Local current density i via the full Butler-Volmer equation.

    i = i_0 * [ exp(alpha F eta / R T) - exp(-(1 - alpha) F eta / R T) ]

    Args:
        i_0: Exchange current density (A / m^2), shape (..., ).
        eta: Activation overpotential (V), shape (..., ).
        T: Temperature (K), shape (..., ).
        alpha: Anodic charge-transfer symmetry factor. Default 0.5 (symmetric;
            standard SOFC assumption that simplifies the formula but is kept
            general in case the residual heads find evidence for asymmetry).

    Returns:
        Local current density (A / m^2), broadcast over inputs.
    """
    a = alpha * F_FARADAY * eta / (R_GAS * T)
    b = (1.0 - alpha) * F_FARADAY * eta / (R_GAS * T)
    return i_0 * (torch.exp(a) - torch.exp(-b))


def exchange_current_density_NiYSZ(
    i_0_ref: Tensor | float,
    E_act_K: Tensor | float,
    T: Tensor,
    pH2: Tensor,
    pH2O: Tensor,
    gamma_H2: float = 0.5,
    gamma_H2O: float = 0.5,
    T_ref_local: float = T_REF,
    p_ref_local: float = P_REF,
) -> Tensor:
    """Exchange current density i_0 for the Ni-YSZ anode H2 oxidation.

    i_0 = i_0_ref
          * (pH2 / p_ref)^gamma_H2
          * (pH2O / p_ref)^gamma_H2O
          * exp(-E_act_K * (1/T - 1/T_ref))

    The (T, p) dependence follows Costamagna et al. 2004 / Bessler et al. 2007
    for Ni-YSZ anodes; gamma exponents around 0.5 are common but should be
    fitted in W7 grid search or absorbed by the L1 K-factor head.

    Args:
        i_0_ref: Reference exchange current density at (T_ref_local, p_ref_local)
            with unit partial pressures (A / m^2).
        E_act_K: Activation energy as a temperature (K). e.g. ~12000 K for Ni-YSZ.
        T: Temperature (K), shape (..., ).
        pH2: H2 partial pressure (Pa), shape (..., ).
        pH2O: H2O partial pressure (Pa), shape (..., ).
        gamma_H2, gamma_H2O: Reaction-order exponents. Defaults 0.5 / 0.5.
        T_ref_local: Reference temperature for the Arrhenius pre-factor (K).
        p_ref_local: Reference pressure for the partial-pressure scaling (Pa).

    Returns:
        Exchange current density (A / m^2), same shape as broadcast inputs.
    """
    # Arrhenius temperature factor, normalized at T_ref so i_0(T_ref) = i_0_ref
    arrh = torch.exp(-E_act_K * (1.0 / T - 1.0 / T_ref_local))
    pH2_norm = torch.clamp(pH2 / p_ref_local, min=1e-12)
    pH2O_norm = torch.clamp(pH2O / p_ref_local, min=1e-12)
    return i_0_ref * pH2_norm ** gamma_H2 * pH2O_norm ** gamma_H2O * arrh


def nernst_potential_H2O(
    T: Tensor,
    pH2: Tensor,
    pH2O: Tensor,
    pO2: Tensor,
    E_std: float = 1.229,
    n_e: int = 2,
    p_ref_local: float = P_REF,
) -> Tensor:
    """Open-circuit (Nernst) potential for the H2 + 0.5 O2 -> H2O cell.

    E_OCV = E_std + (R T / n F) * ln[ (pH2 * sqrt(pO2)) / pH2O ]

    Used as the reference against which activation, ohmic, and concentration
    overpotentials are subtracted to get the cell voltage.

    Args:
        T: Temperature (K).
        pH2, pH2O, pO2: Partial pressures (Pa).
        E_std: Standard cell potential (V). Default 1.229 (H2/O2).
        n_e: Number of electrons per H2O formation. Default 2.

    Returns:
        Open-circuit voltage (V).
    """
    pH2_norm = torch.clamp(pH2 / p_ref_local, min=1e-12)
    pH2O_norm = torch.clamp(pH2O / p_ref_local, min=1e-12)
    pO2_norm = torch.clamp(pO2 / p_ref_local, min=1e-12)
    log_term = torch.log(pH2_norm * torch.sqrt(pO2_norm) / pH2O_norm)
    return E_std + (R_GAS * T / (n_e * F_FARADAY)) * log_term
