"""Level 0 analytic effective-medium operators — differentiable PyTorch.

Closed-form effective transport coefficients for SOFC porous electrodes:
  * Bruggeman 1.5 — effective ionic / electronic conductivity in porous media
  * Arrhenius — bulk ionic conductivity temperature dependence
  * Bosanquet — combined Knudsen + molecular diffusion (smooth across Kn regimes)
  * Knudsen diffusivity — pore-size limited gas transport
  * Chapman-Enskog / Fuller scaling — bulk binary diffusivity T,p dependence
  * Maxwell-Eucken — two-phase effective thermal conductivity

All functions are autograd-friendly; tensors broadcast.

Design choices (locked W1 2026-05-08 after lit review of [1] Millard 2025,
[13] PRT-DeepONet 2025, [16] UQNO 2024):
  Bruggeman exponent  : classical 1.5 (matches SOFC modeling literature default)
  Knudsen handling    : Bosanquet harmonic combination (smooth, fully differentiable)
  Thermal model       : Maxwell-Eucken (explicit, differentiable, standard in two-phase)
  Butler-Volmer       : full nonlinear form (see butler_volmer.py)
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

# ---------------------------------------------------------------------------
# Physical constants (SI)
# ---------------------------------------------------------------------------

R_GAS: float = 8.31446261815324    # universal gas constant [J / mol / K]
F_FARADAY: float = 96485.33212     # Faraday's constant       [C / mol]

T_REF: float = 1073.0              # reference temperature for material props [K]
P_REF: float = 101325.0            # reference pressure                       [Pa]

# Numerical floor to avoid log(0) / div-by-zero when ε or D → 0 during training
_EPS_FLOOR: float = 1e-8


# ---------------------------------------------------------------------------
# Bruggeman: porous-medium conductivity (W1 design choice A)
# ---------------------------------------------------------------------------

def bruggeman_conductivity(
    sigma_bulk: Tensor | float,
    eps: Tensor,
    exponent: float = 1.5,
) -> Tensor:
    """Effective conductivity via Bruggeman relation.

    sigma_eff = sigma_bulk * eps**exponent

    Args:
        sigma_bulk: Bulk conductivity of the conducting phase (S/m or S/cm).
        eps: Volume fraction of the conducting phase, shape (..., ).
            For ionic conductivity in YSZ, eps = (1 - porosity).
            For electronic conductivity in Ni, eps = nickel volume fraction.
        exponent: Bruggeman exponent. Default 1.5 (classical, isotropic spheres).

    Returns:
        Effective conductivity, broadcast over inputs.
    """
    return sigma_bulk * torch.clamp(eps, min=_EPS_FLOOR) ** exponent


def arrhenius_ionic_conductivity(
    A_pref: Tensor | float,
    E_act_K: Tensor | float,
    T: Tensor,
) -> Tensor:
    """Bulk ionic conductivity via Arrhenius. sigma = (A / T) * exp(-E_act / T).

    The 1/T prefactor is the standard Mott-Gurney form for solid-state ionic
    conduction. E_act is given in Kelvin (i.e., activation energy already
    divided by R) so this works without unit gymnastics.

    Typical YSZ values: A ~ 3.34e4 (S * K / cm), E_act / R ~ 10300 K.

    Args:
        A_pref: Pre-exponential factor (S * K / m or S * K / cm).
        E_act_K: Activation energy expressed as a temperature (K).
        T: Temperature (K), shape (..., ).

    Returns:
        Bulk ionic conductivity, same shape as T.
    """
    return (A_pref / T) * torch.exp(-E_act_K / T)


# ---------------------------------------------------------------------------
# Bosanquet: gas-phase diffusion (W1 design choice B)
# ---------------------------------------------------------------------------

def knudsen_diffusivity(
    d_pore: Tensor,
    T: Tensor,
    M_kg_per_mol: float,
) -> Tensor:
    """Knudsen diffusivity for a single species in a cylindrical pore.

    D_kn = (d_pore / 3) * sqrt(8 * R * T / (pi * M))

    Args:
        d_pore: Mean pore diameter (m).
        T: Temperature (K).
        M_kg_per_mol: Molar mass (kg / mol). e.g. 2.016e-3 for H2, 18.015e-3 for H2O.

    Returns:
        Knudsen diffusivity (m^2 / s).
    """
    v_mean = torch.sqrt(8.0 * R_GAS * T / (math.pi * M_kg_per_mol))
    return (d_pore / 3.0) * v_mean


def chapman_enskog_scaling(
    D_bulk_ref: Tensor | float,
    T: Tensor,
    p: Tensor,
    T_ref_local: float = T_REF,
    p_ref_local: float = P_REF,
    T_exponent: float = 1.75,
) -> Tensor:
    """Scale a reference binary diffusivity to operating (T, p).

    D_bulk(T, p) = D_bulk_ref * (T / T_ref)^1.75 * (p_ref / p)

    Fuller-Schettler-Giddings (1966) empirical form, standard for gas-phase
    binary diffusion in SOFC modeling.

    Args:
        D_bulk_ref: Reference bulk diffusivity at (T_ref_local, p_ref_local), m^2/s.
        T: Operating temperature (K).
        p: Operating pressure (Pa).

    Returns:
        Bulk binary diffusivity at (T, p).
    """
    return D_bulk_ref * (T / T_ref_local) ** T_exponent * (p_ref_local / p)


def bosanquet_diffusivity(
    D_knudsen: Tensor,
    D_bulk: Tensor,
) -> Tensor:
    """Combined effective diffusivity via Bosanquet (1944).

    1 / D_eff = 1 / D_kn + 1 / D_bulk

    Smoothly interpolates between Knudsen regime (Kn >> 1, small pores) and
    bulk molecular regime (Kn << 1, large pores). Fully differentiable across
    the transition, no model-switching discontinuity.
    """
    return 1.0 / (
        1.0 / torch.clamp(D_knudsen, min=_EPS_FLOOR)
        + 1.0 / torch.clamp(D_bulk, min=_EPS_FLOOR)
    )


def effective_gas_diffusivity(
    d_pore: Tensor,
    eps: Tensor,
    T: Tensor,
    p: Tensor,
    M_kg_per_mol: float,
    D_bulk_ref: Tensor | float,
    bruggeman_exponent: float = 1.5,
) -> Tensor:
    """End-to-end effective gas diffusivity in a porous medium.

    D_eff = eps^β * Bosanquet(D_kn(d_pore, T, M), D_bulk(T, p))

    Combines (i) porosity correction (Bruggeman, gas-phase exponent typically
    same 1.5 as solid-phase), (ii) Knudsen at the pore scale, and (iii) bulk
    binary diffusion scaled to (T, p).
    """
    D_kn = knudsen_diffusivity(d_pore, T, M_kg_per_mol)
    D_bulk = chapman_enskog_scaling(D_bulk_ref, T, p)
    D_pore = bosanquet_diffusivity(D_kn, D_bulk)
    return torch.clamp(eps, min=_EPS_FLOOR) ** bruggeman_exponent * D_pore


# ---------------------------------------------------------------------------
# Maxwell-Eucken: two-phase thermal conductivity (W1 design choice A)
# ---------------------------------------------------------------------------

def maxwell_eucken_thermal(
    k_solid: Tensor | float,
    k_gas: Tensor | float,
    eps: Tensor,
) -> Tensor:
    """Two-phase effective thermal conductivity (Maxwell-Eucken, gas dispersed).

    k_eff = k_s * [k_g + 2 k_s + 2 eps (k_g - k_s)]
                / [k_g + 2 k_s -    eps (k_g - k_s)]

    Solid is the continuous phase, gas is dispersed.

    Limits:
      eps = 0 (no gas): k_eff = k_s
      eps = 1 (no solid): k_eff = k_g

    Both limits exact; the formula is explicit and differentiable everywhere
    on eps ∈ [0, 1]. Asymmetric in solid/gas roles; this version assumes the
    SOFC anode regime where solid percolates (eps ≤ 0.55).

    Args:
        k_solid: Thermal conductivity of solid phase (W / m / K). e.g. ~2.7 for YSZ.
        k_gas: Thermal conductivity of gas phase (W / m / K). e.g. ~0.1 for H2-H2O.
        eps: Gas volume fraction (porosity), shape (..., ).

    Returns:
        Effective thermal conductivity, same shape as eps.
    """
    delta = k_gas - k_solid
    num = k_gas + 2.0 * k_solid + 2.0 * eps * delta
    den = k_gas + 2.0 * k_solid - eps * delta
    return k_solid * num / den
