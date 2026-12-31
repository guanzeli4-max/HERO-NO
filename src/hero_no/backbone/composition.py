"""L0 analytic backbone composed with the L1 K-factor correction.

This module wires together the analytic effective-medium operators (L0) and
the multiplicative K-factor head (L1) so that downstream code (Stage A
training, FEM coupling, eval) sees a single object that consumes
microstructure + operating conditions and returns corrected effective
transport quantities.

The L1 head is optional: passing `k_factor_head=None` gives a pure L0 model,
which we use for sanity-check baselines and ablations.

Convention for spatial inputs:
  eps  : (B, H, W) — local GAS fraction (porosity). 0 = pure solid pixel,
                    1 = pure gas pixel, in-between = sub-pixel mixing.
  T, pH2, pH2O, i_cell : (B,) sample-level scalars.

Per-pixel effective fields use eps for the gas-phase computation (Maxwell-
Eucken thermal, effective gas diffusion) and (1 - eps) for the conducting
solid phase (Bruggeman conductivities). The kinetic exchange current is a
sample-level scalar.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from hero_no.backbone.butler_volmer import exchange_current_density_NiYSZ
from hero_no.backbone.effective_medium import (
    arrhenius_ionic_conductivity,
    bruggeman_conductivity,
    effective_gas_diffusivity,
    maxwell_eucken_thermal,
)
from hero_no.residual.k_factor import (
    DEFAULT_QUANTITIES,
    KFactorHead,
    normalize_conditions,
)

if TYPE_CHECKING:
    from omegaconf import DictConfig


# ---------------------------------------------------------------------------
# Material parameters
# ---------------------------------------------------------------------------

@dataclass
class BackboneParams:
    """Material parameters for the L0 analytic backbone (decoupled from Hydra).

    All values SI unless noted; defaults are the Ni-YSZ Costamagna 2004 /
    Iwai 2010 set used in `configs/model/default.yaml`. Use `from_cfg` to
    construct from a Hydra DictConfig.
    """

    # Bruggeman
    bruggeman_exponent: float = 1.5

    # Bulk ionic conductivity (Arrhenius)
    sigma_ion_A_pref: float = 3.34e6           # S * K / m
    sigma_ion_E_act_K: float = 10300.0         # K

    # Bulk electronic conductivity
    sigma_el_bulk: float = 2.0e6               # S / m

    # Bulk gas binary diffusivity (H2-H2O) at reference (T_ref, p_ref)
    D_H2_H2O_bulk_ref: float = 8.0e-4          # m^2 / s

    # Molar masses
    M_H2: float = 2.016e-3                     # kg / mol
    M_H2O: float = 18.015e-3

    # Mean pore size (per-sample if available; here just the config default)
    d_pore_mean: float = 1.0e-6                # m

    # Thermal conductivities
    k_solid: float = 5.0                       # W / (m * K)
    k_gas: float = 0.15

    # Butler-Volmer kinetics (TPB)
    alpha: float = 0.5
    i_0_ref: float = 1.0e4                     # A / m^2
    i_0_E_act_K: float = 12000.0               # K
    gamma_H2: float = 0.5
    gamma_H2O: float = 0.5
    E_std: float = 1.229                       # V
    n_electrons: int = 2

    # Reference state for Arrhenius / Chapman-Enskog scaling
    T_ref: float = 1073.0                      # K
    p_ref: float = 101325.0                    # Pa

    @classmethod
    def from_cfg(cls, cfg_backbone: "DictConfig") -> "BackboneParams":
        """Build from Hydra `cfg.model.backbone`."""
        em = cfg_backbone.effective_medium
        bv = cfg_backbone.butler_volmer
        ref = cfg_backbone.reference
        return cls(
            bruggeman_exponent=em.bruggeman_exponent,
            sigma_ion_A_pref=em.sigma_ion_bulk.A_pref,
            sigma_ion_E_act_K=em.sigma_ion_bulk.E_act_K,
            sigma_el_bulk=em.sigma_el_bulk,
            D_H2_H2O_bulk_ref=em.D_H2_H2O_bulk_ref,
            M_H2=em.M_H2,
            M_H2O=em.M_H2O,
            d_pore_mean=em.d_pore_mean,
            k_solid=em.k_solid,
            k_gas=em.k_gas,
            alpha=bv.alpha,
            i_0_ref=bv.i_0_ref,
            i_0_E_act_K=bv.i_0_E_act_K,
            gamma_H2=bv.gamma_H2,
            gamma_H2O=bv.gamma_H2O,
            E_std=bv.E_std,
            n_electrons=bv.n_electrons,
            T_ref=ref.T,
            p_ref=ref.p,
        )


# ---------------------------------------------------------------------------
# Composition module
# ---------------------------------------------------------------------------

class BackboneWithCorrection(nn.Module):
    """L0 analytic effective medium * L1 K-factor multiplicative correction.

    Args:
        params: Material parameters (use `BackboneParams.from_cfg(...)` to
            build from Hydra).
        k_factor_head: Optional `KFactorHead` instance. If None, the module
            runs in pure-L0 mode (K factors all equal 1, no learnable params).

    Forward inputs:
        eps:    (B, H, W) per-pixel gas fraction (porosity) in [0, 1].
        T:      (B,) temperature (K).
        pH2:    (B,) H2 partial pressure as a *fraction* of p_ref.
        pH2O:   (B,) H2O partial pressure as a fraction of p_ref.
        i_cell: (B,) imposed cell current density (A / cm^2).

    Forward returns a dict with:
        sigma_ion_eff : (B, H, W) corrected effective ionic conductivity (S/m)
        sigma_el_eff  : (B, H, W) corrected effective electronic conductivity (S/m)
        D_H2_eff      : (B, H, W) corrected effective H2  diffusivity (m^2/s)
        D_H2O_eff     : (B, H, W) corrected effective H2O diffusivity (m^2/s)
        k_thermal_eff : (B, H, W) corrected effective thermal conductivity (W/m/K)
        i_0           : (B,)      corrected exchange current density       (A/m^2)
        K             : dict[str, (B,)] the L1 K factors (diagnostic / logging)
    """

    def __init__(
        self,
        params: BackboneParams,
        k_factor_head: KFactorHead | None = None,
    ) -> None:
        super().__init__()
        self.params = params
        self.k_factor_head = k_factor_head

    # ----- internal helpers -----

    def _compute_K(self, eps: Tensor, T: Tensor, pH2: Tensor, pH2O: Tensor,
                   i_cell: Tensor) -> dict[str, Tensor]:
        """Either run the L1 head or return all-ones (pure L0 mode)."""
        if self.k_factor_head is None:
            B = eps.shape[0]
            return {name: torch.ones(B, device=eps.device, dtype=eps.dtype)
                    for name in DEFAULT_QUANTITIES}

        # Sample-level mean porosity for L1 conditioning
        eps_mean = eps.flatten(1).mean(dim=-1)
        z = normalize_conditions(eps_mean, T, pH2, pH2O, i_cell)
        K = self.k_factor_head(z)
        return self.k_factor_head.as_dict(K)

    # ----- main forward -----

    def forward(
        self,
        eps: Tensor,
        T: Tensor,
        pH2: Tensor,
        pH2O: Tensor,
        i_cell: Tensor,
    ) -> dict[str, Tensor]:
        p = self.params

        K = self._compute_K(eps, T, pH2, pH2O, i_cell)

        # Broadcast helpers: scalar (B,) -> (B, 1, 1) for per-pixel ops
        def _to_field(x: Tensor) -> Tensor:
            return x.view(-1, 1, 1)

        T_f = _to_field(T)
        pH2_Pa_f = _to_field(pH2 * p.p_ref)       # convert fraction → Pa
        pH2O_Pa_f = _to_field(pH2O * p.p_ref)
        p_total_f = _to_field(torch.full_like(T, p.p_ref))

        solid_fraction = 1.0 - eps                # (B, H, W)
        d_pore = torch.full_like(eps, p.d_pore_mean)

        # ---- L0 effective fields ----
        sigma_ion_bulk = arrhenius_ionic_conductivity(
            p.sigma_ion_A_pref, p.sigma_ion_E_act_K, T_f,
        )
        sigma_ion_eff = bruggeman_conductivity(
            sigma_ion_bulk, solid_fraction, p.bruggeman_exponent,
        )

        sigma_el_eff = bruggeman_conductivity(
            p.sigma_el_bulk, solid_fraction, p.bruggeman_exponent,
        )

        D_H2_eff = effective_gas_diffusivity(
            d_pore=d_pore, eps=eps, T=T_f, p=p_total_f,
            M_kg_per_mol=p.M_H2,
            D_bulk_ref=p.D_H2_H2O_bulk_ref,
            bruggeman_exponent=p.bruggeman_exponent,
        )
        D_H2O_eff = effective_gas_diffusivity(
            d_pore=d_pore, eps=eps, T=T_f, p=p_total_f,
            M_kg_per_mol=p.M_H2O,
            D_bulk_ref=p.D_H2_H2O_bulk_ref,
            bruggeman_exponent=p.bruggeman_exponent,
        )

        k_thermal_eff = maxwell_eucken_thermal(
            p.k_solid, p.k_gas, eps,
        )

        # ---- L0 kinetic scalar ----
        i_0_l0 = exchange_current_density_NiYSZ(
            i_0_ref=p.i_0_ref,
            E_act_K=p.i_0_E_act_K,
            T=T,
            pH2=pH2 * p.p_ref,
            pH2O=pH2O * p.p_ref,
            gamma_H2=p.gamma_H2,
            gamma_H2O=p.gamma_H2O,
            T_ref_local=p.T_ref,
            p_ref_local=p.p_ref,
        )

        # ---- Apply L1 K factors ----
        sigma_ion_eff = sigma_ion_eff * _to_field(K["sigma_ion"])
        sigma_el_eff = sigma_el_eff * _to_field(K["sigma_el"])
        D_H2_eff = D_H2_eff * _to_field(K["D_H2"])
        D_H2O_eff = D_H2O_eff * _to_field(K["D_H2O"])
        k_thermal_eff = k_thermal_eff * _to_field(K["k_thermal"])
        i_0_eff = i_0_l0 * K["i_0"]

        return {
            "sigma_ion_eff": sigma_ion_eff,
            "sigma_el_eff": sigma_el_eff,
            "D_H2_eff": D_H2_eff,
            "D_H2O_eff": D_H2O_eff,
            "k_thermal_eff": k_thermal_eff,
            "i_0": i_0_eff,
            "K": K,
        }

    # ----- L0+L1 field-level forward (W7 task) -----

    def forward_fields(
        self,
        eps: Tensor,
        T: Tensor,
        pH2: Tensor,
        pH2O: Tensor,
        i_cell: Tensor,
        V_cell_offset: float = 0.05,
    ) -> dict[str, Tensor]:
        """L0+L1 field-level prediction of (eta_act, c_H2, c_H2O).

        Constant-per-sample baseline that respects the FEM driving condition:
        V_cell = E_std + V_cell_offset, so the mean activation overpotential
        on the cell is roughly V_cell_offset minus the ohmic drop. We adopt
        the simplest physics-aware approximation:

            eta_act ≈ V_cell_offset · K_i_0     (per sample, broadcast)

        K_i_0 from the L1 head provides per-sample mild modulation; without
        it (pure L0) the prediction is a constant V_cell_offset across all
        samples. L2/L3/L4 add the spatial residuals.

        Concentrations are broadcast from inlet partial pressures, matching
        the boundary condition the FEM imposes; gradients are zero at this
        level and will be learned by L2/L3/L4.

        Returns a dict with eta_act, c_H2, c_H2O each shaped (B, H, W).
        Same shape contract as `BaselineOutput` so downstream code can
        treat HERO-NO uniformly with the W9 baselines.
        """
        out = self.forward(eps, T, pH2, pH2O, i_cell)
        B, H, W = eps.shape

        # K_i_0 from L1 head (or 1.0 if no head); used as mild scalar
        # modulation of the constant overpotential prediction.
        K_i0 = out["K"]["i_0"]                          # (B,)
        eta_scalar = K_i0 * V_cell_offset                # (B,)

        eta_field  = eta_scalar[:, None, None].expand(B, H, W)
        cH2_field  = pH2[:, None, None].expand(B, H, W)
        cH2O_field = pH2O[:, None, None].expand(B, H, W)

        return {
            "eta_act": eta_field,
            "c_H2":    cH2_field,
            "c_H2O":   cH2O_field,
            "K":       out["K"],
        }
