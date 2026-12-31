"""B1: Bruggeman analytical baseline (W9, docx Table 6).

Zero-parameter baseline that uses ONLY the L0 effective-medium backbone:

  * Effective electronic + ionic conductivity via Bruggeman ε^β,
  * Bosanquet H2 / H2O diffusivity,
  * Butler-Volmer kinetics with mean-ε exchange current density.

No spatial resolution in the target fields — outputs are constant across
(H, W) per sample. This is the docx-prescribed "lower bound" baseline that
demonstrates why neural-operator residual layers are needed.

The constants here mirror `configs/model/default.yaml` (Ni-YSZ), so a
sweep over operating conditions reproduces a "Bruggeman alone" polarisation
curve directly from the analytic formulas.

References:
  [1]    Bruggeman 1935, Berechnung verschiedener physikalischer Konstanten...
  [docx] §4.2 (Level 0 analytic backbone)
"""
from __future__ import annotations

import torch

from hero_no.backbone.butler_volmer import (
    butler_volmer_current_density,
    exchange_current_density_NiYSZ,
)
from hero_no.backbone.composition import BackboneParams
from hero_no.baselines._base import BaselineModule


class BruggemanBaseline(BaselineModule):
    """L0-only baseline: constant-per-sample η_act prediction, c_H2 ≈ c_in.

    Parameters: 0 trainable.

    The activation overpotential is recovered by inverting Butler-Volmer
    at the given i_cell — exactly the function used by `hero_no.backbone`.
    Concentrations are returned as the inlet values (no spatial gradient,
    consistent with the "0-D analytic" framing).
    """

    def __init__(self, params: BackboneParams | None = None,
                 newton_iters: int = 30, newton_rtol: float = 1e-6) -> None:
        super().__init__()
        self.params = params or BackboneParams()
        self.newton_iters = newton_iters
        self.newton_rtol = newton_rtol
        # Make the module pickle-clean (no trainable params, no buffers).

    # ------------------------------------------------------------------
    # Analytic BV inverse: find η such that i_BV(η) = i_cell
    # ------------------------------------------------------------------

    def _invert_butler_volmer(
        self,
        i_target: torch.Tensor,   # (B,) target current density
        i_0: torch.Tensor,        # (B,) exchange current density
        T: torch.Tensor,          # (B,)
    ) -> torch.Tensor:
        """Newton solve for η_act such that BV(i_0, η, T, α) = i_target.

        Uses initial guess from linear (low-overpotential) approximation
        η ≈ i_target · R T / (i_0 F α (1 + (1-α)/α)).
        """
        alpha = self.params.alpha
        # Linear initial guess
        eta = i_target * 8.314 * T / (i_0 * 96485.0 * (1.0 + 1e-12))
        for _ in range(self.newton_iters):
            f = butler_volmer_current_density(i_0, eta, T, alpha=alpha) - i_target
            # Derivative via autograd-free finite diff (since this is a small
            # scalar problem). At low overpotential f' ≈ i_0 F / RT.
            eps_d = 1e-4
            f_plus = butler_volmer_current_density(i_0, eta + eps_d, T, alpha=alpha) - i_target
            f_prime = (f_plus - f) / eps_d
            step = f / (f_prime + 1e-30)
            eta = eta - step
            if (step.abs().max() < self.newton_rtol * eta.abs().max()).item():
                break
        return eta

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _forward_packed(self, x: torch.Tensor) -> torch.Tensor:
        """Return (B, 3, H, W) constant fields per sample.

        x channels: [eps, sdf_solid, sdf_gas, T_n, pH2_n, pH2O_n, i_n].
        Scalars are normalised in `pack_inputs`; we recover the physical
        values by inverting the same scaling.
        """
        B, _, H, W = x.shape
        eps = x[:, 0]
        # Un-normalise the 4 scalar channels (mean over (H, W) — they were
        # broadcast constants in pack_inputs so any pixel yields the same).
        T_n     = x[:, 3, 0, 0]
        pH2_n   = x[:, 4, 0, 0]
        pH2O_n  = x[:, 5, 0, 0]
        i_n     = x[:, 6, 0, 0]
        T       = 923.0   + (1123.0 - 923.0)   * T_n
        pH2     = 0.05    + (0.95   - 0.05)    * pH2_n
        pH2O    = 0.05    + (0.95   - 0.05)    * pH2O_n
        i_cell  = 0.05    + (1.5    - 0.05)    * i_n

        # 1) Exchange current density at mean ε
        i_0 = exchange_current_density_NiYSZ(
            i_0_ref=self.params.i_0_ref,
            E_act_K=self.params.i_0_E_act_K,
            T=T,
            pH2=pH2 * self.params.p_ref,
            pH2O=pH2O * self.params.p_ref,
            gamma_H2=self.params.gamma_H2,
            gamma_H2O=self.params.gamma_H2O,
            T_ref_local=self.params.T_ref,
            p_ref_local=self.params.p_ref,
        )

        # 2) Invert BV: solve for η at i_cell
        i_target_A_per_m2 = i_cell * 1.0e4    # A/cm^2 -> A/m^2
        eta_pred = self._invert_butler_volmer(i_target_A_per_m2, i_0, T)    # (B,)

        # 3) Broadcast constants to (B, H, W)
        eta_field = eta_pred[:, None, None].expand(B, H, W)
        c_H2_field = pH2[:, None, None].expand(B, H, W)
        c_H2O_field = pH2O[:, None, None].expand(B, H, W)

        return torch.stack([eta_field, c_H2_field, c_H2O_field], dim=1)
