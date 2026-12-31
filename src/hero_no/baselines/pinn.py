"""B6: Physics-Informed Neural Network baseline (W9, docx Table 6).

Reference Raissi, Perdikaris, Karniadakis 2019 "Physics-informed neural
networks: A deep learning framework for solving forward and inverse
problems involving nonlinear partial differential equations" (Journal
of Computational Physics).

Architecture is a pixel-wise MLP identical in structure to B2; what
distinguishes PINN is the loss term, not the forward pass:

    L_total = L_data + λ_PDE * L_pde
    L_pde   = mean_x [ R_charge(eta_act_pred; sigma_eff(eps))^2 ]
            + mean_x [ R_species(c_H2_pred;  D_H2_eff(eps))^2 ]
            + mean_x [ R_species(c_H2O_pred; D_H2O_eff(eps))^2 ]

with R_* the 2D finite-difference operator from `hero_no.eval.metrics`
re-implemented here in torch so gradients flow through the residuals.

For parametric operator learning across 1600 microstructures the PINN
soft constraint typically underperforms FNO/DeepONet/LNO (PINN was
designed for single-instance PDE solving). This is the expected
"lower-bound for operator-learning regime" baseline per docx Table 6.

References:
  [1]    Raissi et al. 2019, JCP
  [docx] Table 6 (B6 row), §1.2 (PINN critique)
"""
from __future__ import annotations

import torch
from torch import nn

from hero_no.baselines._base import BaselineModule, BaselineOutput
from hero_no.baselines.mlp import _make_mlp


# ---------------------------------------------------------------------------
# torch-native PDE residual (with gradient flow)
# ---------------------------------------------------------------------------

def _harmonic_mean(a: torch.Tensor, b: torch.Tensor,
                   eps: float = 1e-30) -> torch.Tensor:
    """Harmonic mean of two tensors. eps floors denominator."""
    return 2.0 * a * b / (a + b).clamp(min=eps)


def pde_residual_2d_torch(field: torch.Tensor,
                           coeff: torch.Tensor,
                           dx: float = 1.0,
                           dy: float = 1.0) -> torch.Tensor:
    """Torch-native -∇·(coeff ∇field) on 2D regular grid.

    Matches `hero_no.eval.metrics.pde_residual_charge` formulation
    (2nd-order central FD, harmonic-mean coeff at faces) but operates on
    torch tensors so gradients flow for PINN training.

    Args:
        field: (B, H, W) or (..., H, W) tensor.
        coeff: same shape as `field`.
        dx, dy: grid spacing.

    Returns:
        Tensor with same leading dims as `field` and (H-2, W-2) spatial
        size — interior pixels only (boundary stencil incomplete). For
        loss computation just take mean of squared residual.
    """
    if field.shape != coeff.shape:
        raise ValueError(f"shape mismatch: {field.shape} vs {coeff.shape}")

    # Face-centre coefficients via harmonic mean
    c_xp = _harmonic_mean(coeff[..., 1:-1, 1:-1], coeff[..., 1:-1, 2:])    # j + 1/2
    c_xm = _harmonic_mean(coeff[..., 1:-1, 1:-1], coeff[..., 1:-1, :-2])   # j - 1/2
    c_yp = _harmonic_mean(coeff[..., 1:-1, 1:-1], coeff[..., 2:, 1:-1])    # i + 1/2
    c_ym = _harmonic_mean(coeff[..., 1:-1, 1:-1], coeff[..., :-2, 1:-1])   # i - 1/2

    flux_x = (
        c_xp * (field[..., 1:-1, 2:] - field[..., 1:-1, 1:-1])
        - c_xm * (field[..., 1:-1, 1:-1] - field[..., 1:-1, :-2])
    ) / (dx ** 2)
    flux_y = (
        c_yp * (field[..., 2:, 1:-1] - field[..., 1:-1, 1:-1])
        - c_ym * (field[..., 1:-1, 1:-1] - field[..., :-2, 1:-1])
    ) / (dy ** 2)

    return -(flux_x + flux_y)


# ---------------------------------------------------------------------------
# PINN baseline
# ---------------------------------------------------------------------------

class PINNBaseline(BaselineModule):
    """Physics-Informed pixel-wise MLP (Raissi et al. 2019)."""

    def __init__(self,
                 hidden_dim: int = 256,
                 depth: int = 4,
                 pde_lambda: float = 1.0,
                 sigma_bulk: float = 2.0e6,
                 D_H2_eff_max: float = 1.0e-4,
                 D_H2O_eff_max: float = 1.0e-4,
                 bruggeman_exponent: float = 1.5,
                 eps_floor: float = 1e-3) -> None:
        super().__init__()
        # Same architecture as MLPBaseline (pixel-wise MLP).
        self.net = _make_mlp(
            in_dim=self.INPUT_CHANNELS,
            hidden=hidden_dim,
            depth=depth,
            out_dim=self.OUTPUT_CHANNELS,
        )
        self.pde_lambda = pde_lambda
        self.sigma_bulk = sigma_bulk
        self.D_H2_eff_max = D_H2_eff_max
        self.D_H2O_eff_max = D_H2O_eff_max
        self.bruggeman_exponent = bruggeman_exponent
        self.eps_floor = eps_floor
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain("relu"))
                nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    # Forward (pixel-wise MLP, identical to MLPBaseline)
    # ------------------------------------------------------------------

    def _forward_packed(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        flat = x.permute(0, 2, 3, 1).reshape(-1, C)
        out = self.net(flat)
        return out.reshape(B, H, W, self.OUTPUT_CHANNELS).permute(0, 3, 1, 2).contiguous()

    # ------------------------------------------------------------------
    # Effective-medium coefficients (torch, grad-enabled through eps)
    # ------------------------------------------------------------------

    def _coefficients(self, eps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (sigma_eff, D_H2_eff, D_H2O_eff) on the same (B, H, W) grid as `eps`.

        Mirrors the Bruggeman scaling used by the FEM solver
        (`hero_no.fem.charge_conservation.bruggeman_sigma_eff`) so the PDE
        residual penalty has the same operator as the W4 ground truth.
        """
        eps_clamped = eps.clamp(min=self.eps_floor, max=1.0)
        factor = eps_clamped ** self.bruggeman_exponent
        sigma = self.sigma_bulk * factor
        D_H2 = self.D_H2_eff_max * factor
        D_H2O = self.D_H2O_eff_max * factor
        return sigma, D_H2, D_H2O

    # ------------------------------------------------------------------
    # Loss helpers (data + PDE)
    # ------------------------------------------------------------------

    def pde_loss(self,
                 output: BaselineOutput,
                 eps: torch.Tensor,
                 dx: float = 1.0,
                 dy: float = 1.0) -> torch.Tensor:
        """Soft physics-informed penalty: mean squared PDE residual.

        Args:
            output: BaselineOutput from `forward_fields`. We use its 3
                    field channels as the candidate PDE solutions.
            eps:    (B, H, W) porosity field (the L0 input).
            dx, dy: grid spacing in metres; doesn't affect the squared
                    residual scaling for relative PINN training.

        Returns:
            scalar torch.Tensor (sum of charge + H2 + H2O residual MSE).
        """
        sigma, D_H2, D_H2O = self._coefficients(eps)
        R_phi = pde_residual_2d_torch(output.eta_act, sigma, dx, dy)
        R_cH2 = pde_residual_2d_torch(output.c_H2, D_H2, dx, dy)
        R_cH2O = pde_residual_2d_torch(output.c_H2O, D_H2O, dx, dy)
        return ((R_phi ** 2).mean()
                + (R_cH2 ** 2).mean()
                + (R_cH2O ** 2).mean())

    def total_loss(self,
                   output: BaselineOutput,
                   target: BaselineOutput,
                   eps: torch.Tensor,
                   dx: float = 1.0,
                   dy: float = 1.0) -> torch.Tensor:
        """Full PINN training loss: data MSE + λ_PDE · PDE residual MSE."""
        data = (
            (output.eta_act - target.eta_act).pow(2).mean()
            + (output.c_H2 - target.c_H2).pow(2).mean()
            + (output.c_H2O - target.c_H2O).pow(2).mean()
        )
        return data + self.pde_lambda * self.pde_loss(output, eps, dx, dy)
