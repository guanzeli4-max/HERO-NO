"""Levels 1-4 neural-operator residuals stacked on top of the analytic backbone.

  L1  K-factor MLP correction       — closed-form scalar multiplier per quantity
  L2  spectral residual              — fixed low-rank K-mode Fourier op (plan §4.4)
  L3  multiplicative residual        — bounded ratio r(x) ∈ [0.7, 1.4] (plan §4.5)
  L4  additive single-step FNO       — zero-init residual (plan §4.6)

Trained in a three-stage curriculum (configs/train/default.yaml):
  Stage A: L0 + L1 only (MSE on K_target)
  Stage B: + L2 trained on field MSE, L0+L1 frozen
  Stage C: + L3 + L4 jointly, L0+L1+L2 frozen

See research plan §4 (architecture) and §6 (training schedule).
"""
from hero_no.residual.k_factor import (
    DEFAULT_QUANTITIES,
    KFactorHead,
    normalize_conditions,
)
from hero_no.residual.spectral import SpectralResidual
from hero_no.residual.multiplicative import MultiplicativeResidual
from hero_no.residual.additive import AdditiveResidual

__all__ = [
    "DEFAULT_QUANTITIES",
    "KFactorHead",
    "normalize_conditions",
    "SpectralResidual",
    "MultiplicativeResidual",
    "AdditiveResidual",
]
