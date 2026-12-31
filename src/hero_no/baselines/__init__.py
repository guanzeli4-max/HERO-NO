"""Baselines B1-B7 for the W9-W10 main comparison table.

Per docx Table 6:
  B1  Bruggeman analytic    Self-implemented from L0 backbone (0 params)
  B2  MLP (4×256)           Pixel-wise feed-forward
  B3  U-Net                 Ronneberger 2015 (4-level, BN+ReLU)
  B4  DeepONet              Lu et al. 2021 (unstacked branch + trunk)
  B5  FNO                   Li et al. 2021 (neuraloperator library)
  B6  PINN                  Raissi et al. 2019 (pixel MLP + PDE residual loss)
  B7  LNO                   Wang et al. NeurIPS 2024 (PhCA + latent transformer)

All baselines consume the same packed input (`pack_inputs`) and emit the
same 3 target fields (`BaselineOutput.eta_act, c_H2, c_H2O`), making the
W10 main table strictly apples-to-apples on a common metric module
(`hero_no.eval.metrics`).
"""
from hero_no.baselines._base import BaselineModule, BaselineOutput, pack_inputs
from hero_no.baselines.bruggeman import BruggemanBaseline
from hero_no.baselines.deeponet import DeepONetBaseline
from hero_no.baselines.fno import FNOBaseline, HAS_NEURALOP
from hero_no.baselines.lno import LNOBaseline
from hero_no.baselines.mlp import MLPBaseline
from hero_no.baselines.pinn import PINNBaseline
from hero_no.baselines.unet import UNetBaseline

__all__ = [
    # Base scaffolding
    "BaselineModule",
    "BaselineOutput",
    "pack_inputs",
    # Concrete baselines
    "BruggemanBaseline",
    "MLPBaseline",
    "UNetBaseline",
    "DeepONetBaseline",
    "FNOBaseline",
    "HAS_NEURALOP",
    "LNOBaseline",
    "PINNBaseline",
]
