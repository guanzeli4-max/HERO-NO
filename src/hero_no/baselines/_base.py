"""Shared baseline scaffolding (W9).

All baselines consume the same inputs (eps + sdf_solid + sdf_gas + 4 scalar
operating conditions) and emit the same 3 target fields (eta_act, c_H2,
c_H2O). This file provides:

  * `pack_inputs`     — stack the 3 spatial + 4 scalar inputs into a
                        (B, 7, H, W) tensor by broadcasting scalars.
  * `BaselineOutput`  — named-tuple-ish dataclass for the 3 output fields.
  * `BaselineModule`  — torch.nn.Module subclass with a canonical
                        `forward_fields(...)` signature; the actual
                        baseline architecture is implemented in
                        `_forward_packed(packed: (B, 7, H, W))`.

W10 main table comparison reads `BaselineOutput.eta_act / c_H2 / c_H2O`
directly so all 6 baselines (B1-B5 here + B7 LNO + B6 PINN) score on the
same metric module (`hero_no.eval.metrics`).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class BaselineOutput:
    """Three target fields, each shaped (B, H, W)."""
    eta_act: torch.Tensor    # activation overpotential [V]
    c_H2: torch.Tensor       # H2 concentration [mol/m^3 or fraction]
    c_H2O: torch.Tensor      # H2O concentration


def pack_inputs(
    eps: torch.Tensor,           # (B, H, W)
    sdf_solid: torch.Tensor,     # (B, H, W)
    sdf_gas: torch.Tensor,       # (B, H, W)
    T: torch.Tensor,             # (B,)
    pH2: torch.Tensor,           # (B,)
    pH2O: torch.Tensor,          # (B,)
    i_cell: torch.Tensor,        # (B,)
) -> torch.Tensor:
    """Stack the 7 inputs into a (B, 7, H, W) tensor, broadcasting scalars.

    Channel order: [eps, sdf_solid, sdf_gas, T, pH2, pH2O, i_cell].

    The scalars are normalised to roughly [0, 1] by hardcoded reference
    values that mirror `configs/data/default.yaml.conditions`. Normalising
    in `pack_inputs` keeps every downstream baseline (MLP / U-Net / FNO …)
    free of per-baseline scaling code.
    """
    if eps.ndim != 3:
        raise ValueError(f"eps must be (B, H, W), got {eps.shape}")
    B, H, W = eps.shape
    scaled = lambda s, lo, hi: ((s - lo) / (hi - lo))[:, None, None].expand(B, H, W)
    T_n     = scaled(T,     923.0, 1123.0)
    pH2_n   = scaled(pH2,   0.05,   0.95)
    pH2O_n  = scaled(pH2O,  0.05,   0.95)
    i_n     = scaled(i_cell, 0.05,  1.5)
    return torch.stack([eps, sdf_solid, sdf_gas, T_n, pH2_n, pH2O_n, i_n], dim=1)


class BaselineModule(nn.Module):
    """Base class for baselines. Concrete classes implement `_forward_packed`.

    Subclasses receive a (B, 7, H, W) packed input tensor and must return a
    (B, 3, H, W) output tensor whose channels are [eta_act, c_H2, c_H2O] in
    that order.
    """

    OUTPUT_CHANNELS = 3
    INPUT_CHANNELS = 7

    def _forward_packed(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward_fields(
        self,
        eps: torch.Tensor,
        sdf_solid: torch.Tensor,
        sdf_gas: torch.Tensor,
        T: torch.Tensor,
        pH2: torch.Tensor,
        pH2O: torch.Tensor,
        i_cell: torch.Tensor,
    ) -> BaselineOutput:
        """Standard entry point that takes the 7 raw inputs."""
        x = pack_inputs(eps, sdf_solid, sdf_gas, T, pH2, pH2O, i_cell)
        y = self._forward_packed(x)        # (B, 3, H, W)
        if y.shape[1] != self.OUTPUT_CHANNELS:
            raise RuntimeError(
                f"baseline emitted {y.shape[1]} channels, expected "
                f"{self.OUTPUT_CHANNELS} (eta_act, c_H2, c_H2O)"
            )
        return BaselineOutput(eta_act=y[:, 0], c_H2=y[:, 1], c_H2O=y[:, 2])

    # Default forward is the packed signature so users can also do
    # model(packed_input). forward_fields is the higher-level entry.
    def forward(self, x: torch.Tensor) -> torch.Tensor:        # type: ignore[override]
        return self._forward_packed(x)

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
