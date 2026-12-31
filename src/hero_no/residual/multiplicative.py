"""Level 3 residual: real-space multiplicative ratio.

Per HERO-NO_Research_Plan.docx §4.5:

    v_after_L3(x) = r(x) · v_after_L2(x),    r(x) ∈ [0.7, 1.4]

A small CNN/FNO produces a bounded ratio field r(x), parameterised through
a tanh + linear rescaling so it cannot escape the physical bound. Default
bound [0.7, 1.4] is wide enough to dampen or amplify L0+L1+L2 by ~30 %.

Choice of multiplicative (rather than additive) for this layer is justified
in §4.5: SOFC concentration / current-density error scales with the field
magnitude, so a multiplicative gating absorbs that proportional error more
naturally than additive.

The architecture itself is a lightweight 4-block conv net rather than a
full FNO — for HERO-NO L3 we only need a smooth ratio map, not high-freq
detail (those go to L4). Channels in: (current 3-field state + eps + sdfs)
so the gate is conditioned on both prediction and structure.

Refs:
  HERO-NO plan §4.5 (this module's anchor)
  PECN DeformNet (Wang 2024 prior work — same multiplicative philosophy)
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


class MultiplicativeResidual(nn.Module):
    """Bounded multiplicative ratio r(x) ∈ [r_min, r_max] from a small CNN.

    Args:
        n_field_channels:  number of channels in the field input. Default 3
                           for HERO-NO's (eta_act, c_H2, c_H2O).
        n_aux_channels:    auxiliary structure channels appended (default 3:
                           eps, sdf_solid, sdf_gas).
        hidden_channels:   width of the gating CNN.
        n_layers:          number of conv layers.
        r_min, r_max:      bound on the ratio. Plan default (0.7, 1.4).
    """

    def __init__(
        self,
        n_field_channels: int = 3,
        n_aux_channels: int = 3,
        hidden_channels: int = 32,
        n_layers: int = 4,
        r_min: float = 0.7,
        r_max: float = 1.4,
    ) -> None:
        super().__init__()
        if r_min <= 0 or r_max <= r_min:
            raise ValueError(f"need 0 < r_min ({r_min}) < r_max ({r_max})")
        if n_layers < 2:
            raise ValueError("n_layers must be >= 2 (input + output)")

        self.n_field_channels = n_field_channels
        self.n_aux_channels = n_aux_channels
        self.r_min = float(r_min)
        self.r_max = float(r_max)
        self.r_mid = 0.5 * (self.r_min + self.r_max)
        self.r_half_range = 0.5 * (self.r_max - self.r_min)

        in_ch = n_field_channels + n_aux_channels
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
        ]
        for _ in range(n_layers - 2):
            layers.append(nn.Conv2d(hidden_channels, hidden_channels,
                                    kernel_size=3, padding=1))
            layers.append(nn.GELU())
        # Final layer: per-channel ratio, zero-init so initial r(x) ≈ r_mid.
        final = nn.Conv2d(hidden_channels, n_field_channels, kernel_size=3, padding=1)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        layers.append(final)
        self.net = nn.Sequential(*layers)

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        v: Tensor,            # (B, C_field, H, W)  current field state
        eps: Tensor,          # (B, H, W)
        sdf_solid: Tensor,    # (B, H, W)
        sdf_gas: Tensor,      # (B, H, W)
    ) -> Tensor:
        """Legacy entry point: stacks (eps, sdf_solid, sdf_gas) and delegates to forward_aux."""
        return self.forward_aux(v, torch.stack([eps, sdf_solid, sdf_gas], dim=1))

    def forward_aux(
        self,
        v: Tensor,            # (B, C_field, H, W)  current field state
        aux: Tensor,          # (B, n_aux_channels, H, W)  conditioning channels
    ) -> Tensor:
        """Returns the gated field v' = r(x) · v with r ∈ [r_min, r_max]."""
        x = torch.cat([v, aux], dim=1)
        z = self.net(x)                                       # (B, C_field, H, W)
        # tanh(z) ∈ (-1, 1) → r = mid + half_range · tanh(z) ∈ (r_min, r_max).
        r = self.r_mid + self.r_half_range * torch.tanh(z)
        return r * v
