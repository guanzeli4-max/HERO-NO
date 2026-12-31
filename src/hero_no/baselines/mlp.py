"""B2: Pixel-wise MLP baseline (W9, docx Table 6 "MLP 4×256").

A 4-layer-deep, 256-hidden MLP applied at every pixel independently. This
is the "operator learning without inductive bias" baseline — no convolutions,
no spectral structure, no skip connections. It can only see local
information at one pixel; if it works well it's a signal that the problem
is mostly local; if it fails (and we expect it will) that's evidence the
neural-operator residual layers in HERO-NO contribute genuine value.

Architecture:
    per pixel: [eps, sdf_solid, sdf_gas, T_n, pH2_n, pH2O_n, i_n] (7 dims)
       -> Linear -> GELU -> Linear -> GELU -> Linear -> GELU -> Linear -> GELU
       -> Linear (3 outputs)

Hidden width 256, depth 4 hidden layers, GELU activations, Xavier init,
~200 k parameters total (independent of grid size — the same MLP runs at
every pixel).

References:
  [docx] Table 6 / Table 7 (B2 row, A1 ablation)
"""
from __future__ import annotations

import torch
from torch import nn

from hero_no.baselines._base import BaselineModule


def _make_mlp(in_dim: int, hidden: int, depth: int, out_dim: int) -> nn.Sequential:
    """Standard MLP factory: Linear -> GELU repeated `depth` times, then output Linear."""
    layers: list[nn.Module] = []
    d = in_dim
    for _ in range(depth):
        layers.append(nn.Linear(d, hidden))
        layers.append(nn.GELU())
        d = hidden
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class MLPBaseline(BaselineModule):
    """Pixel-wise MLP."""

    def __init__(self, hidden_dim: int = 256, depth: int = 4) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.net = _make_mlp(
            in_dim=self.INPUT_CHANNELS,
            hidden=hidden_dim,
            depth=depth,
            out_dim=self.OUTPUT_CHANNELS,
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain("relu"))
                nn.init.zeros_(m.bias)

    def _forward_packed(self, x: torch.Tensor) -> torch.Tensor:
        # (B, 7, H, W) -> (B*H*W, 7) -> MLP -> (B*H*W, 3) -> (B, 3, H, W)
        B, C, H, W = x.shape
        flat = x.permute(0, 2, 3, 1).reshape(-1, C)
        out = self.net(flat)
        return out.reshape(B, H, W, self.OUTPUT_CHANNELS).permute(0, 3, 1, 2).contiguous()
