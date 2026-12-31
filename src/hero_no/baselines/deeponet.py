"""B4: DeepONet baseline (W9, docx Table 6).

Reference Lu et al. 2021 "Learning nonlinear operators via DeepONet" with
the unstacked variant: a Branch network that encodes the input function
(microstructure + conditions) and a Trunk network that encodes the spatial
coordinates. Final prediction is the inner product of branch + trunk
features plus an additive bias.

We follow the deepxde reference implementation
(github.com/lululxvi/deepxde/blob/master/deepxde/nn/pytorch/deeponet.py)
but vendor a slim version here so the baseline class is self-contained
and easy to compare against the other 4 nn.Modules without bringing in
the full deepxde stack.

Architecture:
    Branch input:   the 7 packed input channels averaged to a per-sample
                    feature vector (i.e. global summary statistics of the
                    microstructure + conditions).
    Trunk input:    pixel coordinates (x, y) ∈ [0, 1]^2.
    Output basis p: shared latent dim (default 128) per output field.
    Per pixel:      branch[k] · trunk[k] + bias[k]  for output k=0..2

This is one specific DeepONet variant. Variants like split_branch /
split_trunk are configurable in deepxde proper; for the W9 baseline
table we use the simplest unstacked form, matching docx Table 6.

References:
  [1]    Lu et al. 2021, Nature Machine Intelligence
  [docx] Table 6 (B4 row), §6 conventions
"""
from __future__ import annotations

import torch
from torch import nn

from hero_no.baselines._base import BaselineModule


def _make_mlp(in_dim: int, hidden: int, depth: int, out_dim: int) -> nn.Sequential:
    """Standard FC + GELU stack identical in shape to deepxde's FNN."""
    layers: list[nn.Module] = []
    d = in_dim
    for _ in range(depth):
        layers.append(nn.Linear(d, hidden))
        layers.append(nn.GELU())
        d = hidden
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class DeepONetBaseline(BaselineModule):
    """Unstacked DeepONet with a shared latent dim across the 3 outputs.

    Branch input: per-sample 7-d feature = spatial mean of each input channel.
    Trunk input:  per-pixel (x, y) ∈ [0, 1]^2.

    Output: `B, 3, H, W` reconstructed via Σ_k branch[k]·trunk[k] + bias.
    """

    def __init__(self,
                 branch_hidden: int = 256,
                 branch_depth: int = 4,
                 trunk_hidden: int = 128,
                 trunk_depth: int = 4,
                 latent_dim: int = 128) -> None:
        super().__init__()
        self.latent_dim = latent_dim

        # Branch consumes 7-d "global" feature (channel-wise mean over (H, W)).
        # Multi-output via latent_dim × OUTPUT_CHANNELS scalars per sample.
        self.branch = _make_mlp(
            in_dim=self.INPUT_CHANNELS,
            hidden=branch_hidden,
            depth=branch_depth,
            out_dim=latent_dim * self.OUTPUT_CHANNELS,
        )
        # Trunk consumes 2-d (x, y) per query point.
        self.trunk = _make_mlp(
            in_dim=2,
            hidden=trunk_hidden,
            depth=trunk_depth,
            out_dim=latent_dim,
        )
        # Per-output bias (Lu et al. 2021, Sec. 3)
        self.bias = nn.Parameter(torch.zeros(self.OUTPUT_CHANNELS))

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain("relu"))
                nn.init.zeros_(m.bias)

    @staticmethod
    def _make_coords(H: int, W: int, device: torch.device,
                     dtype: torch.dtype) -> torch.Tensor:
        """(H*W, 2) pixel-centre coordinates in [0, 1]^2."""
        ys = (torch.arange(H, device=device, dtype=dtype) + 0.5) / H
        xs = (torch.arange(W, device=device, dtype=dtype) + 0.5) / W
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack([xx, yy], dim=-1).reshape(-1, 2)

    def _forward_packed(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # Branch: per-sample 7-d feature
        feat = x.mean(dim=(-1, -2))                         # (B, 7)
        branch_out = self.branch(feat)                       # (B, latent*OUT_C)
        branch_out = branch_out.view(B, self.OUTPUT_CHANNELS, self.latent_dim)

        # Trunk: (H*W, latent)
        coords = self._make_coords(H, W, x.device, x.dtype)
        trunk_out = self.trunk(coords)                       # (H*W, latent)

        # Inner product per output channel: (B, OUT_C, latent) ⨉ (H*W, latent)
        # -> (B, OUT_C, H*W). Add the bias broadcast.
        per_pixel = torch.einsum("bcl,pl->bcp", branch_out, trunk_out)
        per_pixel = per_pixel + self.bias[None, :, None]
        return per_pixel.view(B, self.OUTPUT_CHANNELS, H, W)
