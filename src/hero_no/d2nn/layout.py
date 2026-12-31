"""Subdomain option b (spec 5.1 ablation): support and AFL concatenated along z on a (2n, n) index grid,
support block flipped so the interface rows are adjacent, plus an indicator channel. Models return layout a."""
from __future__ import annotations

import torch

C_IN_B = 12


def _flip(t):
    return torch.flip(t, dims=[-2])


def to_b_inputs(x: torch.Tensor) -> torch.Tensor:
    B, _, n, m = x.shape
    z = torch.zeros(B, n, m, dtype=x.dtype, device=x.device)
    o = torch.ones_like(z)
    rows = lambda top, bot: torch.cat([top, bot], dim=-2)  # noqa: E731
    ch = [rows(_flip(x[:, 0]), x[:, 1]), rows(z, x[:, 2]), rows(x[:, 3], x[:, 3]), rows(x[:, 4], x[:, 4]),
          rows(-_flip(x[:, 5]), x[:, 6]), rows(z, o)]
    ch += [rows(x[:, c], x[:, c]) for c in range(7, 13)]
    return torch.stack(ch, dim=1)


def to_b_outputs(v: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(v[:, 0])
    top = torch.stack([_flip(v[:, 0]), z, z], dim=1)
    bot = torch.stack([z, v[:, 1], v[:, 2]], dim=1)
    return torch.cat([top, bot], dim=-2)


def from_b_outputs(v: torch.Tensor) -> torch.Tensor:
    n = v.shape[-2] // 2
    return torch.stack([_flip(v[:, 0, :n]), v[:, 1, n:], v[:, 2, n:]], dim=1)
