"""B7: Latent Neural Operator baseline (W9, docx Table 6 B7).

Reference Tian Wang & Chuang Wang, "Latent Neural Operator for Solving
Forward and Inverse PDE Problems", NeurIPS 2024 (arXiv:2406.03923).
Official repo: github.com/L-I-M-I-T/LatentNeuralOperator

Architecture (Section 3 of the paper):

  1) Dual embedding:
     - Trunk-projector:  (x, y)                  -> D  [position only]
     - Branch-projector: (x, y, eps, sdf_solid, sdf_gas, T, pH2, pH2O, i_n)
                                                 -> D  [position + values]
     The decoupling enables prediction at positions absent from training
     (the "decoupling property" in the paper).

  2) Encoder Physics-Cross-Attention (PhCA):  N_in x D -> M x D
        Z^0 = softmax(W1 @ X_hat^T / sqrt(D)) @ Y_hat @ Wv
     where W1 absorbs (M learnable latent positions H) * Wq * Wk into a
     single matrix of shape (M, D). N_in pixel tokens get summarised
     into M (= 256 by default) latent tokens — the "perception bottleneck".

  3) Latent transformer blocks: M x D -> M x D
     L stacked standard pre-norm self-attention + FFN blocks operating
     only on the M latent tokens (cost independent of N_in).

  4) Decoder PhCA: M x D -> N_out x D
     Cross-attention with output coordinates as queries.

  5) Output MLP: D -> 3 (eta_act, c_H2, c_H2O).

Defaults follow the Darcy benchmark from the paper (Table 10): D=128,
M=256, L=4 blocks, 8 heads. Param count at default ~1.0-1.5 M, comparable
to FNO and UNet baselines.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from hero_no.baselines._base import BaselineModule


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mlp(in_dim: int, hidden: int, out_dim: int, depth: int = 2) -> nn.Sequential:
    """GELU MLP factory. depth = number of hidden layers."""
    layers: list[nn.Module] = []
    d = in_dim
    for _ in range(depth):
        layers.append(nn.Linear(d, hidden))
        layers.append(nn.GELU())
        d = hidden
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# Physics-Cross-Attention
# ---------------------------------------------------------------------------

class PhCAEncoder(nn.Module):
    """Simplified PhCA: N_in -> M tokens via merged-query attention.

    Implements the encoder form from Wang & Wang 2024, eqn (3-4):
        Z^0 = softmax(W1 X_hat^T / sqrt(D)) Y_hat W_v
    where W1 is a single (M, D) projection absorbing the M learnable
    latent positions, Wq, and Wk into one matrix.

    Multi-head version: we split D across `n_heads`. The W1 matrix is
    shaped (n_heads, M, head_dim) so each head has its own M latent
    queries.
    """

    def __init__(self, dim: int, n_latent: int, n_heads: int = 8) -> None:
        super().__init__()
        assert dim % n_heads == 0, "dim must be divisible by n_heads"
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.n_latent = n_latent
        # W1 absorbs (H, Wq, Wk); shape (n_heads, M, head_dim)
        self.W1 = nn.Parameter(torch.empty(n_heads, n_latent, self.head_dim))
        nn.init.xavier_uniform_(self.W1)
        self.Wv = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x_hat: torch.Tensor, y_hat: torch.Tensor) -> torch.Tensor:
        """x_hat, y_hat: (B, N_in, D). Returns (B, M, D)."""
        B, N, D = x_hat.shape
        # Split heads
        x_h = x_hat.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)   # (B, H, N, dk)
        v_h = self.Wv(y_hat).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)

        # Attention scores: W1 @ x_h^T -> (B, H, M, N)
        # W1: (H, M, dk); x_h: (B, H, N, dk) -> einsum("hmd,bhnd->bhmn")
        scores = torch.einsum("hmd,bhnd->bhmn", self.W1, x_h) / math.sqrt(self.head_dim)
        attn = scores.softmax(dim=-1)                                  # (B, H, M, N)

        # Output: attn @ V -> (B, H, M, dk)
        out = torch.einsum("bhmn,bhnd->bhmd", attn, v_h)
        out = out.transpose(1, 2).reshape(B, self.n_latent, D)         # (B, M, D)
        return self.out_proj(out)


class PhCADecoder(nn.Module):
    """Inverse PhCA: M latent tokens -> N_out output tokens.

    Standard scaled dot-product cross-attention where the queries are
    output-position embeddings and the keys / values come from the
    latent tokens.
    """

    def __init__(self, dim: int, n_heads: int = 8) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=n_heads, batch_first=True,
        )

    def forward(self, queries: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        """queries: (B, N_out, D); latents: (B, M, D). Returns (B, N_out, D)."""
        out, _ = self.attn(queries, latents, latents)
        return out


# ---------------------------------------------------------------------------
# Standard pre-norm transformer block (self-attention + FFN)
# ---------------------------------------------------------------------------

class LatentBlock(nn.Module):
    """Pre-norm self-attention + GLU-free GELU FFN."""

    def __init__(self, dim: int, n_heads: int = 8, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        a, _ = self.attn(h, h, h)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x


# ---------------------------------------------------------------------------
# Top-level LNO
# ---------------------------------------------------------------------------

class LNOBaseline(BaselineModule):
    """Latent Neural Operator (Wang & Wang NeurIPS 2024).

    Default hyperparameters mirror the paper's Darcy benchmark (Table 10):
        dim=128, n_latent=256, n_blocks=4, n_heads=8.
    """

    def __init__(self,
                 dim: int = 128,
                 n_latent: int = 256,
                 n_blocks: int = 4,
                 n_heads: int = 8,
                 mlp_ratio: float = 4.0) -> None:
        super().__init__()
        # Trunk-projector: coords (x, y) -> D
        self.trunk_proj = _mlp(in_dim=2, hidden=dim, out_dim=dim, depth=2)
        # Branch-projector: coords + 7 input channels -> D
        self.branch_proj = _mlp(in_dim=2 + self.INPUT_CHANNELS,
                                hidden=dim, out_dim=dim, depth=2)
        self.encoder = PhCAEncoder(dim, n_latent=n_latent, n_heads=n_heads)
        self.blocks = nn.ModuleList([
            LatentBlock(dim, n_heads=n_heads, mlp_ratio=mlp_ratio)
            for _ in range(n_blocks)
        ])
        self.decoder = PhCADecoder(dim, n_heads=n_heads)
        # Output projector: D -> 3 target channels
        self.out_proj = _mlp(in_dim=dim, hidden=dim,
                             out_dim=self.OUTPUT_CHANNELS, depth=2)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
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
        """x: (B, 7, H, W). Returns (B, 3, H, W)."""
        B, C, H, W = x.shape
        coords = self._make_coords(H, W, x.device, x.dtype)          # (H*W, 2)
        N = H * W

        # Flatten to per-pixel tokens
        values = x.permute(0, 2, 3, 1).reshape(B, N, C)              # (B, N, 7)
        coord_batch = coords.unsqueeze(0).expand(B, N, 2)            # (B, N, 2)

        # Dual projectors
        x_hat = self.trunk_proj(coord_batch)                          # (B, N, D)
        y_hat = self.branch_proj(torch.cat([coord_batch, values], dim=-1))

        # Encoder PhCA: N -> M
        z = self.encoder(x_hat, y_hat)                                # (B, M, D)

        # Latent transformer blocks
        for blk in self.blocks:
            z = blk(z)

        # Decoder PhCA: M -> N_out (same positions for now; full LNO
        # supports different N_in / N_out grids)
        out_queries = self.trunk_proj(coord_batch)                    # (B, N, D)
        decoded = self.decoder(out_queries, z)                        # (B, N, D)

        # Output projector
        per_pixel = self.out_proj(decoded)                            # (B, N, 3)
        return per_pixel.reshape(B, H, W, self.OUTPUT_CHANNELS).permute(0, 3, 1, 2).contiguous()
