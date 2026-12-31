"""Level 2 residual: fixed low-rank K-mode Fourier-space correction.

Per HERO-NO_Research_Plan.docx §4.4:

    v_after_L2(x) = v_in(x) + IFFT( R(ξ) · FFT(v_in) )

with R(ξ) ∈ ℂ^(K × K × r) a fixed-shape low-rank tensor acting on the
top-left (K, K) block of the 2D Fourier spectrum of each channel. Outside
that K × K low-frequency block, the spectral correction is zero — exactly
the "fixed low-rank K-mode tensor" prescription that distinguishes us from
LFR-PINO's depth-dependent hypernetwork.

Design notes:
  * The tensor is fixed-shape (no depth dependence) so parameter count is
    O(C_out · K^2 · r), independent of network depth. K=12, r=4, C=3 gives
    ~1.7k complex params = ~3.5k real params per channel.
  * Initialised near zero so Stage B starts essentially identity. Stage A
    weights stay frozen, so Stage B starts from a calibrated L0+L1 baseline.
  * Real-valued FFT via torch.fft.rfft2; only positive-frequency half is
    materialised, halving memory.

Refs:
  Li et al. 2021 FNO  (general K-mode Fourier-space op)
  LFR-PINO 2025      (the depth-dependent variant we deliberately do not use)
  HERO-NO plan §4.4   (this module's anchor; differences enumerated in §4.4)
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


class SpectralResidual(nn.Module):
    """Fixed low-rank Fourier residual on the top-left (K × K) frequency block.

    Args:
        n_channels:   number of field channels the module acts on (e.g. 3
                      for HERO-NO's (eta_act, c_H2, c_H2O)).
        modes:        K — Fourier modes retained per axis. Default 12.
        rank:         r — low-rank factorisation rank of R(ξ). Default 4.
        init_scale:   stddev for the complex-Gaussian initialisation; small
                      so Stage B starts ≈ identity.

    Forward input/output:
        Field tensor of shape (B, C, H, W). C must equal `n_channels`.
        Returns same shape with the spectral residual added.
    """

    def __init__(
        self,
        n_channels: int = 3,
        modes: int = 12,
        rank: int = 4,
        init_scale: float = 0.02,
    ) -> None:
        super().__init__()
        if modes < 1:
            raise ValueError(f"modes must be >= 1, got {modes}")
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        self.n_channels = n_channels
        self.modes = modes
        self.rank = rank

        # Low-rank factor U: (C, K_y, K_x, r)
        # Low-rank factor V: (C, r, K_y, K_x)
        # Spectral operator on channel c, mode (ky, kx):
        #   R_c(ky, kx) = sum_i U_c(ky, kx, i) * V_c(i, ky, kx)
        # Effective parameter count per channel: 2 · K^2 · r · 2 (complex)
        #   = ~2.7k real params for K=12, r=4.
        rng = torch.randn  # placeholder for repeatability cleanness

        def _init_complex(shape: tuple[int, ...]) -> Tensor:
            real = rng(*shape) * init_scale
            imag = rng(*shape) * init_scale
            return torch.complex(real, imag)

        self.U = nn.Parameter(_init_complex((n_channels, modes, modes, rank)))
        self.V = nn.Parameter(_init_complex((n_channels, rank, modes, modes)))

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: Tensor) -> Tensor:
        """Apply spectral low-rank residual.

        x: (B, C, H, W) real tensor.
        returns: (B, C, H, W) real tensor.
        """
        if x.ndim != 4:
            raise ValueError(f"expected (B, C, H, W), got {tuple(x.shape)}")
        B, C, H, W = x.shape
        if C != self.n_channels:
            raise ValueError(
                f"channel mismatch: SpectralResidual built for "
                f"n_channels={self.n_channels}, got {C}"
            )

        # 2D real FFT — keeps only non-negative frequencies along the last axis.
        X_freq = torch.fft.rfft2(x, dim=(-2, -1))          # (B, C, H, W//2 + 1)

        # Clip K to physical modes available on this grid.
        K = min(self.modes, X_freq.shape[-2] // 2, X_freq.shape[-1])

        # Slice the (K, K) low-frequency block.
        X_block = X_freq[..., :K, :K]                       # (B, C, K, K)

        # Apply per-channel low-rank operator. einsum:
        # R_c(ky, kx) = sum_i U_c(ky, kx, i) * V_c(i, ky, kx)
        # Y_block(b, c, ky, kx) = sum_i X_block(b, c, ?, ?) * R_c(...)   — but
        # the operator is *diagonal in (ky, kx)*; we do not couple frequencies.
        # So Y_block(b, c, ky, kx) = X_block(b, c, ky, kx) · R_c(ky, kx)
        U = self.U[..., :K, :K, :]                          # (C, K, K, r)
        V = self.V[..., :, :K, :K]                          # (C, r, K, K)
        # R(c, ky, kx) = sum_i U(c, ky, kx, i) * V(c, i, ky, kx)
        R = torch.einsum("ckxi, cikx -> ckx", U, V)         # (C, K, K) complex

        Y_block = X_block * R[None, ...]                    # broadcast batch

        # Scatter back into a zero-initialised full spectrum.
        Y_freq = torch.zeros_like(X_freq)
        Y_freq[..., :K, :K] = Y_block

        # IFFT to real-space residual.
        residual = torch.fft.irfft2(Y_freq, s=(H, W), dim=(-2, -1))

        return x + residual
