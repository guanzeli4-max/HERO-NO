"""B5: Fourier Neural Operator baseline (W9, docx Table 6).

Wraps the `neuralop.models.FNO` library implementation (Kovachki, Li et al.
neuraloperator 1.x) of the Fourier Neural Operator from Li et al. 2021
"Fourier Neural Operator for Parametric PDEs" (ICLR 2021).

The FNO learns an operator G_θ: f → u as a sequence of channel-mixing
linear maps interleaved with truncated-Fourier integral kernels:

    v_{t+1}(x) = σ( W v_t(x) + F^{-1}[ R_t · F v_t ](x) )

where F is the FFT, R_t is a learned low-rank tensor parameterising the
spectral filter at truncation `n_modes`, and σ is a GELU activation.

The reference defaults from the original paper (16 modes, 64 hidden
channels, 4 layers) are used here so a freshly-instantiated FNO matches
what the wider operator-learning community calls "the FNO baseline".

References:
  [1]    Li et al. 2021, ICLR (Fourier Neural Operator)
  [2]    Kovachki et al. 2024 neuraloperator library v1.x
  [docx] Table 6 (B5 row), Table 11 (default tooling)
"""
from __future__ import annotations

import torch

from hero_no.baselines._base import BaselineModule

try:
    from neuralop.models import FNO as _NeuralopFNO
    HAS_NEURALOP = True
except ImportError:                                      # pragma: no cover
    _NeuralopFNO = None
    HAS_NEURALOP = False


class FNOBaseline(BaselineModule):
    """2D Fourier Neural Operator wrapping `neuralop.models.FNO`.

    Args:
        n_modes:         (n_x, n_y) Fourier modes kept; default (16, 16)
                         per Li et al. 2021.
        hidden_channels: lifting-channel width inside the FNO; default 64.
        n_layers:        number of FNO blocks; default 4 (paper default).

    Input  shape: (B, 7, H, W)   — `pack_inputs` output.
    Output shape: (B, 3, H, W)   — eta_act, c_H2, c_H2O channels.
    """

    def __init__(self,
                 n_modes: tuple[int, int] = (16, 16),
                 hidden_channels: int = 64,
                 n_layers: int = 4) -> None:
        super().__init__()
        if not HAS_NEURALOP:
            raise ImportError(
                "neuralop is required for FNOBaseline; install via "
                "`pip install neuraloperator` or use the hero-ml conda env."
            )
        self.fno = _NeuralopFNO(
            n_modes=n_modes,
            hidden_channels=hidden_channels,
            in_channels=self.INPUT_CHANNELS,
            out_channels=self.OUTPUT_CHANNELS,
            n_layers=n_layers,
        )

    def _forward_packed(self, x: torch.Tensor) -> torch.Tensor:
        return self.fno(x)
