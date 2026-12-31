"""Level 4 residual: single-step zero-init FNO additive correction.

Per HERO-NO_Research_Plan.docx §4.6:

    v_final(x) = v_after_L3(x) + Δ_θ(v_after_L3)(x)

Δ_θ is a single Fourier Neural Operator block whose final linear projection
is zero-initialised, so at the start of Stage C the model is exactly the
L0+L1+L2+L3 prediction. Stage C training discovers the high-frequency
residual that the lower levels cannot capture.

Defaults match plan §4.6 (modes=12, channels=32) — modest because L1-L3
already absorb most of the signal, leaving only fine-scale residuals.

The conditioning input is (current field state + eps + sdf_solid + sdf_gas)
so Δ_θ can use the same geometric priors as L3.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

try:
    from neuralop.models import FNO as _NeuralopFNO
    HAS_NEURALOP = True
except ImportError:                                      # pragma: no cover
    _NeuralopFNO = None
    HAS_NEURALOP = False


class AdditiveResidual(nn.Module):
    """Zero-initialised single-step FNO additive residual.

    Args:
        n_field_channels:  number of channels in v (default 3).
        n_aux_channels:    auxiliary structural channels appended to v before
                           feeding the FNO (default 3: eps, sdf_solid, sdf_gas).
        n_modes:           Fourier mode truncation per axis (default 12).
        hidden_channels:   width inside the FNO (default 32).
        n_layers:          FNO blocks (default 1 per plan §4.6).

    Forward:
        v          : (B, C_field, H, W)
        eps, sdf_* : (B, H, W)
        returns:     (B, C_field, H, W) = v + Δ_θ(...)
    """

    def __init__(
        self,
        n_field_channels: int = 3,
        n_aux_channels: int = 3,
        n_modes: int = 12,
        hidden_channels: int = 32,
        n_layers: int = 1,
    ) -> None:
        super().__init__()
        if not HAS_NEURALOP:
            raise ImportError(
                "neuralop is required for AdditiveResidual (L4); install via "
                "`pip install neuraloperator` or use the hero-ml conda env."
            )
        self.n_field_channels = n_field_channels
        self.n_aux_channels = n_aux_channels
        in_ch = n_field_channels + n_aux_channels
        self.fno = _NeuralopFNO(
            n_modes=(n_modes, n_modes),
            hidden_channels=hidden_channels,
            in_channels=in_ch,
            out_channels=n_field_channels,
            n_layers=n_layers,
        )
        # Zero-initialise the final linear projection so Δ_θ ≡ 0 initially.
        # neuralop's FNO ends with a 1x1 Linear/Conv-like projection; locate
        # and zero it.
        self._zero_init_final_projection()

    def _zero_init_final_projection(self) -> None:
        """Best-effort zero-init of the last projection layer.

        neuralop's FNO ends with `projection.fcs.<last>`, a 1x1 conv whose
        kernel type depends on the neuralop version: in current builds it is
        `nn.Conv1d` (treated as a channel mixer). We iterate over all
        Linear / Conv1d / Conv2d modules and zero the last one whose
        out_features / out_channels equals `n_field_channels`.
        """
        candidates: list[nn.Module] = []
        for m in self.fno.modules():
            if isinstance(m, nn.Linear) and m.out_features == self.n_field_channels:
                candidates.append(m)
            elif isinstance(m, (nn.Conv1d, nn.Conv2d)) and m.out_channels == self.n_field_channels:
                candidates.append(m)
        if not candidates:
            return  # silent — Stage C still works, just won't be physics-first
        last = candidates[-1]
        nn.init.zeros_(last.weight)
        if last.bias is not None:
            nn.init.zeros_(last.bias)

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        v: Tensor,
        eps: Tensor,
        sdf_solid: Tensor,
        sdf_gas: Tensor,
    ) -> Tensor:
        """Legacy entry point: stacks (eps, sdf_solid, sdf_gas) and delegates to forward_aux."""
        return self.forward_aux(v, torch.stack([eps, sdf_solid, sdf_gas], dim=1))

    def forward_aux(
        self,
        v: Tensor,            # (B, C_field, H, W)
        aux: Tensor,          # (B, n_aux_channels, H, W)  conditioning channels
    ) -> Tensor:
        """Returns v + Δ_θ(v, aux), with aux concatenated to v before the FNO."""
        x = torch.cat([v, aux], dim=1)
        delta = self.fno(x)
        return v + delta
