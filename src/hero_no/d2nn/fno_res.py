"""Prior-conditioned residual baseline (R5-4): y = v0 + sigma * FNO([a, v0_normalised]).

v0 is the D2 physics prior (K = 1, kappa_D = 1). Same FNO configuration as the `fno` baseline, only
the lifting layer sees 3 extra channels. The last 3-output layer is zero-initialised, so the model
starts as the prior. Target mean/std are persistent buffers (set from the training set)."""
from __future__ import annotations

import inspect

import torch
from torch import nn

from hero_no.baselines.fno import FNOBaseline
from hero_no.d2nn.channels import C_IN
from hero_no.d2nn.heronet import _stack
from hero_no.d2nn.prior import D2Prior

_FNO_DEFAULTS = {k: v.default for k, v in inspect.signature(FNOBaseline.__init__).parameters.items()
                 if v.default is not inspect.Parameter.empty}


class FNOResD2(nn.Module):
    def __init__(self, n_modes=_FNO_DEFAULTS["n_modes"], hidden_channels=_FNO_DEFAULTS["hidden_channels"],
                 n_layers=_FNO_DEFAULTS["n_layers"]) -> None:
        super().__init__()
        self.prior = D2Prior()
        cls = type("D2FNOResBaseline", (FNOBaseline,), {"INPUT_CHANNELS": C_IN + 3})
        self.net = cls(n_modes=n_modes, hidden_channels=hidden_channels, n_layers=n_layers)
        self._zero_init_last()
        self.register_buffer("y_mean", torch.zeros(3))
        self.register_buffer("y_std", torch.ones(3))

    def _zero_init_last(self) -> None:
        last = None
        for m in self.net.fno.modules():
            if isinstance(m, nn.Linear) and m.out_features == 3:
                last = m
            elif isinstance(m, (nn.Conv1d, nn.Conv2d)) and m.out_channels == 3:
                last = m
        if last is None:
            raise RuntimeError("FNOResD2: no 3-output projection layer found to zero-initialise")
        nn.init.zeros_(last.weight)
        if last.bias is not None:
            nn.init.zeros_(last.bias)

    def set_target_stats(self, mean, std) -> None:
        with torch.no_grad():
            self.y_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
            self.y_std.copy_(torch.as_tensor(std, dtype=torch.float32))

    def forward(self, x, phys):
        v0 = _stack(self.prior(phys)).to(x.dtype)
        mean, std = self.y_mean[None, :, None, None], self.y_std[None, :, None, None]
        return v0 + std * self.net(torch.cat([x, (v0 - mean) / std], dim=1))
