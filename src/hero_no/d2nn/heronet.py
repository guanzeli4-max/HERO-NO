"""HERO-NO on D2: L0 reduced-order prior x L1 K factors -> L2 spectral -> L3 multiplicative ->
L4 additive FNO, PirateNets-style per-field prior gate (spec 5.4). End-to-end training, no freeze."""
from __future__ import annotations

import torch
from torch import nn

from hero_no.d2nn.channels import OUT_NAMES
from hero_no.d2nn.layout import C_IN_B, from_b_outputs, to_b_inputs, to_b_outputs
from hero_no.d2nn.prior import D2Prior
from hero_no.residual.additive import AdditiveResidual
from hero_no.residual.k_factor import KFactorHead
from hero_no.residual.multiplicative import MultiplicativeResidual
from hero_no.residual.spectral import SpectralResidual

K_NAMES = ("D_eff", "sigma", "i_star")


def _conditions(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([x[:, 0].mean(dim=(1, 2), keepdim=False)[:, None], x[:, 7:13, 0, 0]], dim=1)


def _stack(p: dict) -> torch.Tensor:
    return torch.stack([p["x_s"], p["eta"], p["jt"]], dim=1)


class PriorOnly(nn.Module):
    def __init__(self, kappa_D: float = 1.0, **prior_kw) -> None:
        super().__init__()
        self.prior = D2Prior(kappa_D, **prior_kw)

    def forward(self, x, phys):
        return _stack(self.prior(phys))


class HERONOD2(nn.Module):
    def __init__(self, l1=True, l2=True, l3=True, l4=True, gate=True, modes=12, rank=4,
                 l3_hidden=32, l3_layers=4, l4_hidden=32, k_max=10.0,
                 prior_kappa_D=1.0, prior_kw: dict | None = None, layout="a") -> None:
        super().__init__()
        if layout not in ("a", "b"):
            raise ValueError(f"layout must be 'a' or 'b', got {layout!r}")
        self.layout = layout
        c_aux = 13 if layout == "a" else C_IN_B
        self.prior = D2Prior(prior_kappa_D, **(prior_kw or {}))
        self.k_head = KFactorHead(n_conditions=7, quantity_names=K_NAMES, k_max=k_max) if l1 else None
        self.l2 = SpectralResidual(n_channels=3, modes=modes, rank=rank) if l2 else None
        self.l3 = MultiplicativeResidual(3, c_aux, hidden_channels=l3_hidden, n_layers=l3_layers) if l3 else None
        self.l4 = AdditiveResidual(3, c_aux, n_modes=modes, hidden_channels=l4_hidden) if l4 else None
        self.prior_gate = nn.Parameter(torch.ones(1, 3, 1, 1)) if gate else None

    def prior_fields(self, x, phys):
        if self.k_head is None:
            one = torch.ones(x.shape[0], device=x.device, dtype=torch.float64)
            K = {q: one for q in K_NAMES}
        else:
            K = self.k_head.as_dict(self.k_head(_conditions(x)))
        return _stack(self.prior(phys, K)), K

    def forward(self, x, phys):
        v0, _ = self.prior_fields(x, phys)
        v, xa = v0, x
        if self.layout == "b":
            v, xa = to_b_outputs(v0), to_b_inputs(x)
        if self.l2 is not None:
            v = self.l2(v)
        if self.l3 is not None:
            v = self.l3.forward_aux(v, xa)
        if self.l4 is not None:
            v = self.l4.forward_aux(v, xa)
        if self.layout == "b":
            v = from_b_outputs(v)
        if self.prior_gate is not None:
            v = self.prior_gate * v + (1.0 - self.prior_gate) * v0
        return v

    def gate_values(self) -> dict:
        if self.prior_gate is None:
            return {}
        return dict(zip(OUT_NAMES, self.prior_gate.detach().reshape(-1).tolist()))

    def parameter_breakdown(self) -> dict:
        n = lambda m: 0 if m is None else sum(p.numel() for p in m.parameters())  # noqa: E731
        return {"L1_k": n(self.k_head), "L2": n(self.l2), "L3": n(self.l3), "L4": n(self.l4),
                "gate": 0 if self.prior_gate is None else 3, "total": n(self)}
