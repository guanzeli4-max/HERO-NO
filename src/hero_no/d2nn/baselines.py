"""Baselines on D2: the shipped architectures with 13 input channels (subclasses, code unchanged),
the zero-parameter prior-only model, and the D2 PINN residual (AFL charge balance, exact in D2)."""
from __future__ import annotations

import torch
from torch import nn

from hero_no.baselines.deeponet import DeepONetBaseline
from hero_no.baselines.fno import FNOBaseline
from hero_no.baselines.lno import LNOBaseline
from hero_no.baselines.mlp import MLPBaseline
from hero_no.baselines.pinn import PINNBaseline
from hero_no.baselines.unet import UNetBaseline
from hero_no.d2nn.channels import C_IN
from hero_no.d2nn.layout import C_IN_B, from_b_outputs, to_b_inputs
from hero_no.d2nn.fno_res import FNOResD2
from hero_no.d2nn.heronet import HERONOD2, PriorOnly

MODELS = ("heronet", "prior", "mlp", "unet", "deeponet", "fno", "lno", "pinn", "fno_res")
_BASE = {"mlp": MLPBaseline, "unet": UNetBaseline, "deeponet": DeepONetBaseline, "fno": FNOBaseline,
         "lno": LNOBaseline, "pinn": PINNBaseline}


class _Packed(nn.Module):
    """Adapter: forward(x, phys) -> net(x) for packed-input baselines."""

    def __init__(self, net: nn.Module, pinn: bool = False) -> None:
        super().__init__()
        self.net = net
        self.pinn = pinn

    def forward(self, x, phys=None):
        return self.net(x)


class _PackedB(_Packed):
    """Layout-b adapter: z-concatenated (2n, n) grid with indicator channel; returns layout a."""

    def forward(self, x, phys=None):
        return from_b_outputs(self.net(to_b_inputs(x)))


def build(name: str, layout: str = "a", **kw) -> nn.Module:
    if layout not in ("a", "b"):
        raise ValueError(f"layout must be 'a' or 'b', got {layout!r}")
    if name == "heronet":
        return HERONOD2(layout=layout, **kw)
    if name == "prior":
        return PriorOnly(**kw)
    if name == "fno_res":
        if layout != "a":
            raise ValueError("fno_res is defined for layout 'a' only")
        return FNOResD2(**kw)
    c = C_IN if layout == "a" else C_IN_B
    cls = type(f"D2{_BASE[name].__name__}", (_BASE[name],), {"INPUT_CHANNELS": c})
    wrap = _Packed if layout == "a" else _PackedB
    return wrap(cls(**kw), pinn=(name == "pinn"))


def is_pinn(model: nn.Module) -> bool:
    return isinstance(model, _Packed) and model.pinn


def _hm(a, b):
    return 2 * a * b / (a + b)


def afl_residual(eta, jt, sigma, J, la, W: float = 1e-3):
    B, n, _ = eta.shape
    dx = W / n
    ds = (la / n)[:, None, None]
    sx_p, sx_m = _hm(sigma[:, 1:-1, 1:-1], sigma[:, 1:-1, 2:]), _hm(sigma[:, 1:-1, 1:-1], sigma[:, 1:-1, :-2])
    ss_p, ss_m = _hm(sigma[:, 1:-1, 1:-1], sigma[:, 2:, 1:-1]), _hm(sigma[:, 1:-1, 1:-1], sigma[:, :-2, 1:-1])
    e = eta[:, 1:-1, 1:-1]
    div = (sx_p * (eta[:, 1:-1, 2:] - e) - sx_m * (e - eta[:, 1:-1, :-2])) / dx ** 2 \
        + (ss_p * (eta[:, 2:, 1:-1] - e) - ss_m * (e - eta[:, :-2, 1:-1])) / ds ** 2
    scale = (J / la)[:, None, None]
    return (div - scale * jt[:, 1:-1, 1:-1]) / scale
