"""Level 1: K-factor MLP head — multiplicative scalar correction over L0 outputs.

Sits between the L0 analytic backbone and the spectral/spatial NO residuals
(L2-L4). Outputs one K factor per analytic quantity, conditioned on a small
set of sample-level scalars (mean porosity, temperature, partial pressures,
cell current). K is bounded in [1/k_max, k_max] via a tanh + exp
parametrization so it stays strictly positive (physically meaningful for
conductivity, diffusivity, exchange current) and cannot flip sign.

Initialized to output K = 1 for all quantities (zero-init final layer), so
Stage A training begins with L0 unchanged and gradually picks up
material-specific deviation (e.g. Costamagna 2004 YSZ default vs Iwai 2010
8YSZ measurement).

Refs:
  [1]  Millard et al. 2025 — multi-stage SOFC NN (K-factor inspiration)
  [13] PRT-DeepONet 2025  — analytic-residual decomposition
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor, nn


DEFAULT_QUANTITIES: tuple[str, ...] = (
    "sigma_ion",
    "sigma_el",
    "D_H2",
    "D_H2O",
    "k_thermal",
    "i_0",
)


class KFactorHead(nn.Module):
    """Bounded multiplicative correction conditioned on (eps_mean, T, pH2, pH2O, i_cell).

    K = exp(tanh(MLP(z)) * log(k_max))   →   K ∈ [1/k_max, k_max]

    Args:
        n_conditions: Number of conditioning scalars passed in. Default 5
            corresponds to (eps_mean, T, pH2, pH2O, i_cell).
        quantity_names: Names of the L0 quantities to correct. Default 6 above.
            Order is preserved in the output tensor along its last axis.
        hidden_dim: Width of MLP hidden layers.
        n_layers: Total number of Linear transformations in the MLP.
            n_layers=1 is a single linear; n_layers=3 is two hidden layers
            plus output.
        activation: One of {"gelu", "relu", "silu", "tanh"}.
        k_max: Bound on K. Output K ∈ [1/k_max, k_max]. Must be > 1.0.
    """

    _ACTIVATIONS: dict[str, type[nn.Module]] = {
        "gelu": nn.GELU,
        "relu": nn.ReLU,
        "silu": nn.SiLU,
        "tanh": nn.Tanh,
    }

    def __init__(
        self,
        n_conditions: int = 5,
        quantity_names: Sequence[str] | None = None,
        hidden_dim: int = 64,
        n_layers: int = 3,
        activation: str = "gelu",
        k_max: float = 10.0,
        k_bound: str = "tanh_exp",          # A6: tanh_exp|sigmoid|softplus
    ) -> None:
        super().__init__()
        if k_bound not in ("tanh_exp", "sigmoid", "softplus"):
            raise ValueError(f"unknown k_bound '{k_bound}'")
        self.k_bound = k_bound
        if k_max <= 1.0:
            raise ValueError(f"k_max must be > 1.0, got {k_max}")
        if n_conditions < 1:
            raise ValueError(f"n_conditions must be >= 1, got {n_conditions}")

        act_key = activation.lower()
        if act_key not in self._ACTIVATIONS:
            raise ValueError(
                f"Unsupported activation '{activation}'. "
                f"Choose from {sorted(self._ACTIVATIONS)}."
            )

        self.n_conditions = n_conditions
        self.quantity_names = list(quantity_names or DEFAULT_QUANTITIES)
        self.n_quantities = len(self.quantity_names)
        self.k_max = k_max
        self.log_k_max = math.log(k_max)

        self.mlp = self._build_mlp(
            n_in=n_conditions,
            n_out=self.n_quantities,
            hidden=hidden_dim,
            n_layers=n_layers,
            act_cls=self._ACTIVATIONS[act_key],
        )

        # Zero-init the final Linear → output is 0 → tanh(0)=0 → K=exp(0)=1
        # for all conditions at initialization. Stage A starts with L0 unchanged.
        last_linear = next(
            m for m in reversed(list(self.mlp.modules())) if isinstance(m, nn.Linear)
        )
        nn.init.zeros_(last_linear.weight)
        nn.init.zeros_(last_linear.bias)

    @staticmethod
    def _build_mlp(
        n_in: int,
        n_out: int,
        hidden: int,
        n_layers: int,
        act_cls: type[nn.Module],
    ) -> nn.Sequential:
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        if n_layers == 1:
            return nn.Sequential(nn.Linear(n_in, n_out))
        layers: list[nn.Module] = [nn.Linear(n_in, hidden), act_cls()]
        for _ in range(n_layers - 2):
            layers.extend([nn.Linear(hidden, hidden), act_cls()])
        layers.append(nn.Linear(hidden, n_out))
        return nn.Sequential(*layers)

    def forward(self, conditions: Tensor) -> Tensor:
        """
        Args:
            conditions: shape (..., n_conditions). Caller is responsible for
                normalizing each condition to roughly [0, 1] before passing
                in. See :func:`normalize_conditions` for the default helper.

        Returns:
            K factors of shape (..., n_quantities). K ∈ [1/k_max, k_max].
            Unpack with :meth:`as_dict` or index the last axis directly.
        """
        z = self.mlp(conditions)
        kb = getattr(self, "k_bound", "tanh_exp")
        if kb == "tanh_exp":                       # default (PECN-improved)
            log_K = torch.tanh(z) * self.log_k_max
        elif kb == "sigmoid":                      # PECN-style sigmoid bound
            log_K = (2.0 * torch.sigmoid(z) - 1.0) * self.log_k_max
        elif kb == "softplus":                     # softplus-shaped odd map
            sp = torch.nn.functional.softplus
            log_K = torch.tanh(sp(z) - sp(-z)) * self.log_k_max
        else:
            raise ValueError(f"unknown k_bound '{kb}'")
        return torch.exp(log_K)                     # all: zero-init → K=1

    def as_dict(self, K: Tensor) -> dict[str, Tensor]:
        """Unpack the K tensor along the last axis into a {quantity: tensor} dict."""
        return {name: K[..., i] for i, name in enumerate(self.quantity_names)}


def normalize_conditions(
    eps_mean: Tensor,
    T: Tensor,
    pH2: Tensor,
    pH2O: Tensor,
    i_cell: Tensor,
    *,
    eps_range: tuple[float, float] = (0.25, 0.55),
    T_range: tuple[float, float] = (923.0, 1123.0),
    pH2_range: tuple[float, float] = (0.05, 0.95),
    pH2O_range: tuple[float, float] = (0.05, 0.95),
    i_cell_range: tuple[float, float] = (0.05, 1.5),
) -> Tensor:
    """Linearly normalize raw SOFC operating conditions to ~[0, 1] for the MLP.

    Defaults match `configs/data/default.yaml` (T in K; pH2/pH2O as fractions
    of total pressure; i_cell in A/cm^2). Pass tensors of matching units.

    Returns:
        Stacked tensor of shape (..., 5) with column order
        (eps_mean, T, pH2, pH2O, i_cell), each linearly mapped to [0, 1] over
        the given range. Values outside the range are NOT clamped — the head
        can still see modest OOD inputs without clipping artifacts.
    """

    def _norm(x: Tensor, rng: tuple[float, float]) -> Tensor:
        lo, hi = rng
        return (x - lo) / (hi - lo)

    return torch.stack(
        [
            _norm(eps_mean, eps_range),
            _norm(T, T_range),
            _norm(pH2, pH2_range),
            _norm(pH2O, pH2O_range),
            _norm(i_cell, i_cell_range),
        ],
        dim=-1,
    )
