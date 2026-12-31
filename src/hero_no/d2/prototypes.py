"""Prototype set for the pre-generation gates (spec 4.7)."""
from __future__ import annotations

import numpy as np

from hero_no.d2.coupled import is_feasible
from hero_no.d2.sampling import SampleSpec, draw_sample

PROTO_SEED0 = 900_000
PROTOTYPE_OVERRIDES: list[dict] = [
    dict(eps_tau_mean=0.03, d_pore=0.5e-6, rib_frac=44 / 64, J=1.2e4, x_in=0.5),   # worst transport; 44/64 = largest snapped ID rib
    dict(eps_tau_mean=0.20, d_pore=1.5e-6, rib_frac=20 / 64, J=1.0e3),            # best transport; 20/64 = smallest snapped ID rib
    dict(i_ref=3.5e9, sigma_mean=0.02, la=20e-6),                             # thin reaction zone
    dict(i_ref=1.0e8, sigma_mean=0.3, la=5e-6),                               # broad reaction zone
    dict(T=973.0, J=1.2e4),
    dict(T=1123.0, x_in=0.97),
    dict(log_std=0.3, ell=50e-6),                                             # roughest field
    dict(log_std=0.1, ell=300e-6),                                            # smoothest field
]


def _largest_feasible_J(seed: int, ov: dict) -> float | None:
    best = None
    for J in np.linspace(1.0e3, 1.2e4, 23):
        if is_feasible(draw_sample(seed, **{**ov, "J": float(J)}))[0]:
            best = float(J)
    return best


def prototype_specs() -> tuple[list[SampleSpec], list[str]]:
    specs, notes = [], []
    seed = PROTO_SEED0
    while len(specs) < 8:
        sp = draw_sample(seed)
        if is_feasible(sp)[0]:
            specs.append(sp)
            notes.append("random")
        seed += 1
    for k, ov in enumerate(PROTOTYPE_OVERRIDES):
        s = PROTO_SEED0 + 1000 + k
        sp = draw_sample(s, **ov)
        if is_feasible(sp)[0]:
            specs.append(sp)
            notes.append(f"extreme {k}")
            continue
        J = _largest_feasible_J(s, ov)
        if J is None:
            raise RuntimeError(f"extreme prototype {k} infeasible at every J: {ov}")
        specs.append(draw_sample(s, **{**ov, "J": J}))
        notes.append(f"extreme {k}: J reduced from {ov.get('J', sp.J):.0f} to {J:.0f} A/m2 (limiting current)")
    return specs, notes


def field_ratio(within_std: np.ndarray, sample_means: np.ndarray) -> float:
    """G-MAG ratio: median in-sample std / between-sample std of sample means."""
    return float(np.median(within_std) / np.std(sample_means, ddof=1))
