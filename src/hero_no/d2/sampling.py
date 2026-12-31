"""Sample specification (spec Sec. 3) and evaluation of input fields on a grid."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from hero_no.d2.fields import SpectralField, lognormal_map, make_field
from hero_no.d2.grid import AFL_REFINE, Grid, cell_average, channel_fraction


@dataclass(frozen=True)
class Ranges:
    eps_tau_mean: tuple = (0.03, 0.20)        # log-uniform
    clip_eps_tau: tuple = (0.03, 0.20)
    d_pore: tuple = (0.5e-6, 1.5e-6)
    sigma_mean: tuple = (0.02, 0.3)           # log-uniform [S/m]
    clip_sigma: tuple = (0.02, 0.3)
    lam_mean: tuple = (0.5, 2.0)              # log-uniform
    clip_lam: tuple = (0.5, 2.0)
    i_ref: tuple = (1.0e8, 3.5e9)             # log-uniform [A/m^3] at 1073 K
    la: tuple = (5.0e-6, 20.0e-6)
    rib_intervals: tuple = ((0.3, 0.7),)
    T: tuple = (973.0, 1123.0)
    x_in: tuple = (0.50, 0.97)
    J: tuple = (1.0e3, 1.2e4)                 # [A/m^2] = 0.1-1.2 A/cm^2
    ell: tuple = (50e-6, 300e-6)
    log_std: tuple = (0.1, 0.3)
    slope: tuple = (-0.5, 0.5)


ID_RANGES = Ranges()
OOD_RANGES = {
    "ood_epstau": replace(ID_RANGES, eps_tau_mean=(0.02, 0.03), clip_eps_tau=(0.01, 0.03)),
    "ood_T": replace(ID_RANGES, T=(1123.0, 1173.0)),
    "ood_rib": replace(ID_RANGES, rib_intervals=((0.2, 0.3), (0.7, 0.8))),
}


@dataclass(frozen=True)
class SampleSpec:
    seed: int
    T: float
    x_in: float
    J: float
    rib_frac: float
    la: float
    d_pore: float
    i_ref: float
    eps_tau_mean: float
    sigma_mean: float
    lam_mean: float
    log_std: float
    ell: float
    slope_sigma: float
    slope_lam: float
    clip_eps_tau: tuple
    clip_sigma: tuple
    clip_lam: tuple
    f_support: SpectralField = field(repr=False)
    f_sigma: SpectralField = field(repr=False)
    f_lam: SpectralField = field(repr=False)


@dataclass(frozen=True)
class Inputs:
    eps_tau: np.ndarray   # (n, n) support
    sigma: np.ndarray     # (m*n, n) AFL [S/m]
    lam: np.ndarray       # (m*n, n) AFL lambda_TPB / lambda_ref
    chan: np.ndarray      # (n,) open-channel fraction of each top face


REF_N = 1024
RIB_GRID = 64  # rib fraction snapped to multiples of 1/RIB_GRID


@dataclass(frozen=True)
class FineInputs:
    eps_tau: np.ndarray   # (REF_N, REF_N) clipped point values
    sigma: np.ndarray     # (m*REF_N, REF_N)
    lam: np.ndarray       # (m*REF_N, REF_N)


def _u(rng, lo_hi):
    return float(rng.uniform(*lo_hi))


def _lu(rng, lo_hi):
    return float(math.exp(rng.uniform(math.log(lo_hi[0]), math.log(lo_hi[1]))))


def _rib(rng, intervals):
    """Return (value, a, b): the drawn rib fraction and the interval it came from."""
    lengths = np.array([b - a for a, b in intervals])
    u = rng.uniform(0.0, lengths.sum())
    for (a, b), L in zip(intervals, np.cumsum(lengths)):
        if u <= L:
            return a + (b - a) * (1.0 - (L - u) / (b - a)), a, b
    a, b = intervals[-1]
    return b, a, b


def draw_sample(seed: int, ranges: Ranges = ID_RANGES, **overrides) -> SampleSpec:
    """Draw all scalars in a fixed order, apply overrides, then draw fields.

    Overrides never shift the random stream of the other scalars or fields."""
    rng = np.random.default_rng(seed)
    rib_val, rib_a, rib_b = _rib(rng, ranges.rib_intervals)
    s = dict(
        T=_u(rng, ranges.T), x_in=_u(rng, ranges.x_in), J=_u(rng, ranges.J),
        rib_frac=rib_val, la=_u(rng, ranges.la),
        d_pore=_u(rng, ranges.d_pore), i_ref=_lu(rng, ranges.i_ref),
        eps_tau_mean=_lu(rng, ranges.eps_tau_mean), sigma_mean=_lu(rng, ranges.sigma_mean),
        lam_mean=_lu(rng, ranges.lam_mean), log_std=_u(rng, ranges.log_std),
        ell=_u(rng, ranges.ell), slope_sigma=_u(rng, ranges.slope),
        slope_lam=_u(rng, ranges.slope),
    )
    # rib edge on a face of the coarsest solver grid (64, hence of every finer grid),
    # kept inside the interval actually drawn; a rib edge inside a face gives a
    # partial channel weight that changes with the grid and makes the GCI oscillate
    g = RIB_GRID
    s["rib_frac"] = min(max(round(s["rib_frac"] * g) / g, math.ceil(rib_a * g) / g),
                        math.floor(rib_b * g) / g)
    s.update(overrides)
    return SampleSpec(
        seed=seed, **s,
        clip_eps_tau=ranges.clip_eps_tau, clip_sigma=ranges.clip_sigma, clip_lam=ranges.clip_lam,
        f_support=make_field(rng, s["ell"], 2),
        f_sigma=make_field(rng, s["ell"], 1),
        f_lam=make_field(rng, s["ell"], 1),
    )


def _afl_property(f: SpectralField, grid: Grid, mean, log_std, slope, clip):
    lateral = lognormal_map(f(grid.xc), mean, log_std, -np.inf, np.inf)      # (n,)
    ramp = 1.0 + slope * (grid.sa / grid.la - 0.5)                             # (n,)
    return np.clip(ramp[:, None] * lateral[None, :], *clip)


def fine_inputs(spec: SampleSpec, m: int = AFL_REFINE) -> FineInputs:
    g = Grid(REF_N, spec.la, m=m)
    eps_tau = lognormal_map(spec.f_support.grid2d(g.xc, g.zs), spec.eps_tau_mean, spec.log_std,
                            *spec.clip_eps_tau)
    sigma = _afl_property(spec.f_sigma, g, spec.sigma_mean, spec.log_std, spec.slope_sigma, spec.clip_sigma)
    lam = _afl_property(spec.f_lam, g, spec.lam_mean, spec.log_std, spec.slope_lam, spec.clip_lam)
    return FineInputs(eps_tau=eps_tau, sigma=sigma, lam=lam)


def evaluate_inputs(spec: SampleSpec, n: int, fine: FineInputs | None = None,
                    m: int = AFL_REFINE) -> tuple[Grid, Inputs]:
    """Nested cell averages of the clipped point fields (spec Sec. 3 rule 4, revision R1)."""
    if REF_N % n:
        raise ValueError(f"resolution {n} must divide REF_N = {REF_N}")
    fine = fine if fine is not None else fine_inputs(spec, m)
    f = REF_N // n
    grid = Grid(n, spec.la, m=m)
    return grid, Inputs(eps_tau=cell_average(fine.eps_tau, f), sigma=cell_average(fine.sigma, f),
                        lam=cell_average(fine.lam, f), chan=channel_fraction(grid, spec.rib_frac))
