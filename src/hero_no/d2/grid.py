"""Structured grids for the two subdomains (shared lateral grid).

Array layout everywhere: (nz, nx), row index = through-thickness, row 0 is the
cell row adjacent to the support/AFL interface in BOTH subdomains; the last
row touches the gas channel/rib (support) or the electrolyte (AFL).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


AFL_REFINE = 4   # AFL rows per lateral cell (revision R1)


@dataclass(frozen=True)
class Grid:
    n: int
    la: float
    W: float = 1.0e-3
    Ls: float = 0.5e-3
    m: int = AFL_REFINE

    @property
    def dx(self) -> float:
        return self.W / self.n

    @property
    def dzs(self) -> float:
        return self.Ls / self.n

    @property
    def nza(self) -> int:
        return self.m * self.n

    @property
    def dza(self) -> float:
        return self.la / self.nza

    @property
    def xc(self) -> np.ndarray:
        return (np.arange(self.n) + 0.5) * self.dx

    @property
    def zs(self) -> np.ndarray:
        """Cell-centre height above the interface in the support."""
        return (np.arange(self.n) + 0.5) * self.dzs

    @property
    def sa(self) -> np.ndarray:
        """Cell-centre depth below the interface in the AFL."""
        return (np.arange(self.nza) + 0.5) * self.dza


def channel_fraction(grid: Grid, rib_frac: float) -> np.ndarray:
    """Fraction of each top face of the support that is open channel.

    The rib covers x in [0, rib_frac*W]; faces cut by the rib edge get a
    partial weight so the open length is exact at every resolution."""
    lo = np.arange(grid.n) * grid.dx
    hi = lo + grid.dx
    xr = rib_frac * grid.W
    return np.clip((hi - np.maximum(lo, xr)) / grid.dx, 0.0, 1.0)


def cell_average(a: np.ndarray, factor: int, factor_x: int | None = None) -> np.ndarray:
    fx = factor if factor_x is None else factor_x
    *lead, nz, nx = a.shape
    return a.reshape(*lead, nz // factor, factor, nx // fx, fx).mean(axis=(-3, -1))


def line_average(a: np.ndarray, factor: int) -> np.ndarray:
    *lead, nx = a.shape
    return a.reshape(*lead, nx // factor, factor).mean(axis=-1)
