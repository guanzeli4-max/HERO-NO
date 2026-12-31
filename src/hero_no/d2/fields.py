"""Resolution-free Gaussian random fields (random Fourier features).

The design choice of the field amplitude has no literature basis and is
stated as such in the paper (spec Sec. 3 rule 2; LC)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_CHUNK = 8192


@dataclass(frozen=True)
class SpectralField:
    omega: np.ndarray   # (K, dim) [rad/m]
    a: np.ndarray       # (K,)
    b: np.ndarray       # (K,)

    def __call__(self, *coords: np.ndarray) -> np.ndarray:
        coords = [np.asarray(c, dtype=float) for c in coords]
        shape = np.broadcast_shapes(*(c.shape for c in coords))
        pts = np.stack([np.broadcast_to(c, shape).ravel() for c in coords], axis=1)
        out = np.empty(pts.shape[0])
        norm = 1.0 / math.sqrt(self.a.size)
        for s in range(0, pts.shape[0], _CHUNK):
            ph = pts[s:s + _CHUNK] @ self.omega.T
            out[s:s + _CHUNK] = (np.cos(ph) @ self.a + np.sin(ph) @ self.b) * norm
        return out.reshape(shape)

    def grid2d(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Field on the tensor grid (z rows, x columns), separable evaluation:
        cos(wx x + wz z) = cos(wx x)cos(wz z) - sin(wx x)sin(wz z)."""
        ax = np.outer(self.omega[:, 0], x)          # (K, nx)
        az = np.outer(self.omega[:, 1], z)          # (K, nz)
        cx, sx, cz, sz = np.cos(ax), np.sin(ax), np.cos(az), np.sin(az)
        a, b = self.a[:, None], self.b[:, None]
        out = (cz.T @ (a * cx) - sz.T @ (a * sx) + cz.T @ (b * sx) + sz.T @ (b * cx))
        return out / math.sqrt(self.a.size)


def make_field(rng: np.random.Generator, ell: float, dim: int, n_modes: int = 256) -> SpectralField:
    return SpectralField(
        omega=rng.normal(0.0, 1.0 / ell, size=(n_modes, dim)),
        a=rng.normal(size=n_modes),
        b=rng.normal(size=n_modes),
    )


def lognormal_map(g: np.ndarray, mean: float, log_std: float, lo: float, hi: float) -> np.ndarray:
    """Positive property with expectation `mean` for a unit-variance field g."""
    return np.clip(mean * np.exp(log_std * g - 0.5 * log_std ** 2), lo, hi)
