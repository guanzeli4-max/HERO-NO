"""Input packing for the D2 operator (spec 5.1-5.2). Fixed normalization from the sampling
ranges (not from data); identical for every resolution and set; OOD values are not clipped."""
from __future__ import annotations

import math

import numpy as np

IN_NAMES = ("log_eps_tau", "log_sigma", "log_lam", "chan", "x", "z_support", "s_afl",
            "T", "x_in", "J", "la", "d_pore", "log_i_ref")
OUT_NAMES = ("x_h2", "eta", "jt")
C_IN, C_OUT = len(IN_NAMES), len(OUT_NAMES)
LA_REF = 20e-6
LOG_ET = (math.log(0.01), math.log(0.20))          # OOD eps/tau clip 0.01 ... ID clip 0.20
LOG_SIG = (math.log(0.02), math.log(0.30))
LOG_LAM = (math.log(0.5), math.log(2.0))
SCALAR_RANGES = {"T": (973.0, 1123.0), "x_in": (0.50, 0.97), "J": (1.0e3, 1.2e4), "la": (5e-6, 20e-6),
                 "d_pore": (0.5e-6, 1.5e-6), "log_i_ref": (math.log(1e8), math.log(3.5e9))}


def _n(v, lo_hi):
    lo, hi = lo_hi
    return (v - lo) / (hi - lo)


def scalar_vector(scal: dict) -> np.ndarray:
    return np.array([_n(scal["T"], SCALAR_RANGES["T"]), _n(scal["x_in"], SCALAR_RANGES["x_in"]),
                     _n(scal["J"], SCALAR_RANGES["J"]), _n(scal["la"], SCALAR_RANGES["la"]),
                     _n(scal["d_pore"], SCALAR_RANGES["d_pore"]),
                     _n(math.log(scal["i_ref"]), SCALAR_RANGES["log_i_ref"])], dtype=np.float64)


def pack(eps_tau, sigma, lam, chan, scal: dict, la: float, W: float = 1e-3, Ls: float = 0.5e-3) -> np.ndarray:
    n = eps_tau.shape[0]
    c = (np.arange(n) + 0.5) / n
    out = np.empty((C_IN, n, n), dtype=np.float32)
    out[0] = _n(np.log(eps_tau), LOG_ET)
    out[1] = _n(np.log(sigma), LOG_SIG)
    out[2] = _n(np.log(lam), LOG_LAM)
    out[3] = np.broadcast_to(np.asarray(chan, dtype=np.float64)[None, :], (n, n))
    out[4] = c[None, :]
    out[5] = c[:, None]
    out[6] = (c * la / LA_REF)[:, None]
    out[7:] = scalar_vector(scal)[:, None, None]
    return out
