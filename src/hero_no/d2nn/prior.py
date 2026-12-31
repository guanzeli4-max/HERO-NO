"""Reduced-order homogenized prior (L0) for D2 (spec 5.4).

Support: isobaric Fickian transport with a uniform effective diffusivity (Bosanquet, sample-mean
eps/tau) on the actual rib geometry, via a precomputed unit-flux solution g(x, z; f) for every rib
fraction f = k/64. AFL: column-wise 1-D solution with the Butler-Volmer kinetics linearized about the
uniform-reaction operating point (the eta at which the column carries the mean current under uniform
reaction), galvanostatic. Differentiable in the K factors."""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
from torch import nn

from hero_no.d2 import physics as ph
from hero_no.d2.grid import Grid, cell_average, channel_fraction
from hero_no.d2.sampling import RIB_GRID
from hero_no.d2nn.dataset import DATA_DIR

W, LS = 1e-3, 0.5e-3
KAPPA_PROFILE = 3.70                                       # max/min ratio of the S1/S2 diffusivity profiles


def kappa_profile(name: str, n: int) -> np.ndarray:
    """Relative support-diffusivity profile (n, n), geometric mean 1; row 0 = interface (z = 0), column 0 = x = 0.

    S1: log-linear in z (depth). S2: one cosine period in x."""
    if name == "S1":
        v = KAPPA_PROFILE ** ((np.arange(n) + 0.5) / n - 0.5)
        return np.repeat(v[:, None], n, axis=1)
    if name == "S2":
        v = KAPPA_PROFILE ** (np.cos(2 * np.pi * (np.arange(n) + 0.5) / n) / 2)
        return np.repeat(v[None, :], n, axis=0)
    raise ValueError(f"unknown diffusivity profile {name!r}")


def _solve_g(n: int, rib_frac: float, kappa: np.ndarray | None = None) -> np.ndarray:
    """FV unit-flux problem on n x n cells; row 0 at the interface.

    kappa (n, n): relative diffusivity per cell; interior faces use the harmonic mean, the channel faces the
    cell value of the last row."""
    g = Grid(n, 10e-6)
    dx, dz = g.dx, g.dzs
    chan = channel_fraction(g, rib_frac)
    if chan.sum() == 0:
        raise ValueError("no channel cells: pure-Neumann problem is singular")
    N = n * n
    idx = np.arange(N).reshape(n, n)
    rows, cols, vals = [], [], []
    diag = np.zeros(N)
    cx, cz = dz / dx, dx / dz
    for a, b, c in ((idx[:, :-1], idx[:, 1:], cx), (idx[:-1, :], idx[1:, :], cz)):
        a, b = a.ravel(), b.ravel()
        if kappa is None:
            cf = np.full(a.size, c)
        else:
            ka, kb = kappa.ravel()[a], kappa.ravel()[b]
            cf = c * 2.0 * ka * kb / (ka + kb)
        rows += [a, b]
        cols += [b, a]
        vals += [-cf, -cf]
        np.add.at(diag, a, cf)
        np.add.at(diag, b, cf)
    diag[idx[-1]] += 2.0 * cz * chan * (1.0 if kappa is None else kappa[-1])                       # Dirichlet g = 0 at the channel faces
    A = sp.csr_matrix((np.concatenate(vals + [diag]),
                       (np.concatenate(rows + [np.arange(N)]), np.concatenate(cols + [np.arange(N)]))), shape=(N, N))
    rhs = np.zeros(N)
    rhs[idx[0]] = dx                                       # unit flux into the AFL through z = 0
    return spla.spsolve(A.tocsc(), rhs).reshape(n, n)


def unit_flux_table(n: int, ks=range(13, 52), n_fine: int = 256, profile: str | None = None) -> np.ndarray:
    ks = list(ks)
    path = DATA_DIR / (f"prior_g_{n}_{n_fine}.npz" if profile is None else f"prior_g_{n}_{n_fine}_{profile}.npz")
    if path.exists():
        z = np.load(path)
        if list(z["ks"]) == ks:
            return z["g"]
    if n_fine % n:
        raise ValueError("n must divide n_fine")
    kap = None if profile is None else kappa_profile(profile, n_fine)
    g = np.stack([cell_average(_solve_g(n_fine, k / RIB_GRID, kap), n_fine // n) for k in ks])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, g=g, ks=np.asarray(ks))
    return g


def _operating_point(ij, y, x_in, b_h, b_w, J, la, iters: int = 30):
    """eta* with l_a S(eta*) = J, S = i*[(y/x_in) e^(eta/b_h) - ((1-y)/(1-x_in)) e^(-eta/b_w)].

    Unrolled, step-limited Newton in float64 (differentiable through autograd); S is monotone in eta."""
    ij, y, x_in, b_h, b_w, J, la = (v.to(torch.float64) for v in (ij, y, x_in, b_h, b_w, J, la))
    a, c = ij * y / x_in, ij * (1 - y) / (1 - x_in)
    target = J / la
    eta = torch.clamp(b_h * torch.log(torch.clamp(target / a, min=1e-12)), -0.5, 1.5)
    for _ in range(iters):
        ea, ec = torch.exp(eta / b_h), torch.exp(-eta / b_w)
        r = a * ea - c * ec - target
        d = a * ea / b_h + c * ec / b_w
        eta = eta - torch.clamp(r / d, -0.1, 0.1)
    return eta


class D2Prior(nn.Module):
    KS = tuple(range(0, RIB_GRID))                         # every rib fraction k/64, k = 0..63 (k = 64 is singular)

    def __init__(self, kappa_D: float = 1.0, d_profile: str | None = None, afl_lin: str = "operating_point",
                 afl_gas: str = "interface") -> None:
        super().__init__()
        if d_profile not in (None, "S1", "S2"):
            raise ValueError(f"d_profile must be None, 'S1' or 'S2', got {d_profile!r}")
        if afl_lin not in ("operating_point", "eta0"):
            raise ValueError(f"afl_lin must be 'operating_point' or 'eta0', got {afl_lin!r}")
        if afl_gas not in ("interface", "inlet"):
            raise ValueError(f"afl_gas must be 'interface' or 'inlet', got {afl_gas!r}")
        self.d_profile, self.afl_lin, self.afl_gas = d_profile, afl_lin, afl_gas
        self.kappa_D = float(kappa_D)        # misspecified-prior ablation: D_eff multiplied by kappa_D
        self._tables: dict[int, torch.Tensor] = {}

    def _table(self, n: int, device) -> torch.Tensor:
        if n not in self._tables:
            self._tables[n] = torch.from_numpy(unit_flux_table(n, ks=self.KS, profile=self.d_profile)).float()
        return self._tables[n].to(device)

    def forward(self, phys: dict, K: dict | None = None) -> dict:
        et, sig, lam = phys["eps_tau"], phys["sigma"], phys["lam"]
        B, n, _ = et.shape
        dev, dt = et.device, torch.float32
        s = {k: phys[k].to(dev, torch.float64) for k in ("rib_frac", "T", "x_in", "J", "la", "d_pore", "i_ref")}
        kf = s["rib_frac"] * RIB_GRID
        k = torch.round(kf)
        if torch.any((kf - k).abs() > 1e-6):
            raise ValueError("rib fraction is not a multiple of 1/64")
        if torch.any(k < 0) or torch.any(k >= len(self.KS)):
            raise ValueError("rib fraction outside [0, 63/64]")
        one = torch.ones(B, device=dev, dtype=torch.float64)
        K = K or {"D_eff": one, "sigma": one, "i_star": one}
        KD, Ks, Ki = (K[q].to(dev, torch.float64) for q in ("D_eff", "sigma", "i_star"))
        T, x_in, J, la = s["T"], s["x_in"], s["J"], s["la"]

        # ---- support ----
        etm = et.to(torch.float64).mean(dim=(1, 2))
        dK = s["d_pore"] / 3.0 * torch.sqrt(8.0 * ph.R_GAS * T / (math.pi * ph.M_H2))
        db = ph.D_BIN_REF * (T / ph.T_REF) ** ph.D_BIN_EXP
        Dbar = self.kappa_D * KD / (1.0 / (etm * dK) + 1.0 / (etm * db))
        A = J * ph.R_GAS * T / (2.0 * ph.F_FARADAY * ph.P_ATM * Dbar)
        g = self._table(n, dev)[k.long()].to(torch.float64)            # (B, n, n)
        x_s = torch.clamp(x_in[:, None, None] - A[:, None, None] * g, 1e-3, 0.999)
        if self.d_profile is None:
            gface = g[:, 0, :] + 0.5 * LS / n
        else:                                                           # half-cell extrapolation at the local kappa
            k0 = torch.from_numpy(kappa_profile(self.d_profile, n)[0]).to(dev, torch.float64)
            gface = g[:, 0, :] + 0.5 * LS / n / k0
        y = torch.clamp(x_in[:, None] - A[:, None] * gface, 1e-3, 0.999)  # (B, n)

        # ---- AFL ----
        b_h = ph.B_H_REF * T / ph.T_REF
        b_w = b_h / ph.BETA
        istar0 = s["i_ref"] * torch.exp(-ph.E_ACT / ph.R_GAS * (1.0 / T - 1.0 / ph.T_REF))
        sj = sig.to(torch.float64).mean(dim=1) * Ks[:, None]            # (B, n)
        ij = istar0[:, None] * lam.to(torch.float64).mean(dim=1) * Ki[:, None]
        xi = x_in[:, None]
        bh, bw = b_h[:, None], b_w[:, None]
        if self.afl_gas == "inlet":
            y = xi.expand(B, n)                       # misspecified: AFL fed the inlet composition
        if self.afl_lin == "eta0":
            kj = ij * ((y / xi) / bh + ((1 - y) / (1 - xi)) / bw)       # pre-revision: linearized at eta = 0
            e0 = -ij * (y / xi - (1 - y) / (1 - xi)) / kj
        else:
            # tangent of S(eta) at the uniform-reaction operating point eta*, where l_a S(eta*) = J
            es = _operating_point(ij, y, xi, bh, bw, J[:, None], la[:, None])
            kj = ij * ((y / xi) / bh * torch.exp(es / bh) + ((1 - y) / (1 - xi)) / bw * torch.exp(-es / bw))
            e0 = es - (J / la)[:, None] / kj
        lamj = torch.sqrt(sj / kj)
        L = la[:, None]
        cj = sj * torch.tanh(L / lamj) / lamj
        eel = (J + (cj * e0).mean(dim=1)) / cj.mean(dim=1)               # (B,)
        edges = torch.arange(n + 1, device=dev, dtype=torch.float64) / n
        sz = edges[None, :, None] * la[:, None, None]                  # (B, n+1, 1) row edges, depth from the interface
        lj = lamj[:, None, :]
        Lb = L[:, :, None]
        # sinh(s/lam)/cosh(L/lam), overflow-safe for s <= L
        S = torch.exp((sz - Lb) / lj) * (1 - torch.exp(-2 * sz / lj)) / (1 + torch.exp(-2 * Lb / lj))
        ratio = lj * (S[:, 1:] - S[:, :-1]) / (la[:, None, None] / n)  # exact row average of cosh(s/lam)/cosh(L/lam)
        eta = e0[:, None, :] + (eel[:, None, None] - e0[:, None, :]) * ratio
        jt = kj[:, None, :] * (eta - e0[:, None, :]) / (J / la)[:, None, None]
        return {"x_s": x_s.to(dt), "eta": eta.to(dt), "jt": jt.to(dt), "eta_el": eel.to(dt)}
