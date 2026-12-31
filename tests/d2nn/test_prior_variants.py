import numpy as np
import pytest
import torch

import hero_no.d2nn.prior as prior
from hero_no.d2 import physics as ph
from hero_no.d2nn.baselines import build
from hero_no.d2nn.heronet import HERONOD2
from hero_no.d2nn.prior import D2Prior, _solve_g, kappa_profile, unit_flux_table
from tests.d2nn.test_prior import _phys


def test_kappa_profile_geometric_mean_one():
    for name in ("S1", "S2"):
        k = kappa_profile(name, 16)
        assert k.shape == (16, 16)
        assert abs(np.log(k).mean()) < 1e-12
    s1, s2 = kappa_profile("S1", 16), kappa_profile("S2", 16)
    assert np.all(s1 == s1[:, :1]) and s1[0, 0] < 1 < s1[-1, 0]
    assert np.all(s2 == s2[:1, :]) and s2[0, 0] > 1


def test_uniform_kappa_scales_g():
    np.testing.assert_allclose(_solve_g(16, 0.5, np.full((16, 16), 2.0)), _solve_g(16, 0.5) / 2, rtol=1e-10)


def test_profile_table_cached_separately():
    base = unit_flux_table(16, ks=[32], n_fine=32)
    g = unit_flux_table(16, ks=[32], n_fine=32, profile="S1")
    assert (prior.DATA_DIR / "prior_g_16_32_S1.npz").exists()
    assert np.abs(g - base).max() > 1e-3 * np.abs(base).max()


def test_default_cache_name_unchanged():
    before = {p.name for p in prior.DATA_DIR.glob("*")} if prior.DATA_DIR.exists() else set()
    (prior.DATA_DIR / "prior_g_16_32.npz").unlink(missing_ok=True)
    unit_flux_table(16, ks=[32], n_fine=32)
    after = {p.name for p in prior.DATA_DIR.glob("*")}
    assert after - (before - {"prior_g_16_32.npz"}) == {"prior_g_16_32.npz"}


def test_profile_prior_scales_with_kd():
    ph_ = _phys(B=1, n=16, J=3e4)
    p = D2Prior(d_profile="S1")
    one = torch.ones(1, dtype=torch.float64)
    K1 = {"D_eff": one, "sigma": one, "i_star": one}
    K2 = {"D_eff": 2 * one, "sigma": one, "i_star": one}
    x_in = ph_["x_in"][0].item()
    d1 = x_in - p(ph_, K1)["x_s"].double()
    d2 = x_in - p(ph_, K2)["x_s"].double()
    assert d1.max() < 0.7
    assert d1.max() > 0.05 and p(ph_, K1)["x_s"].min() > 1e-3
    np.testing.assert_allclose(d2.numpy(), d1.numpy() / 2, rtol=1e-6, atol=1e-7)   # x_s is float32


def test_eta0_matches_pre_revision_formula():
    p = _phys(B=1, n=16, rib=0.0)
    T, x_in, J, la, dp, iref = (p[k][0].item() for k in ("T", "x_in", "J", "la", "d_pore", "i_ref"))
    et = p["eps_tau"][0].double().mean().item()
    Db = 1.0 / (1.0 / (et * ph.d_knudsen(dp, T)) + 1.0 / (et * ph.d_binary(T)))
    A = J * ph.R_GAS * T / (2 * ph.F_FARADAY * ph.P_ATM * Db)
    y = min(max(x_in - A * 0.5e-3, 1e-3), 0.999)
    b_h, b_w = ph.tafel_slopes(T)
    ij = ph.i_star_at(iref, T) * p["lam"][0].double().mean(dim=0).numpy()
    sj = p["sigma"][0].double().mean(dim=0).numpy()
    kj = ij * ((y / x_in) / b_h + ((1 - y) / (1 - x_in)) / b_w)
    e0 = -ij * (y / x_in - (1 - y) / (1 - x_in)) / kj
    lamj = np.sqrt(sj / kj)
    cj = sj * np.tanh(la / lamj) / lamj
    want = (J + (cj * e0).mean()) / cj.mean()
    got = D2Prior(afl_lin="eta0")(p)["eta_el"][0].item()
    assert got == pytest.approx(want, rel=1e-6)


def test_inlet_gas_decouples_afl():
    a, b = _phys(B=1), _phys(B=1)
    b["d_pore"] = b["d_pore"] * 0.2
    pi = D2Prior(afl_gas="inlet")
    oa, ob = pi(a), pi(b)
    assert not torch.allclose(oa["x_s"], ob["x_s"])
    torch.testing.assert_close(oa["eta"], ob["eta"], atol=1e-7, rtol=0)
    torch.testing.assert_close(oa["jt"], ob["jt"], atol=1e-7, rtol=0)
    pd = D2Prior()
    assert not torch.allclose(pd(a)["eta"], pd(b)["eta"], atol=1e-7, rtol=0)


def test_prior_kw_passthrough_and_validation():
    assert HERONOD2(prior_kw={"d_profile": "S2"}).prior.d_profile == "S2"
    build("prior", afl_lin="eta0")
    for kw in ({"d_profile": "S3"}, {"afl_lin": "x"}, {"afl_gas": "x"}):
        with pytest.raises(ValueError):
            D2Prior(**kw)


@pytest.mark.parametrize("name", ["S1", "S2"])
def test_interface_face_extrapolation_is_kappa_aware(monkeypatch, name):
    import math
    n = 16
    p = _phys(B=1, n=n, J=3e4)
    seen = {}
    real = prior._operating_point

    def spy(ij, y, *a, **kw):
        seen["y"] = y.detach().clone()
        return real(ij, y, *a, **kw)

    monkeypatch.setattr(prior, "_operating_point", spy)
    pr = D2Prior(d_profile=name)
    pr(p)
    T, x_in, J, dp = (p[k][0].double() for k in ("T", "x_in", "J", "d_pore"))
    et = p["eps_tau"][0].double().mean()
    dK = dp / 3.0 * torch.sqrt(8.0 * ph.R_GAS * T / (math.pi * ph.M_H2))
    db = ph.D_BIN_REF * (T / ph.T_REF) ** ph.D_BIN_EXP
    Dbar = 1.0 / (1.0 / (et * dK) + 1.0 / (et * db))
    A = J * ph.R_GAS * T / (2.0 * ph.F_FARADAY * ph.P_ATM * Dbar)
    g0 = pr._table(n, "cpu")[32].double()[0]
    k0 = torch.from_numpy(kappa_profile(name, n)[0])
    want = torch.clamp(x_in - A * (g0 + 0.5 * prior.LS / n / k0), 1e-3, 0.999)
    unaware = torch.clamp(x_in - A * (g0 + 0.5 * prior.LS / n), 1e-3, 0.999)
    assert not torch.allclose(want, unaware, atol=1e-9)
    torch.testing.assert_close(seen["y"][0], want, rtol=1e-12, atol=1e-12)
