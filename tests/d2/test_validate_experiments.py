import pytest

from hero_no.d2 import physics as ph
from scripts.d2_validate_experiments import fit_eps_tau, limiting_current, rb_ocv

JV = dict(L=1.1e-3, d_pore=1.0e-6, T=1073.0, A=1.1e-4, mT=140e-6 / 60 / 0.022414)


def test_fit_then_predict_round_trip():
    et = fit_eps_tau(2.1e4, 0.34, **JV)
    assert 0.0 < et < 1.0
    assert limiting_current(et, 0.34, **JV) == pytest.approx(2.1e4, rel=1e-8)


def _resistance_sum(et, d, T):
    return 1.0 / (et * ph.d_knudsen(d, T, ph.M_H2)) + 1.0 / (et * ph.d_binary(T))


def test_dgm_limit_close_to_isobaric_for_large_pores():
    et, d, T, L, p0 = 0.1, 1e-4, 1073.0, 1e-3, 0.5
    iso = 2.0 * ph.F_FARADAY * p0 * ph.P_ATM / (ph.R_GAS * T * L * _resistance_sum(et, d, T))
    dgm = limiting_current(et, p0, L=L, d_pore=d, T=T, A=1e-30, mT=1.0)
    assert dgm == pytest.approx(iso, rel=0.02)


def test_rb_matches_linearized_isobaric_for_large_pores():
    et, d, T, L, xh = 0.1, 1e-4, 1073.0, 1e-3, 0.9
    RT = ph.R_GAS * T
    iso = (RT / (2.0 * ph.F_FARADAY)) * RT * L * _resistance_sum(et, d, T) / (2.0 * ph.F_FARADAY * ph.P_ATM) \
        * (1.0 / xh + 1.0 / (1.0 - xh))
    assert rb_ocv(et, L, d, T, xh) == pytest.approx(iso, rel=0.02)
