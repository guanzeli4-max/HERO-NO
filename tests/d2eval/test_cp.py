import numpy as np
import pytest

from hero_no.d2eval.cp import cp_quantile, fit_eval, median_bandwidth, pde_weight, repartitions


def _pool(rng, N=640, n=8, het=False):
    sig = np.exp(rng.normal(size=(N, 1, 1))) * np.ones((N, n, n)) if het else np.ones((N, n, n))
    r = np.abs(rng.normal(size=(N, n, n))) * sig
    return r, sig


def _avg_cov(method, seed, alpha=0.1, K=40):
    rng = np.random.default_rng(seed)
    r, sig = _pool(rng, het=True)
    a = rng.normal(size=(len(r), 8))
    P = repartitions(len(r), 320, K=K, seed=0)
    covs = []
    for p in P:
        c, t = p[:320], p[320:]
        extra = {}
        if method in ("sigma_ens", "uqno", "lsci"):
            extra = dict(sig_cal=sig[c], sig_test=sig[t])
        if method == "lsci":
            extra.update(a_cal=a[c], a_test=a[t], h=median_bandwidth(a))
        if method == "pde_weighted":
            w = 1 + np.abs(rng.normal(size=r.shape))
            extra = dict(w_cal=w[c], w_test=w[t])
        covs.append(fit_eval(method, r[c], r[t], alpha, **extra)["cov"])
    return float(np.mean(covs))


@pytest.mark.parametrize("m", ["pooled", "cellwise", "supnorm", "sigma_ens", "pde_weighted", "lsci"])
def test_marginal_validity_on_exchangeable_data(m):
    assert _avg_cov(m, seed=11) >= 0.9 - 0.02


def test_uqno_function_guarantee():
    rng = np.random.default_rng(12)
    r, sig = _pool(rng, het=True)
    P = repartitions(len(r), 320, K=40, seed=0)
    ff = [fit_eval("uqno", r[p[:320]], r[p[320:]], 0.1, sig_cal=sig[p[:320]], sig_test=sig[p[320:]])["func_frac"]
          for p in P]
    assert np.mean(ff) >= 0.9 - 0.02


def test_lsci_localized_quantile_is_finite():
    rng = np.random.default_rng(13)
    r, sig = _pool(rng, het=True)
    a = rng.normal(size=(len(r), 8))
    h = median_bandwidth(a)
    covs = []
    for p in repartitions(len(r), 320, K=5, seed=0):
        c, t = p[:320], p[320:]
        o = fit_eval("lsci", r[c], r[t], 0.1, sig_cal=sig[c], sig_test=sig[t], a_cal=a[c], a_test=a[t], h=h)
        assert o["n_inf"] == 0
        covs.append(o["cov"])
    assert np.mean(covs) >= 0.9 - 0.02


def test_joint_constructions():
    rng = np.random.default_rng(14)
    r = np.abs(rng.normal(size=(640, 3, 8, 8))) * np.array([0.1, 1.0, 10.0])[None, :, None, None]
    c = np.array([0.1, 1.0, 10.0])
    P = repartitions(640, 320, K=40, seed=0)
    for m, lo in (("joint_bonferroni", 0.88), ("joint_max", 0.88)):
        assert np.mean([fit_eval(m, r[p[:320]], r[p[320:]], 0.1, c=c)["cov"] for p in P]) >= lo
    naive = np.mean([fit_eval("joint_naive", r[p[:320]], r[p[320:]], 0.1)["cov"] for p in P])
    assert naive < 0.85                       # three independent 90% bands -> about 0.73 joint


def test_repartitions_reproducible_and_permutations():
    A, B = repartitions(10, 4, K=3, seed=0), repartitions(10, 4, K=3, seed=0)
    assert np.array_equal(A, B) and all(sorted(row) == list(range(10)) for row in A)


def test_sigma_scores_require_sigma():
    r, _ = _pool(np.random.default_rng(15), N=40)
    for m in ("sigma_ens", "uqno", "lsci"):
        with pytest.raises(ValueError, match="sigma"):
            fit_eval(m, r[:20], r[20:], 0.1)


def _pde_args(n=8):
    eta = np.random.default_rng(0).normal(size=(2, n, n)) * 0.01 + 0.1
    return eta, np.ones((2, n, n)), 0.1 * np.ones((2, n, n)), np.array([5e3, 5e3]), np.array([1e-5, 1e-5])


def test_pde_weight_borders_neutral():
    w = pde_weight(*_pde_args(), r_scale=1.0)
    assert np.all(w[:, 0, :] == 1) and np.all(w[:, :, -1] == 1) and np.all(w >= 1)


def test_nonfinite_raises():
    r, _ = _pool(np.random.default_rng(16), N=40)
    bad = r[20:].copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="r_test"):
        fit_eval("pooled", r[:20], bad, 0.1)
    args = list(_pde_args())
    args[0][0, 3, 3] = np.nan
    with pytest.raises(ValueError, match="non-finite PDE weight"):
        pde_weight(*args, r_scale=1.0)


def test_rank_beyond_n_gives_infinite_band():
    assert cp_quantile(np.arange(5.0), 0.05) == np.inf
    r = np.abs(np.random.default_rng(17).normal(size=(10, 4, 4)))
    o = fit_eval("supnorm", r[:5], r[5:], 0.05)
    assert o["cov"] == 1.0 and o["hw"] == np.inf


def test_missing_inputs_raise():
    r, sig = _pool(np.random.default_rng(18), N=40)
    with pytest.raises(ValueError, match="w_cal"):
        fit_eval("pde_weighted", r[:20], r[20:], 0.1)
    with pytest.raises(ValueError, match="a_cal"):
        fit_eval("lsci", r[:20], r[20:], 0.1, sig_cal=sig[:20], sig_test=sig[20:], h=1.0)
    a = np.random.default_rng(1).normal(size=(40, 3))
    with pytest.raises(ValueError, match="bandwidth"):
        fit_eval("lsci", r[:20], r[20:], 0.1, sig_cal=sig[:20], sig_test=sig[20:], a_cal=a[:20], a_test=a[20:], h=0.0)
    with pytest.raises(ValueError, match="c required"):
        fit_eval("joint_max", np.stack([r[:20]] * 3, 1), np.stack([r[20:]] * 3, 1), 0.1)
