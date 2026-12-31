import numpy as np
import pytest

from hero_no.d2eval.cp import repartitions
from scripts.d2_subgroups import assign, subgroup_coverage, tercile_edges


def test_mondrian_valid_per_group():
    rng = np.random.default_rng(0)
    g = rng.integers(0, 3, size=600)
    s = np.abs(rng.normal(size=600)) * (1 + 2 * g)          # group 2 much harder
    P = repartitions(600, 300, K=40, seed=0)
    out = subgroup_coverage(s, g, P, 300, 0.1)
    assert min(out["mondrian"]["cov_mean"]) >= 0.87
    assert out["marginal"]["worst_group_cov"] < out["mondrian"]["worst_group_cov"]


def test_empty_group_raises():
    s = np.ones(20)
    g = np.zeros(20, dtype=int)
    g[0] = 2
    P = repartitions(20, 10, K=5, seed=0)
    with pytest.raises(ValueError, match="empty group"):
        subgroup_coverage(s, g, P, 10, 0.1)


def test_edges_from_train_only():
    e = tercile_edges(np.arange(9.0))
    assert list(assign(np.array([0.0, 4.0, 8.0]), e)) == [0, 1, 2]


def test_tiny_group_gives_infinite_threshold_not_max_score():
    # group 1 has 3 cal samples at alpha=0.1: rank ceil(4*0.9)=4 > 3 -> q=+inf (all covered, hw=inf)
    s = np.arange(40, dtype=float)
    g = np.zeros(40, dtype=int)
    g[[0, 1, 2]] = 1                    # cal = first 20 positions
    g[[20, 21]] = 1
    g[[10, 11]] = 2                     # keep group 2 non-empty in cal and test
    g[[30, 31]] = 2
    P = np.stack([np.arange(40)] * 2)
    out = subgroup_coverage(s, g, P, 20, 0.1)
    assert out["mondrian"]["cov_mean"][1] == 1.0
    assert np.isinf(out["mondrian"]["hw_mean"][1])
    assert np.isfinite(out["marginal"]["hw_mean"][1])



def test_group_label_outside_range_raises():
    s = np.ones(30)
    g = np.arange(30) % 3
    g[5] = 3
    P = repartitions(30, 15, K=3, seed=0)
    with pytest.raises(ValueError, match="group label"):
        subgroup_coverage(s, g, P, 15, 0.1)


def _res(cells):
    """res[cov][model][target][method] in the schema of subgroup_coverage; Mondrian cov_mean / cov_se set per cell
    (default 0.96 / 0.01: no shortfall), `cells` = {(cov, model, target, group): (cov_mean, cov_se)}."""
    import copy
    from scripts.d2_subgroups import COVARIATES, TARGETS
    s = np.arange(60, dtype=float)
    g = np.arange(60) % 3
    blk = subgroup_coverage(s, g, repartitions(60, 30, K=4, seed=0), 30, 0.05)
    res = {}
    for c in COVARIATES:
        for t in TARGETS:
            o = copy.deepcopy(blk)
            o["mondrian"]["cov_mean"], o["mondrian"]["cov_se"] = [0.96] * 3, [0.01] * 3
            for j in range(3):
                if (c, "heronet", t, j) in cells:
                    o["mondrian"]["cov_mean"][j], o["mondrian"]["cov_se"][j] = cells[(c, "heronet", t, j)]
            res.setdefault(c, {}).setdefault("heronet", {})[t] = o
    return res


def test_shortfall_se_zero_se():
    """(tgt - cm) / s; s = 0 (same coverage in every repartition): -inf without a shortfall, +inf with one."""
    from scripts.d2_subgroups import shortfall_se
    assert shortfall_se(0.95, 1.0, 0.0) == -np.inf                   # infinite band: coverage 1 in every split
    assert shortfall_se(0.95, 0.95, 0.0) == -np.inf
    assert shortfall_se(0.95, 0.9, 0.0) == np.inf
    assert shortfall_se(0.95, 0.94, 0.005) == (0.95 - 0.94) / 0.005   # s > 0: the plain ratio
    assert shortfall_se(0.95, 0.97, 0.01) == (0.95 - 0.97) / 0.01


def test_mondrian_shortfall_text_zero_se():
    """The md sentence stays well-formed with SE 0 cells: inf is written as 'inf' (no division), and the count of
    SE-0 cells is stated; without SE-0 cells the sentence is the plain one."""
    from scripts.d2_subgroups import mondrian_shortfall
    one = ("eps_tau", "heronet", "eta", 1)
    # an infinite band (coverage 1 in every repartition, SE 0) and no cell below the target
    txt = mondrian_shortfall(_res({one: (1.0, 0.0)}), 0.95, ("heronet",))
    assert txt == ("No Mondrian group mean coverage is below 0.95 (all 48 group cells). Cells with Monte Carlo SE 0 "
                   "(the same coverage in every repartition): 1; such a cell counts as a shortfall of inf SE if its "
                   "mean coverage is below the target and as no shortfall otherwise.")
    # SE 0 below the target: the largest shortfall is inf SE
    txt = mondrian_shortfall(_res({one: (1.0, 0.0), ("T", "heronet", "jt", 2): (0.9, 0.0),
                                   ("la", "heronet", "x_h2", 0): (0.94, 0.005)}), 0.95, ("heronet",))
    assert txt.startswith("2 of 48 Mondrian group cells have a mean coverage below 0.95; the largest shortfall is inf "
                          "SE (T, HERO-NO, jt, group high: 0.9000, SE 0.0000). Cells with Monte Carlo SE 0 (the same "
                          "coverage in every repartition): 2;")
    # no SE-0 cell: the sentence of the original code, unchanged
    txt = mondrian_shortfall(_res({("la", "heronet", "x_h2", 0): (0.94, 0.005)}), 0.95, ("heronet",))
    assert txt == ("1 of 48 Mondrian group cells have a mean coverage below 0.95; the largest shortfall is 2.00 SE "
                   "(la, HERO-NO, x_h2, group low: 0.9400, SE 0.0050).")


def test_n_inf_and_se_recorded():
    s = np.arange(40, dtype=float)
    g = np.zeros(40, dtype=int)
    g[[0, 1, 2, 20, 21]] = 1
    g[[10, 11, 30, 31]] = 2
    P = np.stack([np.arange(40)] * 2)
    out = subgroup_coverage(s, g, P, 20, 0.1)
    assert out["mondrian"]["n_inf"] == [0, 2, 2]      # groups 1 and 2 have <9 cal samples at alpha=0.1, both reps
    assert out["marginal"]["n_inf"] == [0, 0, 0]
    assert np.allclose(out["mondrian"]["cov_se"], np.array(out["mondrian"]["cov_std"]) / np.sqrt(2))
