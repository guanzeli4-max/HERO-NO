"""Plan 2b Task 7 (R3-3): subgroup and worst-group conformal coverage, marginal vs Mondrian.

Pool and repartitions are those of scripts/d2_conformal.py (cal then test, K = 50, default_rng(0),
n_cal = len(cal)); the thresholds use hero_no.d2eval.cp.cp_quantile (+inf when the split-CP rank exceeds
the group's calibration size, never the max score). Covariates: sample-mean support eps/tau, rib_frac,
l_a, T. eps_tau here is sample_inputs()["eps_tau_mean"], the spatial mean of the 64^2 eps/tau input field, not the
drawn sampling scalar of the same name that defines ood_epstau. The Mondrian shortfall in the md is computed from
the results: max over Mondrian group cells of (1 - alpha - cov_mean) / cov_se; a cell with cov_se = 0 (the same
coverage in every repartition) counts as -inf (no shortfall) if cov_mean >= 1 - alpha and +inf otherwise
(shortfall_se), and the md states the number of such cells. Group edges are the 1/3 and 2/3 quantiles of the TRAINING-split values; groups are
assign(v, edges) = searchsorted(edges, v, side="right") in {0 (low), 1 (mid), 2 (high)}.
Scores: sup-norm of |ensemble mean - y| per field, and joint_max = max_f sup_x r_f / c_f.
  marginal: one threshold from all cal samples; coverage evaluated within each group's test samples.
  mondrian: a threshold per group from that group's cal samples (group-conditional validity).
worst_group_cov = min over groups of the repartition-mean coverage.

Run:  python scripts/d2_subgroups.py [--alphas 0.05,0.10] [--profile {dev,fresh}] [--runs {r1,r2}] [--out DIR]
Out:  <out>/subgroups_a{05,10}.{json,md}  (<out> defaults to the profile's out_root)
Under --profile fresh the pool and its covariates use the fresh ID keys (Profile.key); the tercile edges
always come from the development training split.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT / "src", _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from hero_no.d2eval.cp import cp_quantile, repartitions  # noqa: E402
from hero_no.d2eval.load import FIELDS, PRED_ROOT, c_f, sample_inputs  # noqa: E402
from hero_no.d2eval.profiles import seeds_of  # noqa: E402
from hero_no.d2nn.dataset import DATA_DIR  # noqa: E402
from scripts.d2_conformal import (ID_KEY, K, SEED, add_profile_args, jsonable, load_pools, resolve_args,  # noqa: E402
                                  target_models, train_cond)

MODELS = ("heronet", "fno")
LABEL = {"heronet": "HERO-NO", "fno": "FNO", "fno_res": "FNO-res"}
COVARIATES = {"eps_tau": "eps_tau_mean", "rib_frac": "rib_frac", "la": "la", "T": "T"}
GROUP_NAMES = ("low", "mid", "high")
TARGETS = (*FIELDS, "joint_max")


def tercile_edges(values_train):
    return np.quantile(np.asarray(values_train, dtype=np.float64), [1 / 3, 2 / 3])


def assign(values, edges):
    return np.searchsorted(edges, values, side="right")


def subgroup_coverage(scores, groups, P, n_cal, alpha):
    if not np.isin(groups, (0, 1, 2)).all():
        raise ValueError(f"group label outside {{0, 1, 2}}: {np.unique(groups).tolist()}")
    rows = {"marginal": [], "mondrian": []}
    min_cal, min_test = [], []
    for p in P:
        c, t = p[:n_cal], p[n_cal:]
        gc, gt = groups[c], groups[t]
        for j in range(3):
            if not (gc == j).any() or not (gt == j).any():
                raise ValueError(f"empty group {j} in a repartition")
        min_cal.append(min((gc == j).sum() for j in range(3)))
        min_test.append(min((gt == j).sum() for j in range(3)))
        q = cp_quantile(scores[c], alpha)
        rows["marginal"].append([((scores[t][gt == j] <= q).mean(), q) for j in range(3)])
        row = []
        for j in range(3):
            qj = cp_quantile(scores[c][gc == j], alpha)
            row.append(((scores[t][gt == j] <= qj).mean(), qj))
        rows["mondrian"].append(row)
    out = {}
    for m, r in rows.items():
        a = np.asarray(r, dtype=np.float64)
        cov = a[..., 0]
        sd = cov.std(0, ddof=1)
        out[m] = {"cov_mean": cov.mean(0).tolist(), "cov_std": sd.tolist(), "cov_se": (sd / np.sqrt(len(cov))).tolist(),
                  "n_inf": np.isinf(a[..., 1]).sum(0).astype(int).tolist(),
                  "hw_mean": a[..., 1].mean(0).tolist(), "worst_group_cov": float(cov.mean(0).min()),
                  "min_group_n_cal": int(min(min_cal)), "min_group_n_test": int(min(min_test))}
    return out


def shortfall_se(tgt, cm, s):
    """Shortfall of a group's repartition-mean coverage cm below the target tgt in Monte Carlo s.e. s: (tgt - cm) / s.
    s = 0 means the same coverage in every repartition (e.g. an infinite band: coverage 1 throughout); then the
    limit of the ratio is used: -inf if cm >= tgt (no shortfall), +inf if cm < tgt."""
    if s == 0:
        return -math.inf if cm >= tgt else math.inf
    return (tgt - cm) / s


def mondrian_shortfall(res, tgt, models):
    """md sentence on the Mondrian shortfall: shortfall_se over every Mondrian group cell, the number of cells below
    the target and the largest shortfall ('inf' when it is in a cell with s.e. 0, which the sentence then counts)."""
    short = [(shortfall_se(tgt, cm, s), c, m, t, GROUP_NAMES[g], cm, s)
             for c in COVARIATES for m in models for t in TARGETS
             for g, (cm, s) in enumerate(zip(res[c][m][t]["mondrian"]["cov_mean"],
                                             res[c][m][t]["mondrian"]["cov_se"]))]
    below = [x for x in short if x[5] < tgt]
    zmax = max(short, key=lambda x: x[0])
    if below:
        z = "inf" if math.isinf(zmax[0]) else f"{zmax[0]:.2f}"
        txt = (f"{len(below)} of {len(short)} Mondrian group cells have a mean coverage below {tgt:.2f}; the "
               f"largest shortfall is {z} SE ({zmax[1]}, {LABEL[zmax[2]]}, {zmax[3]}, group "
               f"{zmax[4]}: {zmax[5]:.4f}, SE {zmax[6]:.4f}).")
    else:
        txt = f"No Mondrian group mean coverage is below {tgt:.2f} (all {len(short)} group cells)."
    n0 = sum(x[6] == 0 for x in short)
    if n0:
        txt += (f" Cells with Monte Carlo SE 0 (the same coverage in every repartition): {n0}; such a cell counts as a "
                "shortfall of inf SE if its mean coverage is below the target and as no shortfall otherwise.")
    return txt


def _fmt(x, spec=".4g"):
    return "inf" if np.isinf(x) else format(x, spec)


def _rows(table):
    return [" | ".join(["", *map(str, r), ""]).strip() for r in table]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", default="0.05,0.10")
    add_profile_args(ap)
    args = resolve_args(ap.parse_args(argv))
    prof, runs, out_dir = args.profile_obj, args.runs_map, args.out_dir
    MODELS = target_models(args.runs)                # noqa: N806  shadows the module default (r1 list)
    alphas = [float(a) for a in args.alphas.split(",")]
    t0 = time.perf_counter()

    cf = c_f()
    hero, R = load_pools(MODELS, PRED_ROOT, lambda run: seeds_of(run), runs,
                         (prof.key("cal"), prof.key("test")))
    idx, n_cal = hero["index"], hero["n_cal"]
    N = len(idx)
    P = repartitions(N, n_cal, K=K, seed=SEED)

    _, tr_idx = train_cond(DATA_DIR)
    d_tr, d_pool = sample_inputs("train", tr_idx, data_dir=DATA_DIR), sample_inputs(prof.key(ID_KEY), idx, data_dir=DATA_DIR)
    groups, edges, sizes = {}, {}, {}
    for cov, key in COVARIATES.items():
        v_tr, v = d_tr[key], d_pool[key]
        if not (np.isfinite(v_tr).all() and np.isfinite(v).all()):
            raise ValueError(f"non-finite covariate {cov}")
        e = tercile_edges(v_tr)
        g = assign(v, e)
        n_pool = [int((g == j).sum()) for j in range(3)]
        n_train = [int((assign(v_tr, e) == j).sum()) for j in range(3)]
        if min(n_pool) == 0 or min(n_train) == 0:
            raise ValueError(f"covariate {cov}: empty tercile group (edges {e.tolist()}, pool sizes {n_pool}, "
                             f"train sizes {n_train})")
        groups[cov], edges[cov], sizes[cov] = g, e, {"pool": n_pool, "train": n_train}

    scores, joint_share = {}, {}
    for m in MODELS:
        sup = R[m].reshape(N, 3, -1).max(2)                                   # (N, 3) sup-norm per field
        scores[m] = {**{f: sup[:, i] for i, f in enumerate(FIELDS)}, "joint_max": (sup / cf[None, :]).max(1)}
        if not all(np.isfinite(s).all() for s in scores[m].values()):
            raise ValueError(f"{m}: non-finite scores")
        am = (sup / cf[None, :]).argmax(1)                                    # field attaining the joint max
        joint_share[m] = {f: float((am == i).mean()) for i, f in enumerate(FIELDS)}
    print(f"pool N={N} n_cal={n_cal} n_train={len(tr_idx)}", flush=True)
    for cov in COVARIATES:
        print(f"  {cov}: edges {edges[cov].tolist()} pool sizes {sizes[cov]['pool']} train sizes "
              f"{sizes[cov]['train']}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    for alpha in alphas:
        tgt = 1 - alpha
        tag = f"a{int(round(alpha * 100)):02d}"
        res = {cov: {m: {t: subgroup_coverage(scores[m][t], groups[cov], P, n_cal, alpha) for t in TARGETS}
                     for m in MODELS} for cov in COVARIATES}
        meta = {"profile": prof.name, "runs": dict(runs), "alpha": alpha, "target": tgt, "K": K, "seed": SEED, "n_pool": N, "n_cal": int(n_cal),
                "n_test": N - int(n_cal), "c_f": cf.tolist(), "models": list(MODELS),
                "group_names": list(GROUP_NAMES),
                "edges_source": "1/3 and 2/3 quantiles of training-split values; side='right'",
                "edges": {c: e.tolist() for c, e in edges.items()}, "group_sizes": sizes,
                "joint_max_argmax_share": joint_share,
                "quantile": "hero_no.d2eval.cp.cp_quantile (+inf if rank > n)",
                "hw": "threshold q: score units (field units for fields; c_f-normalized for joint_max, "
                      "band of field f = q * c_f)"}
        (out_dir / f"subgroups_{tag}.json").write_text(json.dumps(jsonable({**meta, "results": res}), indent=2),
                                                      encoding="utf-8")
        md = [f"# Subgroup and worst-group coverage, α = {alpha:g} (target {tgt:.2f})", "",
              f"K = {K} repartitions of the pooled cal+test set (n_pool = {N}, n_cal = {n_cal}, n_test = {N - n_cal}; "
              "the repartitions of the conformal tables, seed 0). Coverage = mean ± std (ddof 1) over repartitions of "
              "the fraction of test functions inside the band, within each group. marginal: one threshold from all "
              "calibration samples; Mondrian: one threshold per group from that group's calibration samples "
              "(+inf if the group's calibration set is too small for the rank). worst = lowest group mean coverage. "
              "hw = threshold (field units; joint_max in c_f-normalized units, band of field f = hw·c_f).", "",
              "Group edges are the 1/3 and 2/3 quantiles of the training-split covariate values; "
              "groups low / mid / high via searchsorted(side='right'). eps_tau = spatial mean of the 64² ε/τ input "
              "field per sample (sample_inputs eps_tau_mean), not the drawn sampling scalar of the same name that "
              "defines ood_epstau (cp_target).", "",
              *_rows([["covariate", "edge 1/3", "edge 2/3", "pool n (low, mid, high)", "train n (low, mid, high)"],
                      ["---"] * 5]),
              *_rows([[c, f"{edges[c][0]:.6g}", f"{edges[c][1]:.6g}", ", ".join(map(str, sizes[c]["pool"])),
                       ", ".join(map(str, sizes[c]["train"]))] for c in COVARIATES])]
        rp = sizes["rib_frac"]["pool"]
        md += ["", f"rib_frac takes discrete values (multiples of 1/64), so tied values fall on one side of an edge "
               f"and the three groups need not be equal in size; pool group sizes (low, mid, high) = {tuple(rp)}."]
        for cov in COVARIATES:
            md += ["", f"## {cov}", "",
                   *_rows([["model", "target", "method", "cov low", "cov mid", "cov high", "worst",
                            "hw low", "hw mid", "hw high"], ["---"] * 10])]
            for m in MODELS:
                for t in TARGETS:
                    for meth in ("marginal", "mondrian"):
                        o = res[cov][m][t][meth]
                        md += _rows([[LABEL[m], t, meth,
                                      *[f"{a:.4f} ± {s:.4f}" for a, s in zip(o["cov_mean"], o["cov_std"])],
                                      f"{o['worst_group_cov']:.4f}", *[_fmt(h, ".3e") for h in o["hw_mean"]]]])
        md += ["", "Worst-group summary (joint_max):", "",
               *_rows([["covariate", "model", "marginal worst", "Mondrian worst"], ["---"] * 4])]
        for cov in COVARIATES:
            for m in MODELS:
                o = res[cov][m]["joint_max"]
                md += _rows([[cov, LABEL[m], f"{o['marginal']['worst_group_cov']:.4f}",
                              f"{o['mondrian']['worst_group_cov']:.4f}"]])
        mc = min(res[c][m][t]["mondrian"]["min_group_n_cal"] for c in COVARIATES for m in MODELS for t in TARGETS)
        se = np.concatenate([o["cov_se"] for c in COVARIATES for m in MODELS for t in TARGETS
                             for o in res[c][m][t].values()])
        sh_txt = mondrian_shortfall(res, tgt, MODELS)
        md += ["", f"Smallest group calibration set over all repartitions and covariates: {mc}.", "",
               f"Monte Carlo standard error of each mean coverage (cov_std/sqrt(K), K = {K}): "
               f"{se.min():.4f} to {se.max():.4f} over all cells (per-cell values in the json, key cov_se). "
               f"The Mondrian expectation over repartitions is >= 1-alpha in every group. {sh_txt} 'worst' is a "
               "minimum over three noisy estimates.", "",
               "joint_max is dominated by the jt term: the share of pool samples whose joint maximum is attained by "
               "each field is " + "; ".join(
                   f"{LABEL[m]}: " + ", ".join(f"{f} {100 * joint_share[m][f]:.1f}%" for f in FIELDS) for m in MODELS)
               + ". The joint_max rows therefore track the jt rows.", ""]
        tot = sum(sum(o["n_inf"]) for c in COVARIATES for m in MODELS for t in TARGETS
                  for o in res[c][m][t].values())
        if tot > 0:
            md += [f"Infinite thresholds occurred: {tot} (group, repartition, cell) cases had a +inf threshold "
                   "(counted as covered); per-group counts are in the json, key n_inf.", ""]
        else:
            md += ["No group threshold was +inf in any repartition (json key n_inf is all zero).", ""]
        (out_dir / f"subgroups_{tag}.md").write_text("\n".join(md), encoding="utf-8")
        for cov in COVARIATES:
            for m in MODELS:
                o = res[cov][m]["joint_max"]
                print(f"alpha={alpha:g} {cov:8s} {LABEL[m]:8s} joint_max worst: marginal "
                      f"{o['marginal']['worst_group_cov']:.4f}  mondrian {o['mondrian']['worst_group_cov']:.4f}",
                      flush=True)
    print(f"wall time {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
