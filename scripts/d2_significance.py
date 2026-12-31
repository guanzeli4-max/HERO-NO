"""Plan 2b Task 9: paired per-sample significance tests.

Unit of comparison: one sample. Per-sample error = rel_l2_var (||pred - y|| / ||y - mean_x y||, as in
hero_no.d2nn.metrics.field_metrics) of the 5-seed ensemble-mean prediction (prior: its single deterministic seed).
Per (set, pair, field): two-sided Wilcoxon signed-rank (zero_method="wilcox"), median(err_first - err_second) with a
bootstrap percentile 95 % CI (2000 resamples, seed 0), Hodges-Lehmann estimate with a CI on the same resamples,
rank-biserial r, win rate mean(err_first < err_second), relative effects against the reference (second-named) run:
rel_vs_ref = median difference / median err_second and ratio = exp(median log(err_first / err_second)) - 1.
Negative difference = the first-named run has the smaller error.

Family 1 ("main"): heronet vs each of prior, mlp, unet, deeponet, fno, lno, pinn x 3 fields x 5 sets
    (test, test_res128, ood_epstau, ood_T, ood_rib); Holm over the 105 tests. test_res128 reads the CPU predictions
    pred_test_res128_cpu.npz (the GPU 128^2 files are a cuFFT artefact and are never read).
Family 2 ("ablations"): full vs variant pairs (ABL_PAIRS) x 3 fields x 4 sets at 64^2 (test, ood_*); Holm within
    this family only. No 128^2: the family is defined at 64^2. It was fixed while the ablation CPU 128^2
    predictions were incomplete; the md states whether they now exist (missing_res128_cpu), and adding a 128^2
    set would change the family size m.
Seed block: test R^2 mean +- std (ddof=1) over seeds from summary.json, descriptive only (no test with n = 5).

Every seed directory read must contain summary.json (finished run); otherwise this raises.

Round 2 (--runs r2): main family 9 pairs (heronet vs prior, mlp, unet, deeponet, fno, lno, pinn, fno_res; fno_res vs
fno) x 3 fields x 5 sets, m = 135; run labels are resolved to run directories through RUNS (fno -> fno__b18k). The
ablation family (ABL_PAIRS_R2: the R1 pairs plus heronet vs heronet__{S1,S2,T1,T2}), m = 180, uses run directories
verbatim ("fno" is the 12k-step run there). --profile fresh computes the main family only (no ablation family, no
seed block) on the fresh data keys (Profile.key applied to every development data key; train/val stay dev).

Run:  python scripts/d2_significance.py [--profile {dev,fresh}] [--runs {r1,r2}] [--out DIR]
Out:  <out>/significance.{json,md}; <out> defaults to the profile's out_root (dev: outputs/d2eval).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT / "src", _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from hero_no.d2eval.load import FIELDS, PRED_ROOT, load_ensemble  # noqa: E402
from hero_no.d2eval.profiles import DEV, RUNS, get_profile  # noqa: E402
from hero_no.d2eval.stats import holm, median_ratio, paired, per_sample_rel_l2  # noqa: E402
from scripts.d2_collect import CONVENTION  # noqa: E402
from scripts.d2_conformal import jsonable, seeds_of  # noqa: E402

HERO = "heronet"
BASELINES = ("prior", "mlp", "unet", "deeponet", "fno", "lno", "pinn")
MAIN_SETS = ("test", "test_res128", "ood_epstau", "ood_T", "ood_rib")
LOAD_KEY = {"test_res128": "test_res128_cpu"}
RES = {"test_res128": 128}
ABL_SETS = ("test", "ood_epstau", "ood_T", "ood_rib")
ABL_PAIRS_R1 = tuple([(HERO, f"{HERO}__{t}") for t in ("noL1", "noL2", "noL3", "noL4", "nogate", "layoutb", "L0L1")]
                  + [("heronet__misprior", "heronet__misprior_noL2"),
                     ("heronet__misprior", "heronet__misprior_noL3"),
                     (HERO, "heronet__misprior"),
                     ("fno", "fno__layoutb")])
ABL_PAIRS = ABL_PAIRS_R1                     # import surface of round 1
MAIN_PAIRS_R1 = tuple((HERO, b) for b in BASELINES)
MAIN_PAIRS_R2 = tuple([(HERO, b) for b in ("prior", "mlp", "unet", "deeponet", "fno", "lno", "pinn", "fno_res")]
                      + [("fno_res", "fno")])           # labels, resolved through RUNS["r2"]
ABL_PAIRS_R2 = ABL_PAIRS_R1 + tuple((HERO, f"{HERO}__{t}") for t in ("S1", "S2", "T1", "T2"))   # run dirs, verbatim
FAMILIES = {"r1": (MAIN_PAIRS_R1, ABL_PAIRS_R1), "r2": (MAIN_PAIRS_R2, ABL_PAIRS_R2)}
MAIN_LABELS = {k: tuple(RUNS[k]) for k in RUNS}      # model labels of a run map, in order
ALPHA = 0.05
N_BOOT = 2000


def check_finished(run: str, seeds, root=PRED_ROOT) -> None:
    for s in seeds:
        p = Path(root) / run / f"seed_{s}" / "summary.json"
        if not p.exists():
            raise FileNotFoundError(f"{p}: run not finished (no summary.json)")


def resolvers(runs_name: str):
    """(main, ablation) label -> run directory resolvers: the main family resolves labels through RUNS[runs_name]
    (r2: fno -> fno__b18k); the ablation family uses run directories verbatim (fno -> fno, the 12k-step run)."""
    m = RUNS[runs_name]
    return (lambda label: m[label]), (lambda run: run)


def make_err_fn(root=PRED_ROOT, resolve=None, profile=DEV):
    """err_fn(label, set) -> (per-sample errors, index). `resolve` maps a label to its run directory (identity by
    default); the data key of every set goes through profile.key (dev: unchanged)."""
    cache, labels = {}, {}
    resolve = resolve or (lambda r: r)

    def err_fn(label: str, set_: str):
        if (label, set_) in cache:
            return cache[(label, set_)]
        run = resolve(label)
        seeds = seeds_of(run)
        check_finished(run, seeds, root)
        E = load_ensemble(run, profile.key(LOAD_KEY.get(set_, set_)), seeds, root)
        n = RES.get(set_, 64)
        if E.y.shape[-2:] != (n, n):
            raise ValueError(f"{run}/{set_}: grid {E.y.shape[-2:]} != {n}")
        if set_ in labels:
            y0, i0 = labels[set_]
            if not (np.array_equal(E.index, i0) and np.array_equal(E.y, y0)):
                raise ValueError(f"{run}/{set_}: index or labels differ from other runs")
        else:
            labels[set_] = (E.y, E.index)
        cache[(label, set_)] = (per_sample_rel_l2(E.mean, E.y), E.index)
        return cache[(label, set_)]
    return err_fn


def missing_res128_cpu(runs, root=PRED_ROOT) -> list:
    """'<run> seed <s>' for every seed of these runs without pred_test_res128_cpu.npz."""
    return [f"{r} seed {s}" for r in runs for s in seeds_of(r)
            if not (Path(root) / r / f"seed_{s}" / "pred_test_res128_cpu.npz").exists()]


def _default_key(s, a, b, f):
    return f"{s}|{a}|{b}|{f}"


def family(pairs, sets, err_fn, key=_default_key, n_boot: int = N_BOOT) -> dict:
    """Paired tests for every (set, pair, field); Holm over exactly these tests."""
    res = {}
    for s in sets:
        for a, b in pairs:
            ea, ia = err_fn(a, s)
            eb, ib = err_fn(b, s)
            if not np.array_equal(ia, ib):
                raise ValueError(f"{s}: index differs between {a} and {b}")
            for e, r in ((ea, a), (eb, b)):
                if not np.isfinite(e).all():
                    raise ValueError(f"{s}/{r}: non-finite per-sample errors")
            for c, f in enumerate(FIELDS):
                k = key(s, a, b, f)
                if k in res:
                    raise ValueError(f"duplicate key {k}")
                res[k] = {"set": s, "first": a, "second": b, "field": f,
                          **paired(ea[:, c], eb[:, c], n_boot=n_boot, seed=0),
                          "ratio": median_ratio(ea[:, c], eb[:, c])}
    if not res:
        raise ValueError("empty family")
    adj = holm({k: v["p"] for k, v in res.items()})
    for k in res:
        res[k]["p_holm"] = adj[k]
    return {"m": len(res), "results": res}


def seed_block(runs, root=PRED_ROOT) -> dict:
    out = {}
    for run in runs:
        seeds = seeds_of(run)
        check_finished(run, seeds, root)
        r2 = np.array([[json.loads((Path(root) / run / f"seed_{s}" / "summary.json").read_text(encoding="utf-8"))
                        ["metrics"]["test"][f]["r2"] for f in FIELDS] for s in seeds], dtype=np.float64)
        if not np.isfinite(r2).all():
            raise ValueError(f"{run}: non-finite test R^2 in summary.json")
        out[run] = {"seeds": list(seeds), "mean": r2.mean(0).tolist(),
                    "std": r2.std(0, ddof=1).tolist() if len(seeds) > 1 else None}
    return out


# ---------------------------------------------------------------- markdown

def _p(x):
    """md display; raw values stay in the json."""
    if x < 1e-10:
        return "< 1e-10"
    return f"{x:.2e}" if x < 1e-3 else f"{x:.3f}"


def flag(v):
    """'†': Holm-significant, the HL CI excludes 0, the median-of-differences CI covers 0.
    '‡': Holm-significant, but the HL CI covers 0 as well. '' otherwise."""
    if v["p_holm"] >= ALPHA:
        return ""
    hlo, hhi = v["hl_ci95"]
    if hlo <= 0 <= hhi:
        return "‡"
    lo, hi = v["ci95"]
    return "†" if lo <= 0 <= hi else ""


def _row(v, label_cols):
    lo, hi = v["ci95"]
    hlo, hhi = v["hl_ci95"]
    sig = ("yes" + flag(v)) if v["p_holm"] < ALPHA else "no"
    return ("| " + " | ".join(label_cols) + f" | {v['median_a']:.4g} | {v['median_b']:.4g} | "
            f"{v['median_diff']:+.4g} [{lo:+.4g}, {hi:+.4g}] | {v['hodges_lehmann']:+.4g} [{hlo:+.4g}, {hhi:+.4g}] | "
            f"{100 * v['rel_vs_ref']:+.1f} % | {100 * v['ratio']:+.1f} % | "
            f"{v['rank_biserial']:+.3f} | {v['win_rate']:.3f} | {v['n']} | {_p(v['p'])} | {_p(v['p_holm'])} | "
            f"{sig} |")


def split_main(fam):
    """(HERO-NO vs baselines, other pairs) views of the main family; Holm stays over the whole family (m unchanged)."""
    h = {k: v for k, v in fam["results"].items() if v["first"] == HERO}
    o = {k: v for k, v in fam["results"].items() if v["first"] != HERO}
    return {"m": len(h), "results": h}, {"m": len(o), "results": o}


def tally(fam):
    """Per set: Holm-significant tests split by the direction of the signed-rank statistic (rank-biserial sign:
    negative = first-named run has the smaller errors), and the non-significant count."""
    by = {}
    for v in fam["results"].values():
        t = by.setdefault(v["set"], {"first_better": 0, "second_better": 0, "ns": 0})
        if v["p_holm"] >= ALPHA:
            t["ns"] += 1
        elif v["rank_biserial"] < 0:
            t["first_better"] += 1
        else:
            t["second_better"] += 1
    return by


COMMON = "\n\n".join((
          "Per-sample error: rel_l2_var = ‖pred − y‖₂ / ‖y − mean_x y‖₂ per sample and field (the per-sample "
          "quantity whose median is rel_l2_var in hero_no.d2nn.metrics.field_metrics), on the 5-seed ensemble-mean "
          "prediction (prior: single deterministic seed). Difference = err(first) − err(second): **negative = the "
          "first-named run has the smaller error**. The second-named run (baseline or variant) is the reference.",
          "Test: two-sided Wilcoxon signed-rank on the paired per-sample errors (scipy, zero_method=\"wilcox\"). "
          "**The p-values are conditional on the trained 5-seed ensembles: they measure sample-level variability "
          "only and say nothing about whether a difference reproduces under retraining.** For sub-percent effects, "
          "see the seed-level block (test R² mean ± std over seeds). Holm is applied within each family; sig. = "
          "Holm-adjusted p < 0.05. p-values below 1e-10 are shown as \"< 1e-10\" (raw values in significance.json).",
          "Columns: median diff = median of the per-sample differences with a bootstrap percentile 95 % CI (2000 "
          "resamples, seed 0). HL = Hodges–Lehmann estimate (median of the Walsh averages of the differences), the "
          "location estimand of the signed-rank test, with a bootstrap percentile 95 % CI on the same resamples. Both "
          "CIs are marginal (not multiplicity-adjusted), so a CI can exclude 0 while the Holm-adjusted p is ≥ 0.05. "
          "rel. to ref. = median diff / median err(second), i.e. relative to the reference (second-named) run. "
          "ratio = exp(median(log(err(first) / err(second)))) − 1, the median per-sample relative change (scale-free, "
          "bounded below by −100 %). r_rb = matched-pairs rank-biserial correlation (R+ − R−)/(R+ + R−) over the "
          "non-zero differences, the effect size of the signed-rank test (−1 = every non-zero difference favours the "
          "first run); the per-set counts split significant tests by its sign. win = fraction of samples with "
          "err(first) < err(second).",
          "† = Holm-significant; the test's location estimate (HL) CI excludes 0, while the CI of the plain median of "
          "differences (a different estimand) covers 0. ‡ = Holm-significant, but the HL CI covers 0 as well.",
          "The paired test compares typical per-sample relative errors; the pooled R² of main_table.md weights the "
          "large-error samples, so the two can rank two models differently on the same set."))
HDR = ("| median err (first) | median err (second) | median diff [95 % CI] | HL [95 % CI] | rel. to ref. | ratio "
       "| r_rb | win | n | p | p (Holm) | sig. |")


def write_md(main, abl, seeds, missing128, path, main_pairs=MAIN_PAIRS_R1, abl_pairs=ABL_PAIRS_R1, runs_name="r1",
             profile_name="dev", runs_map=None, res128_file="pred_test_res128_cpu.npz"):
    """abl and seeds are None for the fresh profile (main family only)."""
    r2 = runs_name != "r1"
    L = ["# Paired per-sample significance tests (Plan 2b Task 9)", "", CONVENTION, "", COMMON, ""]
    if r2 or profile_name != "dev":
        L += [f"Profile: {profile_name}; runs: {runs_name}. Main-family labels resolve to run directories: "
              + ", ".join(f"{k} → {v}" for k, v in (runs_map or {}).items()) + ".", ""]
    count = (f"{len(main_pairs)} baselines" if not r2 else
             f"{len(main_pairs)} pairs: heronet vs each of the {len(main_pairs) - 1} baselines incl. fno_res, and "
             "fno_res vs fno")
    L += ["## Family 1: HERO-NO vs baselines", "",
          "first = heronet, second = baseline" + ("; in the pair (fno_res, fno) first = fno_res" if r2 else "") + ". "
          f"Holm over the whole family: m = {main['m']} tests "
          f"({count} × 3 fields × {len(MAIN_SETS)} sets). test_res128 uses the CPU 128² predictions "
          f"({res128_file}); the GPU 128² predictions are a cuFFT artefact and are not used. OOD and 128² "
          "sets are tested within each set (paired on the same samples); no exchangeability with the 64² "
          "in-distribution test set is involved.", ""]
    hero, other = split_main(main)
    L += ["Count of tests per set: HERO-NO better / baseline better / not significant (Holm p ≥ 0.05):", "",
          "| set | HERO-NO better | baseline better | n.s. |", "|---|---|---|---|"]
    for s, t in tally(hero).items():
        L.append(f"| {s} | {t['first_better']} | {t['second_better']} | {t['ns']} |")
    L += ["", "| set | baseline | field " + HDR, "|---|---|---" + "|---" * 12 + "|"]
    for v in hero["results"].values():
        L.append(_row(v, [v["set"], v["second"], v["field"]]))
    if other["results"]:
        L += ["", "### FNO-res vs FNO", "",
              f"Pair (fno_res, fno): first = fno_res. {other['m']} tests of the main family (Holm over all "
              f"m = {main['m']}); counted here, not in the HERO-NO tally above. Count of tests per set: FNO-res "
              "lower error / FNO lower error / no significant difference (Holm p ≥ 0.05):", "",
              "| set | FNO-res lower error | FNO lower error | no significant difference |", "|---|---|---|---|"]
        for s, t in tally(other).items():
            L.append(f"| {s} | {t['first_better']} | {t['second_better']} | {t['ns']} |")
        L += ["", "| set | first | second | field " + HDR, "|---|---|---|---" + "|---" * 12 + "|"]
        for v in other["results"].values():
            L.append(_row(v, [v["set"], v["first"], v["second"], v["field"]]))
    if abl is not None:
        L += ["", "## Family 2: ablations (full vs variant)", "",
              f"Separate family, Holm within this family only: m = {abl['m']} tests ({len(abl_pairs)} pairs × 3 fields "
              f"× {len(ABL_SETS)} sets). 64² only (test, ood_epstau, ood_T, ood_rib)"
              + (f": the ablation CPU 128² predictions are incomplete at the time of this run (no "
                 f"pred_test_res128_cpu.npz in: {', '.join(missing128)}), so this family has no 128² set. "
                 if missing128 else "; the family is defined at 64² (no 128² set): it was fixed while the ablation "
                 "CPU 128² predictions were incomplete; they now exist for every run in this family, but adding a 128² "
                 "set would change the family size m, so it is not added. ") + "Pairs: "
              + "; ".join(f"{a} vs {b}" for a, b in abl_pairs) + ". heronet vs heronet__misprior asks whether the "
              "misspecified prior (κ_D = 3.70) hurts the full model; the two misprior_noL* pairs use heronet__misprior "
              "as the full model."
              + (" Run directories are used verbatim in this family (fno = the 12k-step run)." if r2 else ""), ""]
        L += ["Count of tests per set: first (full) better / second (variant) better / not significant:", "",
              "| set | full better | variant better | n.s. |", "|---|---|---|---|"]
        for s, t in tally(abl).items():
            L.append(f"| {s} | {t['first_better']} | {t['second_better']} | {t['ns']} |")
        L += ["", "| set | first | second | field " + HDR, "|---|---|---|---" + "|---" * 12 + "|"]
        for v in abl["results"].values():
            L.append(_row(v, [v["set"], v["first"], v["second"], v["field"]]))
    if seeds is not None:
        L += ["", "## Seed-level block (descriptive)", "",
              "Test R² mean ± std (ddof = 1) over seeds, from each seed's summary.json. No significance test is run "
              "at n = 5 seeds.", "", "| run | seeds | " + " | ".join(f"R² {f}" for f in FIELDS) + " |",
              "|---|---|" + "---|" * len(FIELDS)]
        for run, v in seeds.items():
            cells = [f"{m:.4f}" if v["std"] is None else f"{m:.4f} ± {sd:.4f}"
                     for m, sd in zip(v["mean"], v["std"] or [None] * len(FIELDS))]
            L.append(f"| {run} | {len(v['seeds'])} | " + " | ".join(cells) + " |")
    L.append("")
    Path(path).write_text("\n".join(L), encoding="utf-8")


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="dev", choices=("dev", "fresh"))
    ap.add_argument("--runs", default="r2", choices=("r1", "r2"))
    ap.add_argument("--out", default=None, help="output directory (default: the profile's out_root)")
    a = ap.parse_args(argv)
    a.profile_obj = get_profile(a.profile)
    a.out_dir = Path(a.out) if a.out else a.profile_obj.out_root
    return a


def main(argv=None, root=PRED_ROOT):
    a = parse_args(argv)
    prof, runs_map, out = a.profile_obj, dict(RUNS[a.runs]), a.out_dir
    main_pairs, abl_pairs = FAMILIES[a.runs]
    main_res, abl_res = resolvers(a.runs)
    res128_file = f"pred_{prof.key(LOAD_KEY['test_res128'])}.npz"        # the file actually read
    fam_main = family(main_pairs, MAIN_SETS, make_err_fn(root, main_res, prof),
                      key=lambda s, x, b, f: f"{s}|{b}|{f}" if x == HERO else f"{s}|{x}|{b}|{f}")
    payload = {"profile": prof.name, "runs": runs_map,
               "error": "per-sample rel_l2_var of the seed-ensemble mean",
               "sign": "median_diff = median(err_first - err_second); negative = first-named run better",
               "test": "two-sided Wilcoxon signed-rank, zero_method=wilcox; Holm within each family",
               "n_boot": N_BOOT, "alpha": ALPHA, "test_res128_source": res128_file}
    fam_abl = seeds = missing128 = None
    if prof.name == "dev":
        fam_abl = family(abl_pairs, ABL_SETS, make_err_fn(root, abl_res, prof))
        abl_runs = [r for p in abl_pairs for r in p if r not in runs_map.values()]
        seeds = seed_block([runs_map[m] for m in MAIN_LABELS[a.runs]] + list(dict.fromkeys(abl_runs)), root)
        missing128 = missing_res128_cpu(list(dict.fromkeys(r for p in abl_pairs for r in p)), root)
        payload["ablations_missing_res128_cpu"] = missing128
    hero, other = split_main(fam_main)
    payload["tally_main"] = tally(hero)                 # HERO-NO vs baselines only
    if other["results"]:
        payload["tally_fno_res_vs_fno"] = tally(other)
    if fam_abl is not None:
        payload["tally_ablations"] = tally(fam_abl)
    payload["main"] = fam_main
    if fam_abl is not None:
        payload["ablations"] = fam_abl
        payload["seed_level_test_r2"] = seeds
    out.mkdir(parents=True, exist_ok=True)
    (out / "significance.json").write_text(json.dumps(jsonable(payload), indent=1), encoding="utf-8")
    write_md(fam_main, fam_abl, seeds, missing128, out / "significance.md", main_pairs, abl_pairs, a.runs,
             prof.name, runs_map, res128_file)
    print(f"main m={fam_main['m']}" + (f", ablations m={fam_abl['m']}" if fam_abl else "")
          + f" -> {out / 'significance.md'}")


if __name__ == "__main__":
    main()
