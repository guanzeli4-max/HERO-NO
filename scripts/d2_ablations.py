"""Plan 2b Task 10: ablation / misspecified-prior / layout-b table, data-efficiency table, U-Net sensitivity table.

Per-seed metrics (summary.json["metrics"], one value per seed) are aggregated as mean +- std (ddof 1) over seeds;
a single-seed run (prior, prior__misprior) has std 0. The 128^2 metrics come only from
<run>/seed_<s>/metrics_res128_cpu.json (CPU re-prediction, Task 6c); summary.json["metrics"]["test_res128"] holds
the training-time GPU 128^2 numbers, which are a cuFFT artefact, and is never read.

Ablation table (rows ABL_ROWS; seeds 0-4, prior and prior__misprior seed 0):
  test R^2 and relL2/var per field; eta R^2 on ood_epstau, ood_T, ood_rib; eta R^2 at 128^2 (CPU);
  n_parameters; fixed-split sup-norm conformal half-width per field at alpha = 0.05 (calibrator fitted on the
  cal-split residuals of the seed-ensemble mean, applied to the test split) with its test coverage;
  learned gate gamma per field (summary["gate"], mean +- std over seeds); L1 correction factors
  K_test_mean (D_eff, sigma, i_star; mean +- std over seeds) where summary.json logs them. The main runs
  (heronet, fno, unet, prior) were trained before K logging existed: their K cells are "—" (never imputed).
  Misspecified-prior check: per-seed paired ratios r_s = K_D(misprior variant, seed s) / K_D(same architecture,
  Bruggeman prior, seed s). The two runs of a pair share the seed ids and hence the torch seed of the
  initialization and the seeded DataLoader order (d2_train.py); the pairing is checked (identical seed sets,
  summary["seed"] equal to the directory seed). Reported: mean +- SE (s / sqrt(n)), the seed s.d. s as dispersion,
  the relative deviation of the mean from 1/kappa_D in %, and the paired z = (mean - 1/kappa_D) / SE.
Data efficiency: heronet, fno, unet x n_train in {120, 240, 480} (<model>__n<n>, seeds 0-4) and 960 (main runs,
  seeds 0-4); test R^2 and relL2/var. Equal-steps rule checked: epochs x n_train == 960 x base_epochs
  (150 HERO-NO, 100 baselines); raises otherwise. Disclosed in the md: the subset is the first n of the train
  list, shared by all seeds (seed s.d. excludes subset-sampling variability); val NMSE is normalized by the
  subset's own target std (not comparable across n); the 5-epoch warm-up is 5 x n / batch steps, so the
  schedules are equal in total length but not step-identical in the warm-up / cosine phase.
U-Net sensitivity: 5 tagged configs + main unet (seeds 0-2) as c32_lr1e-3; best_val_nmse mean +- std and test
  metrics; the config with the lowest mean validation NMSE is marked "selected (validation)". Test metrics play
  no role in the selection.

Round 2 (--runs r2): ablation rows ABL_ROWS_R2 = ABL_ROWS + the W1 rows prior__{S1,S2,T1,T2} and
heronet__{S1,S2,T1,T2}; rows are run directories, used verbatim (fno / fno__layoutb stay the 12k-step runs).
Data efficiency DE_RUNS["r2"]: fno and unet at equal 18k optimizer updates (<m>__b18k_n{120,240,480} and <m>__b18k at
n = 960), heronet the R1 runs (already 18k updates); base epochs 150 for every model (BASE_EPOCHS["r2"]).
The U-Net sensitivity table is the round-1 12k protocol in both run maps.

Run:  python scripts/d2_ablations.py [--runs {r1,r2}] [--out DIR]
Out:  <out>/{ablations,data_efficiency,unet_sensitivity}.{json,md}; <out> defaults to outputs/d2eval.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as t_dist

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT / "src", _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from hero_no.d2eval.cp import fit_eval  # noqa: E402
from hero_no.d2eval.load import FIELDS, OUT_ROOT, PRED_ROOT  # noqa: E402
from hero_no.d2eval.profiles import RUNS  # noqa: E402
from scripts.d2_collect import CONVENTION  # noqa: E402
from scripts.d2_conformal import jsonable, pool, seeds_of  # noqa: E402

ALPHA = 0.05
KEYS = ("test", "ood_epstau", "ood_T", "ood_rib", "test_res128")
OOD = ("ood_epstau", "ood_T", "ood_rib")
ABL_ROWS = ("prior", "prior__misprior", "heronet__L0L1", "heronet__noL1", "heronet__noL2", "heronet__noL3",
            "heronet__noL4", "heronet__nogate", "heronet", "heronet__misprior", "heronet__misprior_noL2",
            "heronet__misprior_noL3", "heronet__layoutb", "fno", "fno__layoutb")
ABL_ROWS_R2 = ABL_ROWS + ("prior__S1", "prior__S2", "prior__T1", "prior__T2",
                          "heronet__S1", "heronet__S2", "heronet__T1", "heronet__T2")
ABL_ROWS_BY_RUNS = {"r1": ABL_ROWS, "r2": ABL_ROWS_R2}
KAPPA_D = 3.70
K_KEYS = ("D_eff", "sigma", "i_star")
DE_MODELS = ("heronet", "fno", "unet")
DE_N = (120, 240, 480, 960)
DE_SEEDS = (0, 1, 2, 3, 4)
N_FULL = 960
BASE_EPOCHS = {"r1": {"heronet": 150, "fno": 100, "unet": 100},
               "r2": {"heronet": 150, "fno": 150, "unet": 150}}


def _de_runs_r1(m):
    return {n: (m if n == N_FULL else f"{m}__n{n}") for n in DE_N}


def _de_runs_r2(m):
    if m == "heronet":                                   # R1 heronet runs: 150 epochs x 120 steps = 18k updates
        return _de_runs_r1(m)
    return {n: (f"{m}__b18k" if n == N_FULL else f"{m}__b18k_n{n}") for n in DE_N}


DE_RUNS = {"r1": {m: _de_runs_r1(m) for m in DE_MODELS}, "r2": {m: _de_runs_r2(m) for m in DE_MODELS}}
UNET_CONFIGS = (("c16_lr3e-4", "unet__c16_lr3e-4"), ("c16_lr1e-3", "unet__c16_lr1e-3"),
                ("c32_lr3e-4", "unet__c32_lr3e-4"), ("c32_lr1e-3", "unet"),
                ("c64_lr3e-4", "unet__c64_lr3e-4"), ("c64_lr1e-3", "unet__c64_lr1e-3"))
UNET_SEEDS = (0, 1, 2)
RES128_NOTE = ("128² metrics are from the CPU re-prediction (metrics_res128_cpu.json); the training-time GPU 128² "
               "metrics are a cuFFT artefact and are not used.")
DASH = "—"


def run_seeds(run: str) -> tuple:
    """Seeds of a run in the ablation table: the prior-only model and its variants are deterministic (seed 0)."""
    return seeds_of(run.split("__")[0])


def summaries(run, seeds, root=PRED_ROOT) -> list:
    S = []
    for s in seeds:
        p = Path(root) / run / f"seed_{s}" / "summary.json"
        if not p.exists():
            raise FileNotFoundError(p)
        S.append(json.loads(p.read_text(encoding="utf-8")))
        if S[-1].get("seed", s) != s:
            raise ValueError(f"{p}: summary seed {S[-1]['seed']} differs from the directory seed {s}")
    return S


def _ms(v) -> list:
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0 or not np.isfinite(v).all():
        raise ValueError(f"empty or non-finite values: {v}")
    return [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0]


def seed_table(run, seeds, keys=KEYS, root=PRED_ROOT):
    S = summaries(run, seeds, root)
    cpu128 = []                                           # Task 6c: 128^2 metrics from the CPU re-prediction only
    if "test_res128" in keys:
        for s in seeds:
            q = Path(root) / run / f"seed_{s}" / "metrics_res128_cpu.json"
            if not q.exists():
                raise FileNotFoundError(f"{q} (run scripts/d2_recompute_res128.py after the queue)")
            cpu128.append(json.loads(q.read_text(encoding="utf-8")))
    out = {}
    for k in keys:
        out[k] = {}
        for f in FIELDS:
            out[k][f] = {}
            for met in ("r2", "rel_l2_var"):
                if k == "test_res128":                   # never summary.json["metrics"]["test_res128"] (GPU, invalid)
                    v = [m[f][met] for m in cpu128]
                else:
                    v = [s["metrics"][k][f][met] for s in S]
                out[k][f][met] = _ms(v)
    return out


def _same(S, key, run):
    v = {json.dumps(s.get(key)) for s in S}
    if len(v) != 1:
        raise ValueError(f"{run}: {key} differs between seeds: {v}")
    return S[0].get(key)


def gate_stats(S, run):
    """Per-field gate mean +- std over seeds, or None when no seed logs a gate (models without one)."""
    g = [s.get("gate") or {} for s in S]
    if not any(g):
        return None
    if not all(set(x) == set(FIELDS) for x in g):
        raise ValueError(f"{run}: gate logged for some seeds/fields only: {g}")
    return {f: _ms([x[f] for x in g]) for f in FIELDS}


def k_stats(S, run):
    """K_test_mean mean +- std over seeds, or None when no seed logs it (runs trained before K logging)."""
    k = [s.get("K_test_mean") for s in S]
    if all(x is None for x in k):
        return None
    if any(x is None or set(x) != set(K_KEYS) for x in k):
        raise ValueError(f"{run}: K_test_mean logged for some seeds/keys only: {k}")
    return {c: _ms([x[c] for x in k]) for c in K_KEYS}


def k_d_by_seed(S, seeds):
    """{seed id (str): K_test_mean['D_eff']} or None when K is not logged (k_stats validates completeness)."""
    if all(s.get("K_test_mean") is None for s in S):
        return None
    return {str(sd): s["K_test_mean"]["D_eff"] for sd, s in zip(seeds, S)}


def supnorm_fixed(run, seeds, root=PRED_ROOT, alpha=ALPHA):
    """Fixed-split sup-norm conformal: calibrator from the cal-split residuals of the seed-ensemble mean,
    applied to the test split. Returns (per-field {hw, cov}, cal index, test index)."""
    ec, et, r, _, _, _ = pool(run, root, seeds)
    n_cal = len(ec.index)
    out = {FIELDS[f]: fit_eval("supnorm", r[:n_cal, f], r[n_cal:, f], alpha) for f in range(len(FIELDS))}
    return out, ec.index, et.index


def ablation_table(root=PRED_ROOT, rows=ABL_ROWS):
    T, ref = {}, None
    for run in rows:
        seeds = run_seeds(run)
        S = summaries(run, seeds, root)
        sn, ci, ti = supnorm_fixed(run, seeds, root)
        if ref is None:
            ref = (ci, ti)
        elif not (np.array_equal(ci, ref[0]) and np.array_equal(ti, ref[1])):
            raise ValueError(f"{run}: cal/test index differs from {rows[0]}")
        T[run] = {"seeds": list(seeds), "n_parameters": _same(S, "n_parameters", run),
                  "model_kw": _same(S, "model_kw", run),
                  "n_cal": len(ci), "n_test": len(ti),
                  "metrics": seed_table(run, seeds, KEYS, root), "supnorm_a05": sn,
                  "gate": gate_stats(S, run), "K_test_mean": k_stats(S, run),
                  "K_D_by_seed": k_d_by_seed(S, seeds)}
    return T


def _check_steps(model, n, S, run, ref, runs_name="r1"):
    """Equal optimizer steps vs the 960 run (summaries `ref`): n_train == n, nothing dropped, epochs x n_train ==
    960 x base, and the same batch size and lr as the 960 run (so equal epochs x n_train means equal steps)."""
    for key in ("batch", "lr"):
        a, b = _same(S, key, run), _same(ref, key, f"{run} reference (n = {N_FULL})")
        if not np.isclose(a, b):
            raise ValueError(f"{run}: {key} {a} differs from the n = {N_FULL} run ({b})")
    for s in S:
        if s["n_train"] != n or s.get("dropped_train"):
            raise ValueError(f"{run} seed {s['seed']}: n_train {s['n_train']} (expected {n}), "
                             f"dropped {s.get('dropped_train')}")
        if s["epochs"] * s["n_train"] != N_FULL * BASE_EPOCHS[runs_name][model]:
            raise ValueError(f"{run} seed {s['seed']}: epochs {s['epochs']} x n_train {s['n_train']} "
                             f"!= {N_FULL} x {BASE_EPOCHS[runs_name][model]} (equal-steps rule)")
    return _same(S, "epochs", run)


def data_efficiency(root=PRED_ROOT, runs_name="r1"):
    T = {}
    for m in DE_MODELS:
        T[m] = {}
        ref = summaries(DE_RUNS[runs_name][m][N_FULL], DE_SEEDS, root)
        for n in DE_N:
            run = DE_RUNS[runs_name][m][n]
            S = summaries(run, DE_SEEDS, root)
            T[m][str(n)] = {"run": run, "seeds": list(DE_SEEDS),
                            "epochs": _check_steps(m, n, S, run, ref, runs_name),
                            "lr": _same(S, "lr", run), "batch": _same(S, "batch", run), "best_val_nmse": _ms([s["best_val_nmse"] for s in S]),
                            "metrics": seed_table(run, DE_SEEDS, ("test",), root)}
    return T


def unet_sensitivity(root=PRED_ROOT):
    T = {}
    for cfg, run in UNET_CONFIGS:
        S = summaries(run, UNET_SEEDS, root)
        c, lr = cfg.split("_lr")
        if not np.isclose(_same(S, "lr", run), float(lr)):
            raise ValueError(f"{run}: lr {S[0]['lr']} does not match config {cfg}")
        kw = _same(S, "model_kw", run)
        if kw is not None and kw.get("base_channels") != int(c[1:]):
            raise ValueError(f"{run}: base_channels {kw} does not match config {cfg}")
        T[cfg] = {"run": run, "seeds": list(UNET_SEEDS), "lr": float(lr), "base_channels": int(c[1:]),
                  "n_parameters": _same(S, "n_parameters", run), "epochs": _same(S, "epochs", run),
                  "best_val_nmse": _ms([s["best_val_nmse"] for s in S]),
                  "metrics": seed_table(run, UNET_SEEDS, KEYS, root)}
    # the main unet carries no model_kw: its width is the UNetBaseline default (32); confirm via parameter count
    if T["c32_lr1e-3"]["n_parameters"] != T["c32_lr3e-4"]["n_parameters"]:
        raise ValueError("main unet parameter count differs from the tagged c32 run")
    sel = min(T, key=lambda c: T[c]["best_val_nmse"][0])
    for c in T:
        T[c]["selected_validation"] = c == sel
    return T, sel


# ---------------------------------------------------------------------------------------------- markdown
def _pm(a, d=4):
    return DASH if a is None else (f"{a[0]:.{d}f} ± {a[1]:.{d}f}" if a[1] else f"{a[0]:.{d}f}")


def _e(a):
    return f"{a[0]:.3e} ± {a[1]:.1e}" if a[1] else f"{a[0]:.3e}"


MISPRIOR_PAIRS = (("heronet__misprior", "heronet"), ("heronet__misprior_noL2", "heronet__noL2"),
                  ("heronet__misprior_noL3", "heronet__noL3"))


def misprior_k_ratios(T):
    """Seed-paired K_D ratios r_s = K_D(misprior variant, seed s) / K_D(same architecture, Bruggeman prior, seed s).

    The two runs of a pair use the same seed ids (same torch seed for the initialization and the same seeded data
    order), so the ratio is formed per seed; raises if the seed sets differ. Returns per pair: the per-seed ratios,
    their mean, seed s.d. (ddof 1, dispersion), SE = s.d. / sqrt(n), the relative deviation of the mean from
    1/kappa_D in %, the paired z = (mean - 1/kappa_D) / SE and its two-sided p under t with n - 1 d.f. (the
    reference distribution of this statistic for n paired seeds). All None when either K is not logged."""
    out, tgt = [], 1 / KAPPA_D
    for a, b in MISPRIOR_PAIRS:
        if a not in T or b not in T:
            continue
        ka, kb = T[a]["K_test_mean"], T[b]["K_test_mean"]
        ka, kb = (None if ka is None else ka["D_eff"]), (None if kb is None else kb["D_eff"])
        rec = {"misprior": a, "reference": b, "K_D_misprior": ka, "K_D_reference": kb, "seeds": None,
               "ratio_by_seed": None, "ratio_mean": None, "ratio_sd": None, "ratio_se": None, "n_pairs": None,
               "rel_dev_pct": None, "z_paired": None, "p_t_two_sided": None}
        if ka is not None and kb is not None:
            pa, pb = T[a]["K_D_by_seed"], T[b]["K_D_by_seed"]
            if set(pa) != set(pb):
                raise ValueError(f"{a} / {b}: seed sets differ ({sorted(pa)} vs {sorted(pb)}); ratios not paired")
            seeds = sorted(pa, key=int)
            r = np.array([pa[k] / pb[k] for k in seeds], dtype=np.float64)
            if len(r) < 2 or not np.isfinite(r).all():
                raise ValueError(f"{a} / {b}: need >= 2 finite paired ratios, got {r}")
            m, sd = float(r.mean()), float(r.std(ddof=1))
            se = sd / np.sqrt(len(r))
            z = float((m - tgt) / se) if se > 0 else None          # identical ratios: no paired z
            rec.update(seeds=[int(k) for k in seeds], ratio_by_seed=r.tolist(), ratio_mean=m, ratio_sd=sd,
                       ratio_se=float(se), n_pairs=len(r), rel_dev_pct=100 * (m - tgt) / tgt, z_paired=z,
                       p_t_two_sided=None if z is None else float(2 * t_dist.sf(abs(z), len(r) - 1)))
        out.append(rec)
    return out


def _and(items):
    items = list(items)
    return items[0] if len(items) == 1 else (" and ".join(items) if len(items) == 2
                                             else ", ".join(items[:-1]) + ", and " + items[-1])


def no_l1_rows(T):
    """Rows without an L1 stage: the prior-only family, every non-HERO-NO model, and HERO-NO runs with l1 = False."""
    return [r for r, v in T.items() if r.split("__")[0] != "heronet" or (v["model_kw"] or {}).get("l1") is False]


def ablation_md(T, runs_name="r1"):
    v0 = next(iter(T.values()))
    n_cal, n_test = v0["n_cal"], v0["n_test"]
    sd = np.sqrt(ALPHA * (1 - ALPHA) * (1 / n_test + 1 / (n_cal + 2)))   # Beta(cal) + binomial(test) spread
    L = [f"# Ablations, misspecified prior (κ_D = {KAPPA_D:.2f}) and layout b", "",
         CONVENTION, "",
         "Per-seed metrics, mean ± std (ddof 1) over seeds (5 seeds; " + _and(r for r in T if r.split("__")[0] == "prior")
         + ": 1 deterministic run, no std). relL2/var = ‖ŷ − y‖ / ‖y − mean_x y‖. " + RES128_NOTE
         + (" The fno and fno__layoutb rows are the 12k-update runs (the 18k-update equal-budget fno is fno__b18k, "
            "not a row of this table)." if runs_name != "r1" else ""), "",
         "## Accuracy", "",
         "| run | seeds | params | test R² x_H2 | test R² η | test R² j̃ | relL2/var x_H2 | relL2/var η | "
         "relL2/var j̃ | OOD-εpsτ η R² | OOD-T η R² | OOD-rib η R² | 128² η R² |",
         "| --- " * 13 + "|"]
    for run, v in T.items():
        m = v["metrics"]
        L.append("| " + " | ".join([run, str(len(v["seeds"])), f"{v['n_parameters']:,}"]
                                   + [_pm(m["test"][f]["r2"]) for f in FIELDS]
                                   + [_pm(m["test"][f]["rel_l2_var"]) for f in FIELDS]
                                   + [_pm(m[k]["eta"]["r2"]) for k in OOD]
                                   + [_pm(m["test_res128"]["eta"]["r2"])]) + " |")
    L += ["", f"## Sup-norm conformal half-width (α = {ALPHA}), learned gate and L1 correction", "",
          f"Fixed split: calibrator fitted on the {n_cal} cal-split sup-norm residuals of the seed-ensemble mean "
          f"(prior rows: the single run), applied to the {n_test} test samples; half-width in field units, test "
          f"coverage in parentheses (one fixed split: across random cal/test partitions its s.d. is ≈ {sd:.3f}, conditional-on-cal Beta plus test binomial; the K = 50 repartition coverages are in cp_models_a05). Gate γ and K are "
          "mean ± std over seeds. "
          "K_D = K_test_mean['D_eff'] (test-split mean L1 factor on D_eff). '—' in the γ columns = no gate; "
          "'—' in the K columns = not logged: rows without an L1 stage (" + ", ".join(no_l1_rows(T)) + ") and the main heronet runs,"
          " which were trained before K logging was added (K is not "
          "imputed).", "",
          "| run | hw x_H2 (cov) | hw η (cov) | hw j̃ (cov) | γ x_H2 | γ η | γ j̃ | K_D | K_σ | K_i* |",
          "| --- " * 10 + "|"]
    for run, v in T.items():
        sn, g, k = v["supnorm_a05"], v["gate"], v["K_test_mean"]
        L.append("| " + " | ".join([run] + [f"{sn[f]['hw']:.3e} ({sn[f]['cov']:.3f})" for f in FIELDS]
                                   + [_pm(None if g is None else g[f], 3) for f in FIELDS]
                                   + [_pm(None if k is None else k[c], 3) for c in K_KEYS]) + " |")
    R = misprior_k_ratios(T)
    ref = [T[r["reference"]]["K_test_mean"]["D_eff"][0] for r in R if r["K_D_reference"] is not None]
    km = T["heronet__misprior"]["K_test_mean"]["D_eff"] if "heronet__misprior" in T else None
    L += ["", f"Misspecified prior (κ_D = {KAPPA_D:.2f}): if L1 fully absorbs the factor, K_D(misprior) / "
          f"K_D(same architecture, Bruggeman prior) = 1/{KAPPA_D:.2f} = {1 / KAPPA_D:.3f}."]
    if km is not None and ref:
        L[-1] += (f" The absolute K_D(heronet__misprior) = {_pm(km, 3)} differs from 1/{KAPPA_D:.2f} = "
                  f"{1 / KAPPA_D:.3f} because the correctly specified variants do not learn K_D = 1: their K_D is "
                  f"{min(ref):.2f}–{max(ref):.2f} (paired references below). The comparison is therefore the paired "
                  f"ratio misprior_noLx / noLx against 1/{KAPPA_D:.2f}.")
    L += ["", "Observed: per-seed paired ratios r_s = K_D(misprior variant, seed s) / K_D(reference, seed s); the two "
          "runs of a pair share the seed ids (same torch seed for the initialization, same seeded data order). "
          "Mean ± SE (s/√n) over the n seeds, seed s.d. s as dispersion, relative deviation of the mean from "
          f"1/{KAPPA_D:.2f} and paired z = (mean − 1/{KAPPA_D:.2f}) / SE (two-sided p from t with n − 1 d.f.):", ""]
    for r in R:
        if r["ratio_mean"] is None:
            tail = f"ratio = {DASH} ({r['reference']} K not logged)"
        else:
            tail = (f"paired ratio = {r['ratio_mean']:.4f} ± {r['ratio_se']:.4f} (SE; seed s.d. {r['ratio_sd']:.4f}, "
                    f"n = {r['n_pairs']}, seeds {','.join(map(str, r['seeds']))}). L1 absorbs the factor to within "
                    f"{abs(r['rel_dev_pct']):.1f} % (mean paired ratio {abs(r['rel_dev_pct']):.1f} % "
                    f"{'above' if r['rel_dev_pct'] > 0 else 'below'} 1/{KAPPA_D:.2f}; "
                    + ("paired z undefined, zero seed s.d.)." if r["z_paired"] is None else
                       f"paired z = {r['z_paired']:+.1f}, t{r['n_pairs'] - 1} p = {r['p_t_two_sided']:.2g})."))
        L.append(f"- {r['misprior']}: K_D = {_pm(r['K_D_misprior'], 3)}; {r['reference']}: "
                 f"K_D = {_pm(r['K_D_reference'], 3)}; {tail}")
    return "\n".join(L) + "\n"


def data_efficiency_md(T, runs_name="r1"):
    seeds = ("Seeds 0–2, per-seed metrics mean ± std (ddof 1). n = 960 = the main runs, seeds 0–2. Equal-steps rule: "
             if runs_name == "r1" else
             f"Seeds {DE_SEEDS[0]}–{DE_SEEDS[-1]}, per-seed metrics mean ± std (ddof 1). n = 960 = the main runs of "
             f"each model, seeds {DE_SEEDS[0]}–{DE_SEEDS[-1]}. Equal-steps rule: ")
    base = "base 150 HERO-NO, 100 baselines" if runs_name == "r1" else "base 150 for every model"
    L = ["# Data efficiency (test split)", "", CONVENTION, "",
         seeds +
         f"epochs = base × 960 / n ({base}), i.e. the same number of optimizer steps at "
         "every n; checked from summary.json (epochs × n_train = 960 × base for every run).", "",
         "- Subsets: the training subset of size n is the first n entries of the train list, the same subset for "
         "every seed and model; the seed s.d. therefore covers initialization and data order only and excludes "
         "subset-sampling variability.",
         "- val NMSE (own-subset std): the validation NMSE is normalized by the target std of the n-sample training "
         "subset the run was trained on, so it is comparable between models at the same n but not across n.",
         "- Warm-up: 5 epochs = 5·n/batch optimizer steps, so the total step count is equal at every n but the "
         "warm-up length (and hence the cosine phase) is not step-identical across n.", "",
         "| model | n_train | epochs | run | val NMSE (own-subset std) | test R² x_H2 | test R² η | test R² j̃ | relL2/var x_H2 | "
         "relL2/var η | relL2/var j̃ |", "| --- " * 11 + "|"]
    for m, by_n in T.items():
        for n, v in by_n.items():
            t = v["metrics"]["test"]
            L.append("| " + " | ".join([m, n, str(v["epochs"]), v["run"], _e(v["best_val_nmse"])]
                                       + [_pm(t[f]["r2"]) for f in FIELDS]
                                       + [_pm(t[f]["rel_l2_var"]) for f in FIELDS]) + " |")
    return "\n".join(L) + "\n"


def unet_md(T, sel):
    ep = sorted({v["epochs"] for v in T.values()})
    L = ["# U-Net sensitivity (base channels × learning rate)", "", CONVENTION, "",
         f"Seeds 0–2 per config, {'/'.join(map(str, ep))} epochs, otherwise the Plan 2a defaults. "
         "c32_lr1e-3 = the main `unet` runs "
         "(seeds 0–2). Selection: lowest mean best validation NMSE (validation split only; test metrics play no "
         "role). HERO-NO and FNO hyperparameters were not tuned either: they use the Plan 2a defaults. " + RES128_NOTE,
         "", "| config | params | val NMSE | test R² x_H2 | test R² η | test R² j̃ | relL2/var x_H2 | relL2/var η | "
         "relL2/var j̃ | OOD-εpsτ η R² | OOD-T η R² | OOD-rib η R² | 128² η R² | note |", "| --- " * 14 + "|"]
    for c, v in T.items():
        m = v["metrics"]
        L.append("| " + " | ".join([c, f"{v['n_parameters']:,}", _e(v["best_val_nmse"])]
                                   + [_pm(m["test"][f]["r2"]) for f in FIELDS]
                                   + [_pm(m["test"][f]["rel_l2_var"]) for f in FIELDS]
                                   + [_pm(m[k]["eta"]["r2"]) for k in OOD] + [_pm(m["test_res128"]["eta"]["r2"])]
                                   + ["selected (validation)" if c == sel else ("main unet" if v["run"] == "unet"
                                                                                else "")]) + " |")
    main = next(c for c, v in T.items() if v["run"] == "unet")
    if sel != main:
        a, b = T[sel]["best_val_nmse"], T[main]["best_val_nmse"]
        L += ["", f"Selected {sel} vs main {main}: mean val NMSE {a[0]:.4g} vs {b[0]:.4g} (difference "
              f"{b[0] - a[0]:.2g}; seed std {a[1]:.2g} and {b[1]:.2g})."
              + (" The difference is well within the seed s.d., so the selection is effectively a tie with the main "
                 "config." if abs(b[0] - a[0]) < min(a[1], b[1]) else "")]
    return "\n".join(L) + "\n"


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="r2", choices=("r1", "r2"))
    ap.add_argument("--out", default=None, help="output directory (default: outputs/d2eval)")
    return ap.parse_args(argv)


def main(argv=None, root=PRED_ROOT):
    a = parse_args(argv)
    out = Path(a.out) if a.out else OUT_ROOT
    out.mkdir(parents=True, exist_ok=True)
    abl = ablation_table(root, ABL_ROWS_BY_RUNS[a.runs])
    de = data_efficiency(root, a.runs)
    us, sel = unet_sensitivity(root)
    meta = {"profile": "dev", "runs": dict(RUNS[a.runs])}
    for name, payload, md in (("ablations", {"alpha": ALPHA, "kappa_D": KAPPA_D, "rows": abl,
                                                "misprior_K_D_ratios": misprior_k_ratios(abl)}, ablation_md(abl, a.runs)),
                              ("data_efficiency", {"seeds": list(DE_SEEDS), "table": de}, data_efficiency_md(de, a.runs)),
                              ("unet_sensitivity", {"seeds": list(UNET_SEEDS), "selected_validation": sel,
                                                    "configs": us}, unet_md(us, sel))):
        payload = {**meta, **payload}
        (out / f"{name}.json").write_text(json.dumps(jsonable(payload), indent=1), encoding="utf-8")
        (out / f"{name}.md").write_text(md, encoding="utf-8")
        print(f"wrote {out / name}.{{json,md}}")


if __name__ == "__main__":
    main()
