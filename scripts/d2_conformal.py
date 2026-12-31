"""Plan 2b Task 6: D2 split-conformal tables (coverage notions, score-rule comparison, cross-model,
shift coverage).

Protocol (global constraints, locked): the cal and test predictions of each run are pooled (cal
first, then test); K = 50 random repartitions from numpy.random.default_rng(0), one permutation per
repartition shared across fields, methods and models, n_cal = len(cal). Residuals are absolute
errors of the seed-ensemble mean, r = |yhat - y|. sigma_ens is the per-pixel seed std (ddof 1),
floored at 1e-3 * c_f per field (c_f = training-split std, heronet/seed_0/target_stats.json); the
prior-only model is single-seed and has no sigma_ens.

Tables (per alpha):
  coverage_notions   HERO-NO; pooled / cell-wise / sup-norm per field; joint naive / Bonferroni / max
  cp_methods         HERO-NO; pooled, cellwise, supnorm, sigma_ens, pde_weighted (eta, jt), uqno, lsci
  cp_models          every model; sup-norm per field and joint_max
  cp_shift           calibrator fitted once on the fixed full cal split (64^2), applied to the OOD sets
                     and to test_res128_cpu (residuals at 128^2 of the CPU re-prediction,
                     pred_test_res128_cpu.npz, Task 6c); empirical coverage under shift. Grid effect at
                     128^2 (measured, key test_res128_cpu_block64): the signed 128^2 residual is 2x2
                     block-averaged onto the 64^2 cells (= the block-averaged 128^2 prediction minus the 64^2
                     label, which equals the 2x2 block mean of the 128^2 label) and scored with the same 64^2
                     threshold.
PDE weight: w = 1 + 2 |R| / R_scale with R the AFL charge-balance residual of the predicted eta, jt;
R_scale = nanmedian |R| over the validation-split ensemble of the same run (never in the pool).
LSCI: condition vectors (T, x_in, J, la, d_pore, log i_ref, rib_frac, log eps_tau_mean) standardized
with the training-split mean/std (ddof 0); bandwidth h = median pairwise distance of the standardized
training vectors. eps_tau_mean here is the spatial mean of the 64^2 eps/tau input field (sample_inputs), not the
drawn sampling scalar of the same name that defines ood_epstau.

Run:  python scripts/d2_conformal.py [--models heronet,prior,...] [--alphas 0.05,0.10]
          [--profile {dev,fresh}] [--runs {r1,r2}] [--out DIR]
Out:  <out>/{coverage_notions,cp_methods,cp_models,cp_shift}_a{05,10}.{json,md},
      <out>/repartitions.npz (not committed; regenerated deterministically from seed 0)
      <out> defaults to the profile's out_root (dev: outputs/d2eval, fresh: outputs/d2eval_fresh).
Profiles: dev uses the development data keys; fresh maps every development data key of the ID pool, the
128^2 sets and the OOD sets through Profile.key (train and val stay development keys). Runs: --runs r1 are
the round-1 run directories, r2 the equal-budget round-2 runs; JSON keys are the run labels.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from hero_no.d2eval.cp import afl_res_abs, cp_quantile, fit_eval, median_bandwidth, pde_weight, repartitions  # noqa: E402
from hero_no.d2eval.load import FIELDS, OUT_ROOT, PRED_ROOT, SET_FILE, c_f, load_ensemble, sample_inputs  # noqa: E402
from hero_no.d2eval.profiles import get_profile, get_runs, seeds_of  # noqa: E402
from hero_no.d2nn.dataset import DATA_DIR, valid_indices  # noqa: E402

K = 50
SEED = 0
LAM = 2.0
SIG_FLOOR_REL = 1e-3
MODELS = tuple(get_runs("r1"))      # round-1 labels (import surface for other scripts); the CLI uses --runs
SHIFT_MODELS = ("heronet", "fno")
RES128_KEY = "test_res128_cpu"      # Task 6c: CPU 128^2 predictions; the GPU pred_test_res128.npz is invalid
SHIFT_SETS = ("ood_epstau", "ood_T", "ood_rib", RES128_KEY)
NOTIONS = ("pooled", "cellwise", "supnorm")
JOINT = ("joint_naive", "joint_bonferroni", "joint_max")
METHODS = ("pooled", "cellwise", "supnorm", "sigma_ens", "pde_weighted", "uqno", "lsci")
PDE_FIELDS = (1, 2)
COND = ("T", "x_in", "J", "la", "d_pore", "log_i_ref", "rib_frac", "log_eps_tau_mean")
ID_KEY = "test"                   # any in-distribution key; SET_FILE maps it to d2_id.h5, the file holding
#                                   both the cal and the test samples of the pool (rows chosen by index)
TOL = 1e-12                       # float tolerance for "cov >= 1 - alpha"
SHIFT_LABEL = "empirical coverage under shift (no distribution-free guarantee)"
BLOCK64_KEY = "test_res128_cpu_block64"
EPS_TAU_COND = ("eps_tau_mean in the LSCI condition vector is the spatial mean of the 64² ε/τ input field, not the "
                "drawn sampling scalar of the same name that defines ood_epstau (cp_target).")
RES128_NOTE = ("The 128² rows use the CPU re-prediction (pred_test_res128_cpu.npz); the earlier 128² rows used the "
               "training-time GPU predictions and were invalid: neuralop's SpectralConv leaves the ky = 0 column of "
               "the half spectrum non-Hermitian, and cuFFT's batched C2R transform (torch.fft.irfftn, >= 32 "
               "transforms per call) at 128x128 resolves it differently from the canonical Hermitian projection "
               "computed on the CPU.")
RES128_NOTE_FRESH = ("The 128² rows use CPU inference of the frozen models "
                     "(pred_id_fresh_test_res128_cpu.npz); all fresh-profile inference is on the CPU.")
CAVEAT = ("UQNO and LSCI nonconformity scores are reimplemented within a common split-conformal "
          "harness, holding the base operator, splits and metrics fixed; the original codebases are "
          "not run, and the LSCI band is a kernel-weighted quantile approximation. The numbers are a "
          "controlled score-rule comparison, not a reproduction.")


def shift_models(runs_name):
    """Models of the shift table (fixed calibrator applied to the OOD sets and 128^2)."""
    return ("heronet", "fno", "fno_res") if runs_name == "r2" else ("heronet", "fno")


def target_models(runs_name):
    """Models of d2_conformal_target and d2_subgroups."""
    return shift_models(runs_name)


def add_profile_args(ap):
    ap.add_argument("--profile", default="dev", choices=("dev", "fresh"))
    ap.add_argument("--runs", default="r2", choices=("r1", "r2"))
    ap.add_argument("--out", default=None, help="output directory (default: the profile's out_root)")


def resolve_args(args):
    """Adds profile_obj, runs_map and out_dir (Path) to the parsed namespace."""
    args.profile_obj = get_profile(args.profile)
    args.runs_map = get_runs(args.runs)
    args.out_dir = Path(args.out) if args.out else args.profile_obj.out_root
    return args


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=None, help="comma-separated run labels (default: all of --runs)")
    ap.add_argument("--alphas", default="0.05,0.10")
    add_profile_args(ap)
    args = resolve_args(ap.parse_args(argv))
    args.models = [m for m in (args.models.split(",") if args.models else args.runs_map) if m]
    args.shift_models = shift_models(args.runs)
    return args


def _discover_seeds(run, root, key="cal"):
    s = sorted(int(p.name.split("_")[1]) for p in (Path(root) / run).glob("seed_*")
               if (p / f"pred_{key}.npz").exists())
    if not s:
        raise FileNotFoundError(f"no seed_*/pred_{key}.npz under {Path(root) / run}")
    return tuple(s)


def _floor(std, cf):
    return np.maximum(std, SIG_FLOOR_REL * np.asarray(cf, dtype=np.float64)[None, :, None, None])


def block_mean(a, b=2):
    """b x b block mean over the last two axes (grid n -> n / b)."""
    *lead, h, w = a.shape
    if h % b or w % b:
        raise ValueError(f"grid {h}x{w} not divisible by {b}")
    return a.reshape(*lead, h // b, b, w // b, b).mean(axis=(-3, -1))


def abs_res(e):
    """|ensemble mean - y|; raises on non-finite values."""
    r = np.abs(e.mean - e.y)
    if not np.isfinite(r).all():
        raise ValueError("non-finite residuals")
    return r


_abs_res = abs_res            # backward-compatible alias


def pool(run, root=PRED_ROOT, seeds=None, keys=("cal", "test")):
    """Pool = cal followed by test. Returns (Ens_cal, Ens_test, r, sig | None, yhat, index).
    run: run directory. keys: prediction-file keys of the cal and test parts (("cal_res128",
    "test_res128_cpu") at 128^2; Profile.key of those under the fresh profile)."""
    seeds = _discover_seeds(run, root, keys[0]) if seeds is None else tuple(seeds)
    ec, et = load_ensemble(run, keys[0], seeds, root), load_ensemble(run, keys[1], seeds, root)
    if np.intersect1d(ec.index, et.index).size:
        raise ValueError(f"{run}: cal and test index overlap")
    idx = np.concatenate([ec.index, et.index])
    if len(np.unique(idx)) != len(idx):
        raise ValueError(f"{run}: duplicate sample index in pool")
    yhat = np.concatenate([ec.mean, et.mean])
    r = np.abs(yhat - np.concatenate([ec.y, et.y]))
    if not np.isfinite(r).all():
        raise ValueError(f"{run}: non-finite residuals")
    sig = None if ec.std is None else _floor(np.concatenate([ec.std, et.std]), c_f(root))
    return ec, et, r, sig, yhat, idx


def load_pools(models, root=PRED_ROOT, seeds=seeds_of, runs=None, keys=("cal", "test")):
    """HERO-NO pool (built explicitly from the label "heronet", whatever the order of `models`) plus the
    residuals of every label in `models`. runs: label -> run directory (default: identity); seeds: callable
    run directory -> seeds, or None to discover; keys: prediction-file keys of the cal and test parts.
    Raises on index mismatch."""
    sd = (lambda run: None) if seeds is None else seeds
    rd = (lambda m: m) if runs is None else runs.__getitem__
    ec, et, r, sig, yhat, idx = pool(rd("heronet"), root, sd(rd("heronet")), keys)
    hero = {"r": r, "sig": sig, "yhat": yhat, "index": idx, "n_cal": len(ec.index), "test_index": et.index}
    del ec, et
    R = {}
    for run in models:
        if run == "heronet":
            R[run] = r
            continue
        _, _, rr, _, _, ii = pool(rd(run), root, sd(rd(run)), keys)
        if not np.array_equal(ii, idx):
            raise ValueError(f"{run}: pool index differs from heronet")
        R[run] = rr
    return hero, R


def _cond_raw(key, index, data_dir):
    d = sample_inputs(key, index, data_dir=data_dir)
    A = np.stack([d["T"], d["x_in"], d["J"], d["la"], d["d_pore"], np.log(d["i_ref"]), d["rib_frac"],
                  np.log(d["eps_tau_mean"])], axis=1)
    if not np.isfinite(A).all():
        raise ValueError(f"non-finite condition vector ({key})")
    return A


def train_cond(data_dir=DATA_DIR):
    split = json.loads((Path(data_dir) / "splits_id.json").read_text(encoding="utf-8"))["train"]
    tr = valid_indices(Path(data_dir) / "d2_id.h5", split)[0]
    return _cond_raw("train", tr, data_dir), np.asarray(tr)


def _standardize(A, A_tr):
    mu, sd = A_tr.mean(0), A_tr.std(0)
    if (sd <= 0).any():
        raise ValueError(f"constant condition variable(s) in training split: {np.array(COND)[sd <= 0]}")
    return (A - mu) / sd


def cond_vectors(index_pool, data_dir=DATA_DIR, id_key=ID_KEY):
    """(N, 8) condition vectors standardized with the training-split mean and std. id_key: data key of the
    pool samples (Profile.key(ID_KEY)); the standardization always uses the development training split."""
    A_tr, _ = train_cond(data_dir)
    return _standardize(_cond_raw(id_key, index_pool, data_dir), A_tr)


def pde_weights(run, root, seeds, idx_pool, yhat_pool, data_dir, id_key=ID_KEY):
    ev = load_ensemble(run, "val", seeds, root)
    # indices are rows of the h5 file of their set: compare only when pool and val live in the same file
    # (a fresh pool indexes d2_id_fresh.h5, val indexes d2_id.h5: different index spaces)
    if SET_FILE[id_key] == SET_FILE["val"] and np.intersect1d(ev.index, idx_pool).size:
        raise ValueError("val split overlaps the conformal pool")
    dv = sample_inputs("val", ev.index, data_dir=data_dir)
    r_scale = float(np.nanmedian(afl_res_abs(ev.mean[:, 1], ev.mean[:, 2], dv["sigma"], dv["J"], dv["la"])))
    if not np.isfinite(r_scale) or r_scale <= 0:
        raise ValueError(f"bad R_scale {r_scale}")
    dp = sample_inputs(id_key, idx_pool, data_dir=data_dir)
    w = pde_weight(yhat_pool[:, 1], yhat_pool[:, 2], dp["sigma"], dp["J"], dp["la"], r_scale, LAM)
    return w, r_scale


def _agg(outs, alpha):
    cov = np.array([o["cov"] for o in outs], dtype=np.float64)
    hw = np.array([o["hw"] for o in outs], dtype=np.float64)
    a = {"cov_mean": float(cov.mean()), "cov_std": float(cov.std(ddof=1)) if len(cov) > 1 else None,
         "frac_ge_target": float((cov >= 1 - alpha - TOL).mean()), "n_rep": len(cov),
         "hw_mean": hw.mean(0).tolist(), "hw_std": hw.std(0, ddof=1).tolist() if len(cov) > 1 else None}
    if "func_frac" in outs[0]:
        ff = np.array([o["func_frac"] for o in outs])
        a.update(func_frac_mean=float(ff.mean()), func_frac_std=float(ff.std(ddof=1)) if len(ff) > 1 else None)
    if "n_inf" in outs[0]:
        ni = np.array([o["n_inf"] for o in outs])
        a.update(n_inf_total=int(ni.sum()), n_inf_max=int(ni.max()))
    return a


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return "inf" if x > 0 else ("-inf" if x < 0 else "nan")
    return x


_jsonable = jsonable          # backward-compatible alias


def _f_cov(a):
    s = "" if a["cov_std"] is None else f" ± {a['cov_std']:.4g}"
    return f"{a['cov_mean']:.4g}{s}"


def _f_hw(h):
    if isinstance(h, list):
        return ", ".join(f"{f}: {v:.3e}" for f, v in zip(FIELDS, h))
    return f"{h:.3e}"


def _write(name, alpha, meta, body, md_lines, out_root=OUT_ROOT):
    tag = f"a{int(round(alpha * 100)):02d}"
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / f"{name}_{tag}.json").write_text(json.dumps(_jsonable({**meta, **body}), indent=2),
                                               encoding="utf-8")
    (out_root / f"{name}_{tag}.md").write_text("\n".join(md_lines + ["", f"> {CAVEAT}", ""]), encoding="utf-8")


def _rows(table):
    return [" | ".join(["", *map(str, r), ""]).strip() for r in table]


def _header(cols):
    return _rows([cols, ["---"] * len(cols)])


def main(argv=None):
    args = parse_args(argv)
    prof, runs, out_dir, models = args.profile_obj, args.runs_map, args.out_dir, args.models
    pk = prof.key
    sd_of = lambda m: seeds_of(runs[m])           # noqa: E731  seeds of a label
    res128_note = RES128_NOTE if prof.name == "dev" else RES128_NOTE_FRESH
    alphas = [float(a) for a in args.alphas.split(",")]
    if "heronet" not in models:
        raise ValueError("heronet must be in --models (it defines the pool and the main tables)")
    t0 = time.perf_counter()

    cf = c_f()
    hero, R = load_pools(models, PRED_ROOT, lambda run: seeds_of(run), runs, (pk("cal"), pk("test")))
    idx_ref, n_cal, sig, yhat, test_idx = hero["index"], hero["n_cal"], hero["sig"], hero["yhat"], hero["test_index"]
    N = len(idx_ref)
    P = repartitions(N, n_cal, K=K, seed=SEED)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "repartitions.npz", perm=P, pool_index=idx_ref, n_cal=n_cal)

    w, r_scale = pde_weights(runs["heronet"], PRED_ROOT, sd_of("heronet"), idx_ref, yhat, DATA_DIR, pk(ID_KEY))
    A = cond_vectors(idx_ref, DATA_DIR, pk(ID_KEY))
    A_tr, tr_idx = train_cond(DATA_DIR)
    h = median_bandwidth(_standardize(A_tr, A_tr))
    r = hero["r"]
    # jt: PDE-weighted vs sup-norm (border pixels have w = 1); computed, not assumed
    jt_arg = r[:, 2].reshape(N, -1).argmax(1)
    ii, jj = np.unravel_index(jt_arg, r.shape[-2:])
    n_last = r.shape[-1] - 1
    jt_border_frac = float(((ii == 0) | (ii == n_last) | (jj == 0) | (jj == n_last)).mean())
    sup_jt, sup_jt_w = r[:, 2].reshape(N, -1).max(1), (r[:, 2] / w).reshape(N, -1).max(1)
    print(f"pool N={N} n_cal={n_cal}  R_scale={r_scale:.4e}  h={h:.4f}  n_train={len(tr_idx)}", flush=True)

    meta0 = {"profile": prof.name, "runs": dict(runs), "K": K, "n_cal": int(n_cal), "n_pool": int(N), "c_f": cf.tolist(), "seed": SEED,
             "models_seeds": {m: list(sd_of(m)) for m in models}, "fields": list(FIELDS),
             "sigma_floor": (SIG_FLOOR_REL * cf).tolist(), "residual": "|ensemble mean - y|",
             "repartitions": {"path": f"outputs/{prof.out_root.name}/repartitions.npz", "rng": "numpy default_rng(0)",
                              "one permutation per repartition shared across fields, methods, models": True}}
    gate = {}
    for alpha in alphas:
        tgt = 1 - alpha
        meta = {"alpha": alpha, "target": tgt, **meta0}
        no = {f: {m: [] for m in NOTIONS} for f in FIELDS}
        jo = {m: [] for m in JOINT}
        me = {f: {m: [] for m in METHODS if m != "pde_weighted" or fi in PDE_FIELDS} for fi, f in enumerate(FIELDS)}
        mo = {run: {**{f: [] for f in FIELDS}, "joint_max": []} for run in models}
        n_same = 0                # repartitions where jt pde_weighted and supnorm cover the same test functions
        for p in P:
            c, t = p[:n_cal], p[n_cal:]
            n_same += bool(np.array_equal(sup_jt[t] <= cp_quantile(sup_jt[c], alpha),
                                          sup_jt_w[t] <= cp_quantile(sup_jt_w[c], alpha)))
            for fi, f in enumerate(FIELDS):
                rc, rt = r[c, fi], r[t, fi]
                for m in NOTIONS:
                    o = fit_eval(m, rc, rt, alpha)
                    no[f][m].append(o)
                    me[f][m].append(o)
                sg = dict(sig_cal=sig[c, fi], sig_test=sig[t, fi])
                me[f]["sigma_ens"].append(fit_eval("sigma_ens", rc, rt, alpha, **sg))
                me[f]["uqno"].append(fit_eval("uqno", rc, rt, alpha, **sg))
                if fi in PDE_FIELDS:
                    me[f]["pde_weighted"].append(fit_eval("pde_weighted", rc, rt, alpha, w_cal=w[c], w_test=w[t]))
                me[f]["lsci"].append(fit_eval("lsci", rc, rt, alpha, a_cal=A[c], a_test=A[t], h=h, **sg))
            for m in JOINT:
                jo[m].append(fit_eval(m, r[c], r[t], alpha, c=cf))
            for run in models:
                rr = R[run]
                for fi, f in enumerate(FIELDS):
                    mo[run][f].append(fit_eval("supnorm", rr[c, fi], rr[t, fi], alpha))
                mo[run]["joint_max"].append(fit_eval("joint_max", rr[c], rr[t], alpha, c=cf))

        A_no = {f: {m: _agg(v, alpha) for m, v in d.items()} for f, d in no.items()}
        A_jo = {m: _agg(v, alpha) for m, v in jo.items()}
        A_me = {f: {m: _agg(v, alpha) for m, v in d.items()} for f, d in me.items()}
        A_mo = {run: {k: _agg(v, alpha) for k, v in d.items()} for run, d in mo.items()}
        gate[alpha] = {f: A_no[f]["supnorm"]["cov_mean"] >= tgt - 0.01 for f in FIELDS}

        hdr = f"(K = {K} repartitions of the pooled cal+test set, n_cal = {n_cal}, n_test = {N - n_cal}; " \
              f"coverage mean ± std (ddof 1); 'frac' = fraction of repartitions with coverage ≥ {tgt:.2f})"
        md = [f"# HERO-NO coverage notions, α = {alpha:g} (target {tgt:.2f})", "", hdr, "",
              *_header(["field", "notion", "coverage", "frac ≥ 1−α", "mean half-width"])]
        for f in FIELDS:
            for m in NOTIONS:
                a = A_no[f][m]
                md += _rows([[f, m, _f_cov(a), f"{a['frac_ge_target']:.4g}", _f_hw(a["hw_mean"])]])
        md += ["", *_header(["joint notion", "coverage", "frac ≥ 1−α", "mean half-width per field"])]
        for m in JOINT:
            a = A_jo[m]
            md += _rows([[m, _f_cov(a), f"{a['frac_ge_target']:.4g}", _f_hw(a["hw_mean"])]])
        md += ["", "pooled: pixel coverage, band q from all cal pixels; cellwise: per-pixel quantile, half-width "
               "averaged over pixels; supnorm: per-field simultaneous (function) coverage; joint_naive: three "
               "level-α sup-norm bands, covered only if all fields are; joint_bonferroni: sup-norm bands at α/3; "
               "joint_max: s = max_f sup|r_f|/c_f, band for field f = q·c_f."]
        _write("coverage_notions", alpha, meta, {"per_field": A_no, "joint": A_jo}, md, out_dir)

        md = [f"# HERO-NO conformal score rules, α = {alpha:g} (target {tgt:.2f})", "", hdr, "",
              f"LSCI bandwidth h = {h:.4f} (median pairwise distance of standardized training-split condition "
              f"vectors, n_train = {len(tr_idx)}); PDE weight λ = {LAM:g}, R_scale = {r_scale:.4e} "
              "(median |R| on the validation-split ensemble); σ_ens floored at 1e-3·c_f. LSCI condition vector: "
              f"({', '.join(COND)}). " + EPS_TAU_COND, "",
              *_header(["field", "method", "coverage", "frac ≥ 1−α", "mean half-width", "notes"])]
        for f in FIELDS:
            for m in METHODS:
                if m not in A_me[f]:
                    md += _rows([[f, m, "—", "—", "—", "defined for eta and jt only"]])
                    continue
                a = A_me[f][m]
                note = ""
                if m == "uqno":
                    note = f"func_frac = {a['func_frac_mean']:.4g} ± {a['func_frac_std']:.4g}"
                if m == "lsci":
                    note = f"n_inf total = {a['n_inf_total']}, max per rep = {a['n_inf_max']}"
                md += _rows([[f, m, _f_cov(a), f"{a['frac_ge_target']:.4g}", _f_hw(a["hw_mean"]), note]])
        md += ["", "Coverage notion per method: pooled, cellwise, sigma_ens, uqno = pixel coverage; supnorm, "
               "pde_weighted, lsci = per-field function (sup-norm) coverage. uqno func_frac = fraction of test "
               "functions whose pixel coverage is ≥ 1−α. lsci n_inf = test points whose localized quantile is "
               "+inf (counted as covered, excluded from the half-width mean).", "",
               f"jt, pde_weighted vs supnorm: border pixels have w = 1, and the jt sup-norm residual lies on a "
               f"border pixel in {100 * jt_border_frac:.1f}% of the {N} pool samples, so sup(r/w) = sup(r) for "
               f"those samples. The set of covered test functions is identical in {n_same} of {K} repartitions "
               f"(coverage {_f_cov(A_me['jt']['pde_weighted'])} vs {_f_cov(A_me['jt']['supnorm'])}). The weighting "
               f"widens the interior band (mean half-width {A_me['jt']['pde_weighted']['hw_mean']:.3e} vs "
               f"{A_me['jt']['supnorm']['hw_mean']:.3e} for supnorm) without changing which functions are covered"
               + ("." if n_same == K else f" in those {n_same} repartitions.")]
        _write("cp_methods", alpha, {**meta, "h": h, "n_train": len(tr_idx), "cond_vars": list(COND),
                                     "cond_standardization": "training-split mean/std (ddof 0)",
                                     "r_scale": r_scale, "lam": LAM, "jt_sup_on_border_frac": jt_border_frac,
                                     "jt_pde_vs_supnorm_same_covered_set_reps": n_same}, {"methods": A_me}, md, out_dir)

        md = [f"# Cross-model sup-norm and joint_max conformal coverage, α = {alpha:g} (target {tgt:.2f})", "",
              hdr, "", "Residuals of each model's seed-ensemble mean (prior: single deterministic run); the "
              "same repartitions for every model. σ-based scores are not part of this table.", "",
              *_header(["model", "seeds", "score", "coverage", "frac ≥ 1−α", "mean half-width"])]
        for run in models:
            for k in (*FIELDS, "joint_max"):
                a = A_mo[run][k]
                md += _rows([[run, len(sd_of(run)), "supnorm " + k if k in FIELDS else k, _f_cov(a),
                              f"{a['frac_ge_target']:.4g}", _f_hw(a["hw_mean"])]])
        _write("cp_models", alpha, meta, {"models": A_mo}, md, out_dir)

        sh = {}
        md = [f"# Shift coverage of the fixed calibrator, α = {alpha:g} (target {tgt:.2f})", "",
              f"Calibrator fitted once on the full fixed cal split (n = {n_cal}, 64², in-distribution): sup-norm "
              f"per field and joint_max. Applied to the OOD sets and to {RES128_KEY} (residuals at 128², threshold "
              "from 64², half-width = the threshold). The 64² test split row is the in-distribution reference "
              "with the same fixed calibrator.", "",
              *_header(["model", "set", "n", "grid", "score", SHIFT_LABEL, "half-width"])]
        for run in (m for m in args.shift_models if m in models):
            seeds = sd_of(run)
            rc = _abs_res(load_ensemble(runs[run], pk("cal"), seeds, PRED_ROOT))
            sh[run] = {}
            for key in ("test", *SHIFT_SETS):
                es = load_ensemble(runs[run], pk(key), seeds, PRED_ROOT)
                if key in ("test", RES128_KEY) and not np.array_equal(es.index, test_idx):
                    raise ValueError(f"{run}/{key}: index differs from the pooled test split")
                rs = _abs_res(es)
                d = {f: fit_eval("supnorm", rc[:, fi], rs[:, fi], alpha) for fi, f in enumerate(FIELDS)}
                d["joint_max"] = fit_eval("joint_max", rc, rs, alpha, c=cf)
                sh[run][key] = {"n": int(len(rs)), "grid": int(rs.shape[-1]), **d}
                for k, o in d.items():
                    md += _rows([[run, key if key != "test" else "test (64², in-distribution reference)",
                                  len(rs), f"{rs.shape[-1]}²", "supnorm " + k if k in FIELDS else k,
                                  f"{o['cov']:.4g}", _f_hw(o["hw"])]])
                if key == RES128_KEY:          # grid effect: 128^2 residual block-averaged onto the 64^2 cells
                    rb = np.abs(block_mean(es.mean - es.y, rs.shape[-1] // rc.shape[-1]))
                    db = {f: fit_eval("supnorm", rc[:, fi], rb[:, fi], alpha) for fi, f in enumerate(FIELDS)}
                    db["joint_max"] = fit_eval("joint_max", rc, rb, alpha, c=cf)
                    sh[run][BLOCK64_KEY] = {"n": int(len(rb)), "grid": int(rb.shape[-1]), **db}
                    for k, o in db.items():
                        md += _rows([[run, f"{RES128_KEY}, 2×2 block mean of the residual", len(rb),
                                      f"{rb.shape[-1]}²", "supnorm " + k if k in FIELDS else k,
                                      f"{o['cov']:.4g}", _f_hw(o["hw"])]])
                del es
        g_cal, g_hi = r.shape[-1], max(v["grid"] for d_ in sh.values() for v in d_.values())
        grid_eff = "; ".join(
            f"{run}: " + ", ".join(f"{k} {sh[run]['test'][k]['cov']:.3f} / {sh[run][RES128_KEY][k]['cov']:.3f} / "
                                   f"{sh[run][BLOCK64_KEY][k]['cov']:.3f}" for k in (*FIELDS, "joint_max"))
            for run in sh)
        md += ["", "The 64² test row is exchangeable with the cal split (same distribution, same grid), so the "
               "split-conformal marginal guarantee holds for that row only; it is one fixed cal/test split, so its "
               "coverage is a single draw, not an average over repartitions. The OOD and 128² rows carry no "
               "guarantee.",
               "", f"At {g_hi}² the sup is taken over {(g_hi / g_cal) ** 2:g}× as many pixels as at calibration "
               f"({g_cal}²). Grid effect, measured: the rows '{RES128_KEY}, 2×2 block mean of the residual' average "
               f"the signed {g_hi}² residual over 2×2 blocks onto the {g_cal}² cells (equivalently: the block-averaged "
               f"{g_hi}² prediction against the {g_cal}² labels, which equal the 2×2 block means of the {g_hi}² labels to float32 rounding) "
               f"and apply the same {g_cal}² threshold. Coverage 64² test / 128² / 128² block-averaged to 64²: "
               f"{grid_eff}. The change from the 128² row to the block-averaged row is the part of the 128² coverage "
               "drop due to the finer grid (more pixels and sub-cell structure in the sup); the remaining difference "
               "to the 64² test row is the model's 128² prediction itself.",
               "", res128_note]
        _write("cp_shift", alpha, {**meta, "K": "not applicable", "repartitions": "not applicable",
                                   "label": SHIFT_LABEL, "calibrator": "fixed full cal split, 64²",
                                   "res128_predictions": res128_note},
               {"shift": sh}, md, out_dir)
        print(f"alpha={alpha:g}: HERO-NO supnorm cov " +
              ", ".join(f"{f}={A_no[f]['supnorm']['cov_mean']:.4f}" for f in FIELDS), flush=True)

    print(f"wall time {time.perf_counter() - t0:.1f} s")
    ok = all(all(v.values()) for v in gate.values())
    print("SANITY GATE (HERO-NO supnorm mean cov >= 1-alpha-0.01):", "PASS" if ok else f"FAIL {gate}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
