"""Plan 2b Task 6b: conformal coverage with a guarantee at 128^2 and on the OOD sets, by calibrating on
data from the target distribution.

(i) 128^2, in-resolution calibration. Every in-distribution sample has 128^2 labels, so the pool is
    cal_res128 followed by test_res128_cpu (same sample indices as the 64^2 pool of scripts/d2_conformal.py,
    checked), with K = 50 repartitions repartitions(N, n_cal, K=50, seed=0) (identical to Task 6's).
    Both parts are CPU predictions of scripts/d2_predict.py with the same checkpoints and code. Plan 2a's
    GPU pred_test_res128.npz is an implementation artefact (GPU_ARTEFACT below): neuralop's SpectralConv
    leaves the ky = 0 column of the half spectrum non-Hermitian, and batched cuFFT C2R (irfftn, 128x128,
    >= 32 transforms) resolves it differently from CPU; the CPU output is the canonical (Hermitian-
    symmetrized) C2R projection. Cal and test are exchangeable at 128^2 and the split-conformal marginal
    guarantee holds. Reference rows: the fixed 64^2 calibrator (Task 6 cp_shift) on test_res128_cpu, and,
    labelled invalid, on Plan 2a's GPU test_res128 (shown only to document the correction of cp_shift).
(ii) OOD few-shot target recalibration. For each OOD set (all of its converged samples, N <= 200) and
    k in {10, 20, 50, 100}: K = 50 random splits into k calibration and N - k test samples. The splits
    are the rows of repartitions(N, k, K=50, seed=0) (numpy default_rng(0)); the first k entries of a
    row are the calibration set. The permutations do not depend on k, so the calibration sets are
    nested in k and the same splits serve both models. The split-conformal guarantee then holds within
    that OOD distribution. n_inf counts splits whose threshold is +inf (rank ceil((k+1)(1-alpha)) > k).
    Comparison: the fixed calibrator of Task 6 (full in-distribution cal split, 64^2) on the same test
    subsets (empirical coverage under shift, no guarantee).

Scores: sup-norm per field (sup_x |yhat - y|) and joint_max = max_f sup_x r_f / c_f (c_f = training-split
std, heronet/seed_0/target_stats.json); residuals of the 5-seed ensemble mean.

Run:  python scripts/d2_conformal_target.py [--alphas 0.05,0.10] [--profile {dev,fresh}] [--runs {r1,r2}] [--out DIR]
Needs outputs/d2nn/<run>/seed_*/pred_cal_res128.npz and pred_test_res128_cpu.npz for heronet, fno (and fno_res
for --runs r2) (scripts/d2_predict.py --split cal --res 128 --device cpu; --split test --res 128 --suffix _cpu
--device cpu). Under --profile fresh the development data keys are mapped through Profile.key; the GPU
test_res128 artefact reference rows exist only for the dev profile (all fresh inference is CPU).
Out:  <out>/cp_target_a{05,10}.{json,md}  (<out> defaults to the profile's out_root)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT / "src", _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from hero_no.d2eval.cp import _sup, cp_quantile, repartitions  # noqa: E402
from hero_no.d2eval.load import FIELDS, PRED_ROOT, c_f, load_ensemble  # noqa: E402
from hero_no.d2eval.profiles import seeds_of  # noqa: E402
from scripts.d2_conformal import (K, SEED, SHIFT_LABEL, TOL, _f_hw, abs_res, add_profile_args, jsonable,  # noqa: E402
                                  pool, resolve_args, target_models)

MODELS = ("heronet", "fno")
LABEL = {"heronet": "HERO-NO", "fno": "FNO", "fno_res": "FNO-res"}
OOD_SETS = ("ood_epstau", "ood_T", "ood_rib")
KS = (10, 20, 50, 100)
SCORES = (*FIELDS, "joint_max")
CAL128, TEST128, TEST128_GPU = "cal_res128", "test_res128_cpu", "test_res128"
SHIFT_VARS = {"ood_epstau": "eps_tau_mean < 0.03 (ID >= 0.03)", "ood_T": "T > 1123 K (ID <= 1123 K)",
              "ood_rib": "rib_frac outside [0.3125, 0.6875] (ID inside)"}
GPU_ARTEFACT = ("Root cause of the GPU/CPU difference at 128²: neuralop's SpectralConv multiplies the kept "
                "modes by unconstrained complex weights, so the ky = 0 column of the half spectrum is not "
                "Hermitian-consistent; torch.fft.irfftn on CUDA at 128×128 with ≥ 32 batched transforms resolves "
                "this ambiguity differently from CPU (and from CUDA with ≤ 16 transforms), relative difference "
                "0.117. The irfftn paths agree to 3e-7 at 64²; full-model GPU vs CPU predictions at 64² differ at TF32 "
                "level (≤ 6.4e-4 of the field max; measured on HERO-NO and FNO, seeds 0–1, test split). The CPU output equals the explicitly Hermitian-symmetrized "
                "irfftn to 3e-8, i.e. the canonical C2R projection, so the GPU 128² predictions are an "
                "implementation artefact, not an alternative measurement.")
EPS_TAU_LABEL = ("eps_tau_mean in the shifted-variable lines is the drawn scalar of the sampling design (the "
                 "target mean of the log-normal ε/τ map, drawn before the map is clipped and cell-averaged; it "
                 "defines the OOD set). It is not the spatial mean of the 64² ε/τ input field, which is the "
                 "quantity named eps_tau_mean in the subgroup and LSCI covariates.")
INVALID_GPU = "invalid (cuFFT batched C2R artefact; shown only to document the correction of cp_shift)"
GUAR_128 = "split-CP guarantee (exchangeable cal/test at 128²)"
GUAR_OOD = "guarantee within the target distribution given k labelled target samples"
FOOTNOTE = ("Why weighted conformal prediction cannot replace target calibration here: weighted CP "
            "(Tibshirani et al. 2019) reweights the calibration scores by the likelihood ratio "
            "dP_target/dP_cal of the inputs. The OOD sets are drawn outside the support of the "
            "in-distribution design by construction (shifted variable listed per set), so P_target is "
            "not absolutely continuous with respect to P_cal: the ratio is zero at every calibration "
            "point and unbounded at the test point, all normalized weight falls on the test point's "
            "+∞ atom, and the weighted quantile is +∞. The "
            "non-exchangeable bound of Barber et al. (2023) loses a term Σ_i w̃_i d_TV(Z, Z^i); at the "
            "data level the supports are disjoint, so d_TV = 1 and the bound is vacuous, and the "
            "score-level total-variation distances cannot be estimated without target labels. A "
            "guarantee under this shift therefore needs labelled samples from the target distribution, "
            "which is what the few-shot rows use.")


def score_matrix(r, c):
    """(N, 4): sup-norm per field, then joint_max = max_f sup r_f / c_f."""
    if not np.isfinite(r).all():
        raise ValueError("non-finite residuals")
    S = np.stack([_sup(r[:, f]) for f in range(r.shape[1])], axis=1)
    return np.concatenate([S, (S / np.asarray(c, dtype=np.float64)[None, :]).max(1, keepdims=True)], axis=1)


def _hw(j, q, c):
    """Half-width of score j at threshold q: q itself per field, q * c_f per field for joint_max."""
    return float(q) if j < len(FIELDS) else [float(q * cf) for cf in c]


def argmax_share(S, c):
    """Share of samples whose joint_max is attained by each field (S: (N, 4) score matrix)."""
    am = (S[:, :len(FIELDS)] / np.asarray(c, dtype=np.float64)[None, :]).argmax(1)
    return {f: float((am == i).mean()) for i, f in enumerate(FIELDS)}


def same_as_jt(S, P, n_cal, alpha):
    """Number of rows of P in which joint_max and supnorm jt give the same test coverage."""
    jt, jm = FIELDS.index("jt"), len(FIELDS)
    return int(sum((S[p[n_cal:], jt] <= cp_quantile(S[p[:n_cal], jt], alpha)).mean()
                   == (S[p[n_cal:], jm] <= cp_quantile(S[p[:n_cal], jm], alpha)).mean() for p in P))


def splits(n, k, K=K, seed=SEED):
    """K permutations of range(n) (default_rng(seed)); row[:k] = calibration, row[k:] = test."""
    return repartitions(n, k, K=K, seed=seed)


def _summ(cov, hws, alpha, n_test):
    cov = np.asarray(cov, dtype=np.float64)
    fin = np.array([np.isfinite(h).all() for h in hws])
    out = {"cov_mean": float(cov.mean()), "cov_std": float(cov.std(ddof=1)) if len(cov) > 1 else None,
           "frac_ge_target": float((cov >= 1 - alpha - TOL).mean()), "n_rep": int(len(cov)),
           "n_inf": int((~fin).sum()), "n_test": int(n_test),
           "hw_mean_finite": None, "hw_std_finite": None}
    if fin.any():
        H = np.array([h for h, f in zip(hws, fin) if f], dtype=np.float64)
        out["hw_mean_finite"] = H.mean(0).tolist()
        out["hw_std_finite"] = H.std(0, ddof=1).tolist() if len(H) > 1 else None
    return out


def evaluate_scores(S, P, n_cal, alpha, c):
    """Split-CP on the (N, 4) score matrix over the rows of P (cal = row[:n_cal], test = row[n_cal:])."""
    res = {}
    for j, name in enumerate(SCORES):
        cov, hws = [], []
        for p in P:
            q = cp_quantile(S[p[:n_cal], j], alpha)
            cov.append(float((S[p[n_cal:], j] <= q).mean()))
            hws.append(_hw(j, q, c))
        res[name] = _summ(cov, hws, alpha, len(S) - n_cal)
    return res


def evaluate(r, P, n_cal, alpha, c):
    """Split-CP of the residuals r (N, 3, n, n) over the rows of P. Returns score -> summary."""
    return evaluate_scores(score_matrix(r, c), P, n_cal, alpha, c)


def fewshot(r, k, alpha, c, K=K, seed=SEED):
    if not 0 < k < len(r):
        raise ValueError(f"need 0 < k < N (k={k}, N={len(r)})")
    return evaluate(r, splits(len(r), k, K, seed), k, alpha, c)


def id_calibrated(r_id_cal, r_t, P, k, alpha, c):
    """Fixed thresholds from the full in-distribution cal split, coverage on the test subsets P[:, k:]."""
    Sc, St = score_matrix(r_id_cal, c), score_matrix(r_t, c)
    res = {}
    for j, name in enumerate(SCORES):
        q = cp_quantile(Sc[:, j], alpha)
        cov = np.array([(St[p[k:], j] <= q).mean() for p in P])
        res[name] = {"cov_mean": float(cov.mean()), "cov_std": float(cov.std(ddof=1)) if len(cov) > 1 else None,
                     "frac_ge_target": float((cov >= 1 - alpha - TOL).mean()), "n_rep": int(len(cov)),
                     "n_test": int(len(St) - k), "n_cal_id": int(len(Sc)), "hw": _hw(j, q, c)}
    return res


def _fc(a):
    return f"{a['cov_mean']:.4g}" + ("" if a["cov_std"] is None else f" ± {a['cov_std']:.4g}")


def _fh(a, alpha, k=None):
    if a["hw_mean_finite"] is None:
        why = "" if k is None else f"; rank ⌈(k+1)(1−α)⌉ = {int(np.ceil((k + 1) * (1 - alpha)))} > k = {k}"
        return f"∞ (all {a['n_rep']} splits{why})"
    h = a["hw_mean_finite"]
    s = _f_hw(h if isinstance(h, list) else float(h))
    return s if a["n_inf"] == 0 else f"{s} (mean over {a['n_rep'] - a['n_inf']} finite splits)"


def _rows(table):
    return [" | ".join(["", *map(str, r), ""]).strip() for r in table]


def _header(cols):
    return _rows([cols, ["---"] * len(cols)])


def _sname(s):
    return f"supnorm {s}" if s in FIELDS else s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", default="0.05,0.10")
    add_profile_args(ap)
    args = resolve_args(ap.parse_args(argv))
    prof, runs, out_dir = args.profile_obj, args.runs_map, args.out_dir
    pk, MODELS = prof.key, target_models(args.runs)
    shared = "both models" if len(MODELS) == 2 else f"all {len(MODELS)} models"
    gpu_ref = prof.name == "dev"       # the GPU 128² artefact exists only for the development data
    sd_of = lambda m: seeds_of(runs[m])           # noqa: E731
    alphas = [float(a) for a in args.alphas.split(",")]
    t0 = time.perf_counter()
    cf = c_f()

    # (i) 128^2 pools; same sample indices as the 64^2 pool (hence the same repartitions as Task 6)
    R128, n_cal, idx128, ref128, gpu_cpu = {}, None, None, {}, {}
    for run in MODELS:
        seeds = sd_of(run)
        ec, et, r, _, _, idx = pool(runs[run], PRED_ROOT, seeds, keys=(pk(CAL128), pk(TEST128)))
        nc = len(ec.index)
        mean_cpu = et.mean
        del ec, et
        ec64 = load_ensemble(runs[run], pk("cal"), seeds, PRED_ROOT)
        et64 = load_ensemble(runs[run], pk("test"), seeds, PRED_ROOT)
        if not np.array_equal(idx, np.concatenate([ec64.index, et64.index])):
            raise ValueError(f"{run}: 128² pool index differs from the 64² cal+test pool")
        if r.shape[-1] != 128:
            raise ValueError(f"{run}: expected 128² residuals, got {r.shape}")
        if idx128 is None:
            idx128, n_cal = idx, nc
        elif not np.array_equal(idx, idx128) or nc != n_cal:
            raise ValueError(f"{run}: 128² pool differs from {MODELS[0]}")
        R128[run] = score_matrix(r, cf)           # keep the (N, 4) scores only (memory)
        # reference (Task 6 cp_shift): fixed 64² calibrator, one fixed split, on the CPU and (dev) the GPU 128² test
        Sg = None
        if gpu_ref:
            eg = load_ensemble(runs[run], TEST128_GPU, seeds, PRED_ROOT)
            if not np.array_equal(eg.index, idx[nc:]):
                raise ValueError(f"{run}: {TEST128_GPU} index differs from {TEST128}")
            d = mean_cpu - eg.mean
            gpu_cpu[run] = {f: float(np.linalg.norm(d[:, j]) / np.linalg.norm(eg.mean[:, j]))
                            for j, f in enumerate(FIELDS)}
            Sg = score_matrix(abs_res(eg), cf)
            del eg, d
        ref128[run] = (score_matrix(abs_res(ec64), cf), R128[run][nc:], Sg)
        del r, ec64, et64, mean_cpu
        print(f"{run}: 128^2 pool N={len(idx)} n_cal={nc}", flush=True)
    N128 = len(idx128)
    P128 = repartitions(N128, n_cal, K=K, seed=SEED)

    # (ii) OOD residuals (64² predictions) and the in-distribution 64² cal residuals
    Rood, Rid = {}, {}
    for run in MODELS:
        Rid[run] = abs_res(load_ensemble(runs[run], pk("cal"), sd_of(run), PRED_ROOT))
        Rood[run] = {}
        for s in OOD_SETS:
            e = load_ensemble(runs[run], pk(s), sd_of(run), PRED_ROOT)
            Rood[run][s] = (abs_res(e), e.index)
    for s in OOD_SETS:
        i0 = Rood[MODELS[0]][s][1]
        for run in MODELS[1:]:
            if not np.array_equal(Rood[run][s][1], i0):
                raise ValueError(f"{s}: sample index differs between {MODELS[0]} and {run}")
        if max(KS) >= len(i0):
            raise ValueError(f"{s}: N = {len(i0)} too small for k = {max(KS)}")
    n_ood = {s: int(len(Rood[MODELS[0]][s][1])) for s in OOD_SETS}
    share128 = {m: argmax_share(R128[m], cf) for m in MODELS}
    share_ood = {m: {s: argmax_share(score_matrix(Rood[m][s][0], cf), cf) for s in OOD_SETS} for m in MODELS}
    print("OOD N:", n_ood, flush=True)

    meta = {"profile": prof.name, "runs": dict(runs), "K": K, "seed": SEED, "c_f": cf.tolist(), "fields": list(FIELDS), "scores": list(SCORES),
            "models_seeds": {m: list(sd_of(m)) for m in MODELS}, "residual": "|ensemble mean - y|",
            "joint_max": "max_f sup_x r_f / c_f; half-width per field = q * c_f",
            "res128_setup": {"pool": f"{CAL128} then {TEST128}", "n_pool": int(N128), "n_cal": int(n_cal),
                       "repartitions": "repartitions(N, n_cal, K=50, seed=0) (identical to Task 6)",
                       "inference": "both parts: scripts/d2_predict.py, CPU, same best.pt checkpoints",
                       **({"rel_l2_ens_mean_cpu_vs_gpu_test_res128": gpu_cpu,
                           "gpu_test_res128": {"label": INVALID_GPU, "root_cause": GPU_ARTEFACT}}
                          if gpu_ref else {}),
                       "joint_max_argmax_share": share128,
                       "label": GUAR_128},
            "fewshot_setup": {"sets": n_ood, "ks": list(KS), "shift_variable": SHIFT_VARS,
                        "population": "converged samples of each OOD set" + (
                            " (ood_epstau: 2 unconverged dropped)" if gpu_ref else ""),
                        "joint_max_argmax_share": share_ood,
                        "splits": "rows of repartitions(N, k, K=50, seed=0); row[:k] = cal; nested in k; "
                                  f"shared by {shared}",
                        "label": GUAR_OOD,
                        "id_calibrated": {"calibrator": "fixed full in-distribution cal split, 64²",
                                          "label": SHIFT_LABEL}},
            "half_width": "hw_mean_finite = mean over splits with a finite threshold; n_inf = splits with "
                          "threshold +inf (coverage 1 by construction in those splits, counted in cov_mean)",
            "footnote": FOOTNOTE}
    gate = {}
    for alpha in alphas:
        tgt = 1 - alpha
        A128 = {}
        for run in MODELS:
            A128[run] = evaluate_scores(R128[run], P128, n_cal, alpha, cf)
            Sc, St, Sg = ref128[run]
            for key, S_, lab in (("fixed_64_calibrator_on_test_res128_cpu", St, SHIFT_LABEL),
                                 *((("fixed_64_calibrator_on_test_res128_gpu", Sg, INVALID_GPU),) if gpu_ref else ())):
                A128[run][key] = {
                    name: {"cov": float((S_[:, j] <= cp_quantile(Sc[:, j], alpha)).mean()),
                           "hw": _hw(j, cp_quantile(Sc[:, j], alpha), cf), "n_test": int(len(S_)),
                           "label": lab} for j, name in enumerate(SCORES)}
        gate[alpha] = {f: A128["heronet"][f]["cov_mean"] >= tgt - 0.01 for f in FIELDS}
        same_jt = {m: same_as_jt(R128[m], P128, n_cal, alpha) for m in MODELS}

        FS = {}
        for run in MODELS:
            FS[run] = {}
            for s in OOD_SETS:
                r_t = Rood[run][s][0]
                FS[run][s] = {}
                for k in KS:
                    P = splits(len(r_t), k)
                    FS[run][s][k] = {"target": evaluate(r_t, P, k, alpha, cf),
                                     "id_calibrated": id_calibrated(Rid[run], r_t, P, k, alpha, cf)}

        tag = f"a{int(round(alpha * 100)):02d}"
        md = [f"# Conformal coverage with target-distribution calibration, α = {alpha:g} (target {tgt:.2f})", "",
              f"K = {K} random splits per row (numpy default_rng({SEED})); coverage = mean ± std over the splits; "
              "frac ≥ 1−α = fraction of splits with coverage ≥ 1−α; half-width = mean conformal threshold over "
              "the splits (joint_max: per field, q·c_f). Scores: sup-norm per field and "
              "joint_max = max_f sup_x r_f / c_f on the 5-seed ensemble mean.", "",
              "## (i) 128², in-resolution calibration", "",
              f"Pool = {CAL128} ∪ {TEST128} (N = {N128}, n_cal = {n_cal}; the same samples and repartitions as "
              "the 64² tables). Calibration and test are both at 128², predicted by the same CPU inference "
              "(scripts/d2_predict.py, same checkpoints), and exchangeable.", "",
              *_header(["model", "score", "guarantee", "coverage", "frac ≥ 1−α", "mean half-width"])]
        for run in MODELS:
            for s in SCORES:
                a = A128[run][s]
                md += _rows([[LABEL[run], _sname(s), GUAR_128, _fc(a), f"{a['frac_ge_target']:.4g}", _fh(a, alpha)]])
        md += ["", "At 128² joint_max coincides with the jt band: the share of pool samples whose joint maximum "
               "(max_f sup r_f / c_f) is attained by each field is " + "; ".join(
                   f"{LABEL[m]}: " + ", ".join(f"{f} {100 * share128[m][f]:.1f}%" for f in FIELDS) for m in MODELS)
               + ", and the joint_max and supnorm jt test-coverage values are identical in " + "; ".join(
                   f"{same_jt[m]} of {K} repartitions ({LABEL[m]})" for m in MODELS)
               + ". The joint_max rows are therefore not independent joint evidence at 128²."]
        if gpu_ref:
            md += ["", "Reference: the fixed 64² calibrator (full cal split, as in Task 6 cp_shift) applied to the 128² "
                   f"test split, one fixed split; {SHIFT_LABEL}. The GPU column uses Plan 2a's training-time "
                   "pred_test_res128.npz (the cp_shift input) and is " + INVALID_GPU + "; the CPU column uses the "
                   "re-prediction of the same checkpoints. Relative L2 distance of the 128² test ensemble means, CPU vs "
                   "GPU: " + "; ".join(
                       f"{LABEL[m]} " + ", ".join(f"{f} {v:.3g}" for f, v in gpu_cpu[m].items()) for m in MODELS)
                   + ". " + GPU_ARTEFACT, "",
                   *_header(["model", "score", "coverage (CPU 128² test)", "coverage (GPU 128² test, cp_shift): "
                             + INVALID_GPU, "half-width"])]
            for run in MODELS:
                for s in SCORES:
                    o = A128[run]["fixed_64_calibrator_on_test_res128_cpu"][s]
                    g = A128[run]["fixed_64_calibrator_on_test_res128_gpu"][s]
                    md += _rows([[LABEL[run], _sname(s), f"{o['cov']:.4g}", f"{g['cov']:.4g}", _f_hw(o["hw"])]])
        else:
            md += ["", "Reference: the fixed 64² calibrator (full cal split, as in Task 6 cp_shift) applied to the 128² "
                   f"test split, one fixed split; {SHIFT_LABEL}. All inference of this profile is on the CPU; there "
                   "is no GPU 128² prediction file.", "",
                   *_header(["model", "score", "coverage (CPU 128² test)", "half-width"])]
            for run in MODELS:
                for s in SCORES:
                    o = A128[run]["fixed_64_calibrator_on_test_res128_cpu"][s]
                    md += _rows([[LABEL[run], _sname(s), f"{o['cov']:.4g}", _f_hw(o["hw"])]])

        md += ["", "## (ii) OOD sets, few-shot target recalibration", "",
               "k labelled samples of the OOD set form the calibration set; the remaining N − k samples are the "
               "test set. The calibration sets are nested in k (one permutation set per OOD set, shared by "
               f"{shared}). n_inf = number of splits whose threshold is +∞ (rank ⌈(k+1)(1−α)⌉ > k); those splits "
               "have coverage 1 by construction and are included in the coverage mean. The ID-calibrated column "
               "applies the fixed in-distribution 64² calibrator (full cal split) to the same test subsets: "
               f"{SHIFT_LABEL}. Weighted conformal prediction is not an alternative here, see [^wcp].", "",
               EPS_TAU_LABEL, ""]
        for s in OOD_SETS:
            md += [f"### {s} (N = {n_ood[s]}; shifted variable: {SHIFT_VARS[s]})", "",
                   *_header(["model", "score", "k", "n_test", "guarantee", "coverage (target-calibrated)",
                             "frac ≥ 1−α", "n_inf", "mean half-width", "coverage (ID-calibrated)",
                             "ID half-width"])]
            for run in MODELS:
                for sc in SCORES:
                    for k in KS:
                        a, b = FS[run][s][k]["target"][sc], FS[run][s][k]["id_calibrated"][sc]
                        md += _rows([[LABEL[run], _sname(sc), k, a["n_test"], GUAR_OOD, _fc(a),
                                      f"{a['frac_ge_target']:.4g}", a["n_inf"], _fh(a, alpha, k), _fc(b),
                                      _f_hw(b["hw"])]])
            md += [""]
        md += ["## Notes", "",
               "- The split-conformal guarantee is marginal: it bounds the coverage averaged over the draw of the "
               "calibration and test samples, P(test score ≤ q) ≥ 1−α. Single splits scatter around it; the spread "
               "grows as k falls. With continuous scores the marginal coverage is also at most 1−α + 1/(n_cal+1).",
               "- The few-shot guarantee is over the distribution of converged OOD samples (unconverged samples are "
               + (f"dropped as everywhere in Plan 2a; ood_epstau: {n_ood['ood_epstau']} of 200 converged) and covers "
                  if gpu_ref else f"dropped; ood_epstau: {n_ood['ood_epstau']} converged) and covers ") +
               "test samples drawn from that distribution like the k calibration samples; with a random split of a "
               "fixed OOD set it holds exactly for a sample drawn uniformly from that set.",
               "- Share of samples whose joint maximum is attained by each field, per OOD set: " + "; ".join(
                   f"{LABEL[m]} {s}: " + ", ".join(f"{f} {100 * share_ood[m][s][f]:.1f}%" for f in FIELDS)
                   for m in MODELS for s in OOD_SETS) + ".",
               "", f"[^wcp]: {FOOTNOTE}", ""]
        out_dir.mkdir(parents=True, exist_ok=True)
        body = {"alpha": alpha, "res128": A128, "fewshot": FS}
        (out_dir / f"cp_target_{tag}.json").write_text(json.dumps(jsonable({**meta, **body}), indent=2),
                                                         encoding="utf-8")
        (out_dir / f"cp_target_{tag}.md").write_text("\n".join(md), encoding="utf-8")
        print(f"alpha={alpha:g}: 128^2 supnorm cov " + "; ".join(
            f"{LABEL[m]} " + ", ".join(f"{f}={A128[m][f]['cov_mean']:.4f}" for f in FIELDS) for m in MODELS),
            flush=True)

    print(f"wall time {time.perf_counter() - t0:.1f} s")
    ok = all(all(v.values()) for v in gate.values())
    print("SANITY GATE (HERO-NO 128^2 supnorm mean cov >= 1-alpha-0.01):", "PASS" if ok else f"FAIL {gate}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
