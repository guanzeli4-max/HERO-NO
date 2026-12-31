"""Plan 2b Task 8: engineering QoIs (spec 6.1 Table 3), per-sample spatial errors (R4-5b), surrogate vs
discretization error (R4-4a). All at 64^2.

engineering        for every model and set (test, ood_*), per QoI (hero_no.d2eval.qoi): MAE, median absolute
                   percentage error (only QoIs without a sign change: eta_el, x_min, jt_max, delta90) and R^2,
                   with the same functional on the seed-ensemble mean prediction and on the label field as the
                   reference. A separate block compares the label functional with the native 256^2 solver QoI
                   (eta_el, x_min, jt_max); the two references are reported side by side, never mixed.
per_sample_errors  test set, per model and field: per-sample relative L2 ||pred - y|| / ||y|| (rel_l2) and
                   ||pred - y|| / ||y - mean(y)|| (rel_l2_var), as in hero_no.d2nn.metrics.field_metrics;
                   median, p25, p75, p95, max. Arrays in per_sample_errors.npz (not committed).
per_sample_errors_res128  the same on the 320 test samples at native 128^2 (R4-5b): the CPU re-prediction
                   pred_test_res128_cpu.npz (the GPU 128^2 predictions are invalid, cuFFT artefact) against the
                   128^2 labels; checked to be the same samples as the 64^2 test split.
discretization_context  test indices: the same per-sample relative L2 between res64/native (64^2 FV solve, AFL
                   depth-averaged from 4n rows) and res64/labels (cell averages of the 256^2 solve), next to the
                   HERO-NO and FNO surrogate errors on the same samples and grid.

Run:  python scripts/d2_engineering.py [--only-res128] [--runs {r1,r2}] [--out DIR]
Out:  <out>/{engineering,per_sample_errors,discretization_context}.{json,md},
      <out>/per_sample_errors.npz,
      <out>/per_sample_errors_res128.{json,md,npz}      (<out> defaults to outputs/d2eval)
      --only-res128 writes the per_sample_errors_res128 files only (post-processing, no other output changes).
Runs: the model list is the labels of get_runs(--runs) (r2: nine labels incl. fno_res); files are read from the run
directories (r2: fno -> fno__b18k, ...); JSON keys and npz array names are the labels; CTX_MODELS (heronet, fno) are
labels resolved through the same map. Every JSON also carries "profile" (dev) and "runs" (the label -> directory map).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT / "src", _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from hero_no.d2eval.load import FIELDS, OUT_ROOT, PRED_ROOT, SET_FILE, load_ensemble, qoi_native, sample_inputs  # noqa: E402
from hero_no.d2eval.qoi import (MDAPE_QOIS, NATIVE_QOIS, QOI_FUNCS, QOI_UNITS, XB_CLIP,  # noqa: E402
                                interface_mean)
from hero_no.d2eval.profiles import get_runs  # noqa: E402
from hero_no.d2nn.dataset import DATA_DIR  # noqa: E402
from scripts.d2_conformal import MODELS, jsonable, seeds_of  # noqa: E402

SETS = ("test", "ood_epstau", "ood_T", "ood_rib")
RES128_KEY = "test_res128_cpu"              # CPU 128^2 re-prediction (the GPU pred_test_res128.npz is invalid)
CTX_MODELS = ("heronet", "fno")
H5_FIELDS = ("x_s", "eta", "jt")            # h5 names of FIELDS (x_h2 is stored as x_s)
MD_SCALE = {"eta_el": (1e3, "mV"), "conc_loss": (1e3, "mV"), "x_min": (1.0, "-"), "jt_max": (1.0, "-"),
            "delta90": (1.0, "µm")}
DEF_NOTE = ("Functionals on cell-averaged 64² fields (row 0 = support/AFL interface, AFL row n−1 = electrolyte "
            "face): eta_el = mean of AFL row n−1; conc_loss = (RT/2F) ln[(x_in/(1−x_in))·((1−x̄)/x̄)], x̄ = mean "
            "of support row 0 (Nernst loss of the interface composition relative to the inlet); x_min = min over "
            "support cells; jt_max = max over AFL cells of j/(J/l_a); delta90 = depth from the electrolyte face "
            "holding 90 % of the current (row profile, linear interpolation in the crossing row). Reference = the "
            "same functional on the label field. eta_el and jt_max are cell-row / cell averages adjacent to the "
            "electrolyte face (AFL row n−1 at 64²), not the solver's face overpotential or face current.")
QOI_LABELS = {"eta_el": "eta_el (AFL row n−1 cell average)", "conc_loss": "conc_loss (support row 0 mean x̄)",
              "x_min": "x_min (support cell min)", "jt_max": "jt_max (cell-average max)",
              "delta90": "delta90 (90 % current depth)"}
GAP_QOIS = ("eta_el", "jt_max")
NATIVE_NOTE = ("Native 256² QoIs are solver traces (hero_no.d2.coupled.qoi): eta_el is the Dirichlet value at the "
               "electrolyte face, x_min the minimum of the interface trace x_int, jt_max the maximum of the "
               "electrolyte-face current jt_face. The cell-average functionals sit half a 64² cell row away from "
               "these traces, so the gap below is a definitional/averaging gap, not a surrogate error. For eta_el and "
               "jt_max this gap is compared with each model's MAE against the functional in the statements below.")


def qoi_metrics(pred, lab, mdape: bool) -> dict:
    pred, lab = np.asarray(pred, dtype=np.float64), np.asarray(lab, dtype=np.float64)
    if pred.shape != lab.shape or not (np.isfinite(pred).all() and np.isfinite(lab).all()):
        raise ValueError("qoi_metrics: shape mismatch or non-finite values")
    err = pred - lab
    ss_tot = float(((lab - lab.mean()) ** 2).sum())
    out = {"mae": float(np.abs(err).mean()), "mdape": None,
           "r2": 1.0 - float((err ** 2).sum()) / max(ss_tot, 1e-300), "n": int(len(lab))}
    if mdape:
        if (lab == 0).any():
            raise ValueError("qoi_metrics: zero label in an MdAPE QoI")
        out["mdape"] = float(np.median(np.abs(err) / np.abs(lab)))
    return out


def per_sample_rel(pred, y):
    """Per-sample, per-field rel_l2 and rel_l2_var (definitions of field_metrics). Returns two (N, 3) arrays."""
    N, C = pred.shape[:2]
    e = (pred - y).reshape(N, C, -1)
    t = y.reshape(N, C, -1)
    ne = np.linalg.norm(e, axis=2)
    rel = ne / np.maximum(np.linalg.norm(t, axis=2), 1e-30)
    relv = ne / np.maximum(np.linalg.norm(t - t.mean(axis=2, keepdims=True), axis=2), 1e-30)
    if not (np.isfinite(rel).all() and np.isfinite(relv).all()):
        raise ValueError("per_sample_rel: non-finite values")
    return rel, relv


def dist_stats(a) -> dict:
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0 or not np.isfinite(a).all():
        raise ValueError("dist_stats: empty or non-finite")
    q = np.quantile(a, [0.5, 0.25, 0.75, 0.95])
    return {"median": float(q[0]), "p25": float(q[1]), "p75": float(q[2]), "p95": float(q[3]),
            "max": float(a.max()), "n": int(a.size)}


def _label_dist(q) -> dict:
    q = np.asarray(q, dtype=np.float64)
    p = np.quantile(q, [0.05, 0.5, 0.95])
    return {"min": float(q.min()), "p05": float(p[0]), "median": float(p[1]), "p95": float(p[2]),
            "max": float(q.max()), "n_negative": int((q < 0).sum())}


def native_gap(q_lab, q_nat) -> dict:
    d = q_lab - q_nat
    if not (np.isfinite(d).all() and (q_nat != 0).all()):
        raise ValueError("native_gap: non-finite or zero native QoI")
    return {"mae": float(np.abs(d).mean()), "median_rel_gap": float(np.median(np.abs(d) / np.abs(q_nat))),
            "p95_rel_gap": float(np.quantile(np.abs(d) / np.abs(q_nat), 0.95)),
            "median_signed_gap": float(np.median(d)), "n": int(len(d))}


def gap_statement(q, gap, n_below, maes, scale, unit) -> str:
    """Definitional gap (label functional - native 256^2) of q against every model's MAE vs the functional."""
    big = [m for m, v in maes.items() if v < gap["mae"]]
    small = [m for m, v in maes.items() if v >= gap["mae"]]
    head = (f"{q}: label functional below the native value in {n_below}/{gap['n']} samples; gap MAE "
            f"{gap['mae'] * scale:.4g}{'' if unit == '-' else ' ' + unit}, median relative gap {gap['median_rel_gap']:.3g}, p95 relative gap "
            f"{gap['p95_rel_gap']:.3g}. ")
    if not small:
        return head + "The gap MAE is larger than the MAE of every model against the functional."
    if not big:
        return head + "The gap MAE is smaller than the MAE of every model against the functional."
    return head + (f"The gap MAE is larger than the MAE of {', '.join(big)} and smaller than the MAE of "
                   f"{', '.join(small)} against the functional.")


def _check_same(ref, e, run, key):
    if not np.array_equal(ref.index, e.index):
        raise ValueError(f"{run}/{key}: index differs from heronet")
    if not np.array_equal(ref.y, e.y):
        raise ValueError(f"{run}/{key}: labels differ from heronet")


def _dirs(runs):
    """label -> run directory (identity when runs is None)."""
    return (lambda label: label) if runs is None else (lambda label: runs[label])


def engineering(models=MODELS, root=PRED_ROOT, data_dir=DATA_DIR, sets=SETS, runs=None):
    rd = _dirs(runs)
    res = {"models": list(models), "sets": list(sets), "units": QOI_UNITS, "mdape_qois": list(MDAPE_QOIS),
           "qoi_labels": QOI_LABELS, "metrics": {}, "label_distribution": {}, "label_vs_native256": {},
           "definitional_gap_note": {}, "conc_loss_clipped": {}}
    for key in sets:
        ref = load_ensemble(rd("heronet"), key, seeds_of(rd("heronet")), root)
        inp = sample_inputs(key, ref.index, data_dir=data_dir)
        q_lab = {q: fn(ref.y, inp) for q, fn in QOI_FUNCS.items()}
        for q, v in q_lab.items():
            if not np.isfinite(v).all():
                raise ValueError(f"{key}/{q}: non-finite label QoI")
        res["label_distribution"][key] = {q: _label_dist(v) for q, v in q_lab.items()}
        qn = qoi_native(key, ref.index, data_dir=data_dir)
        res["label_vs_native256"][key] = {q: native_gap(q_lab[q], qn[q]) for q in NATIVE_QOIS}
        for run in models:
            e = ref if run == "heronet" else load_ensemble(rd(run), key, seeds_of(rd(run)), root)
            _check_same(ref, e, run, key)
            xb = interface_mean(e.mean[:, 0])
            res["conc_loss_clipped"].setdefault(run, {})[key] = int(((xb < XB_CLIP) | (xb > 1 - XB_CLIP)).sum())
            res["metrics"].setdefault(run, {})[key] = {
                q: qoi_metrics(fn(e.mean, inp), q_lab[q], q in MDAPE_QOIS) for q, fn in QOI_FUNCS.items()}
        res["definitional_gap_note"][key] = " ".join(
            gap_statement(q, res["label_vs_native256"][key][q], int((q_lab[q] < qn[q]).sum()),
                          {run: res["metrics"][run][key][q]["mae"] for run in models}, *MD_SCALE[q])
            for q in GAP_QOIS)
    return res


def per_sample(models=MODELS, root=PRED_ROOT, key="test", runs=None):
    rd = _dirs(runs)
    out, arrays, ref_idx, ref_y = {}, {}, None, None
    for run in models:
        e = load_ensemble(rd(run), key, seeds_of(rd(run)), root)
        if ref_idx is None:
            ref_idx = e.index
            ref_y = e.y
        elif not np.array_equal(ref_idx, e.index):
            raise ValueError(f"{run}/{key}: index differs from {models[0]}")
        elif not np.array_equal(ref_y, e.y):
            raise ValueError(f"{run}/{key}: labels differ from {models[0]}")
        rel, relv = per_sample_rel(e.mean, e.y)
        arrays[f"{run}__rel_l2"], arrays[f"{run}__rel_l2_var"] = rel, relv
        out[run] = {f: {"rel_l2": dist_stats(rel[:, c]), "rel_l2_var": dist_stats(relv[:, c])}
                    for c, f in enumerate(FIELDS)}
    arrays["index"] = ref_idx
    return out, arrays


def discretization(index, data_dir=DATA_DIR):
    idx = np.asarray(index, dtype=np.int64)
    with h5py.File(Path(data_dir) / f"{SET_FILE['test']}.h5", "r") as f:
        if not f["res64/native/converged"][:][idx].all():
            raise ValueError("res64/native: unconverged sample at a test index")
        nat = np.stack([f[f"res64/native/{k}"][:][idx] for k in H5_FIELDS], 1).astype(np.float64)
        lab = np.stack([f[f"res64/labels/{k}"][:][idx] for k in H5_FIELDS], 1).astype(np.float64)
    if not (np.isfinite(nat).all() and np.isfinite(lab).all()):
        raise ValueError("discretization: non-finite native or label field")
    rel, relv = per_sample_rel(nat, lab)
    return ({f: {"rel_l2": dist_stats(rel[:, c]), "rel_l2_var": dist_stats(relv[:, c])} for c, f in enumerate(FIELDS)},
            lab)


# ---------------------------------------------------------------- markdown

def _g(v, scale=1.0):
    return "—" if v is None else f"{v * scale:.4g}"


def md_engineering(r):
    L = ["# Engineering QoIs (64², seed-ensemble mean vs label functional)", "", DEF_NOTE, "",
         "**Definitional gap to the solver's face values (test).** "
         + r["definitional_gap_note"].get("test", "(test set not evaluated)"), "",
         "Cell = MAE / MdAPE (%) / R². MdAPE only for QoIs without a sign change (conc_loss: —). "
         "OOD sets are outside the training distribution. Prior: single deterministic run; other models: "
         "5-seed mean.", ""]
    for q in QOI_FUNCS:
        s, u = MD_SCALE[q]
        L += [f"## {QOI_LABELS[q]} (MAE in {u})", "", "| model | " + " | ".join(r["sets"]) + " |",
              "| --- | " + " | ".join("---" for _ in r["sets"]) + " |"]
        for run in r["models"]:
            cells = []
            for key in r["sets"]:
                m = r["metrics"][run][key][q]
                cells.append(f"{_g(m['mae'], s)} / {_g(m['mdape'], 100)} / {m['r2']:.4f}")
            L.append(f"| {run} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Label-functional distribution (sanity)", "",
          "| set | QoI | unit | min | p05 | median | p95 | max | n<0 |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for key in r["sets"]:
        for q, d in r["label_distribution"][key].items():
            s, u = MD_SCALE[q]
            L.append(f"| {key} | {QOI_LABELS[q]} | {u} | " + " | ".join(_g(d[k], s) for k in ("min", "p05", "median", "p95", "max"))
                     + f" | {d['n_negative']} |")
    L += ["", "## Label functional (64² cell average) vs native 256² solver QoI", "", NATIVE_NOTE, "",
          "| set | QoI | unit | MAE | median rel gap | p95 rel gap | median signed gap (label − native) | n |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for key in r["sets"]:
        for q, d in r["label_vs_native256"][key].items():
            s, u = MD_SCALE[q]
            L.append(f"| {key} | {QOI_LABELS[q]} | {u} | {_g(d['mae'], s)} | {d['median_rel_gap']:.4g} | {d['p95_rel_gap']:.4g} | "
                     f"{_g(d['median_signed_gap'], s)} | {d['n']} |")
    L += [""] + [f"- {key}: {r['definitional_gap_note'][key]}" for key in r["sets"]]
    clipped = {run: v for run, v in r["conc_loss_clipped"].items() if any(v.values())}
    L += ["", "conc_loss: predicted interface means x̄ outside (1e-9, 1 − 1e-9) are clipped before the log; "
          f"clipped samples: {clipped if clipped else 'none'}.", ""]
    return "\n".join(L)


def md_per_sample(r, res=64, npz="per_sample_errors.npz", note=""):
    L = [f"# Per-sample spatial errors on the test set at {res}² (R4-5b)", "",
         f"Per-sample relative L2 of the seed-ensemble mean (prior: single run), {res}², definitions of "
         "field_metrics: rel_l2 = ‖pred − y‖ / ‖y‖, rel_l2_var = ‖pred − y‖ / ‖y − mean(y)‖ (per sample, per "
         f"field). {note}Per-sample arrays: {npz} (not committed).", ""]
    for metric in ("rel_l2", "rel_l2_var"):
        L += [f"## {metric}", "", "| model | field | median | p25 | p75 | p95 | max | n |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for run, d in r.items():
            for f in FIELDS:
                s = d[f][metric]
                L.append(f"| {run} | {f} | " + " | ".join(f"{s[k]:.4g}" for k in ("median", "p25", "p75", "p95", "max"))
                         + f" | {s['n']} |")
        L.append("")
    return "\n".join(L)


def md_discretization(d, ps):
    L = ["# Surrogate error vs discretization error on the 64² grid (R4-4a)", "",
         "Discretization: per-sample relative L2 between res64/native (64² FV solve; AFL depth-averaged from 4n "
         "rows) and res64/labels (cell averages of the 256² solve) at the test indices, i.e. the error a native "
         "64² solve makes against the training labels on the same grid. Surrogates: the same per-sample metric "
         "between the seed-ensemble mean and the labels (per_sample_errors). The reference of both is the 256² "
         "solution projected to 64²; the discretization error of the 256² solution itself is not part of "
         "either number.", ""]
    for metric in ("rel_l2", "rel_l2_var"):
        L += [f"## {metric}", "",
              "| field | discretization median | discretization p95 | "
              + " | ".join(f"{m} median | {m} p95 | {m} / disc. (median)" for m in CTX_MODELS) + " |",
              "| --- | --- | --- | " + " | ".join("--- | --- | ---" for _ in CTX_MODELS) + " |"]
        for f in FIELDS:
            dm, dp = d[f][metric]["median"], d[f][metric]["p95"]
            cells = [f"{dm:.4g}", f"{dp:.4g}"]
            for m in CTX_MODELS:
                s = ps[m][f][metric]
                cells += [f"{s['median']:.4g}", f"{s['p95']:.4g}", f"{s['median'] / dm:.3g}"]
            L.append(f"| {f} | " + " | ".join(cells) + " |")
        L.append("")
    return "\n".join(L)


def _dump(name, obj, md, out_dir, runs):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    obj = {"profile": "dev", "runs": dict(runs), **obj}
    (out_dir / f"{name}.json").write_text(json.dumps(jsonable(obj), indent=2), encoding="utf-8")
    (out_dir / f"{name}.md").write_text(md, encoding="utf-8")


RES128_NOTE = ("Predictions: CPU re-prediction pred_test_res128_cpu.npz of the 64²-trained models on the native 128² "
               "inputs; labels: the 256² solution cell-averaged to 128²; the same 320 test samples as at 64². ")


def per_sample_res128(models=MODELS, root=PRED_ROOT, runs=None, out_dir=OUT_ROOT):
    rd = _dirs(runs)
    ps, arrays = per_sample(models, root, key=RES128_KEY, runs=runs)
    ref64 = load_ensemble(rd(models[0]), "test", seeds_of(rd(models[0])), root)
    if not np.array_equal(ref64.index, arrays["index"]):
        raise ValueError("test_res128_cpu: sample index differs from the 64² test split")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    np.savez(Path(out_dir) / "per_sample_errors_res128.npz", **arrays)
    _dump("per_sample_errors_res128", {"set": RES128_KEY, "res": 128, "device": "cpu", "fields": list(FIELDS),
                                       "models": ps},
          md_per_sample(ps, res=128, npz="per_sample_errors_res128.npz", note=RES128_NOTE), out_dir,
          runs or {m: m for m in models})
    return ps


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-res128", action="store_true", help="write per_sample_errors_res128 only")
    ap.add_argument("--runs", default="r2", choices=("r1", "r2"))
    ap.add_argument("--out", default=None, help="output directory (default: outputs/d2eval)")
    args = ap.parse_args(argv)
    runs = get_runs(args.runs)
    models = list(runs)
    out_dir = Path(args.out) if args.out else OUT_ROOT
    t0 = time.time()
    if args.only_res128:
        per_sample_res128(models, PRED_ROOT, runs, out_dir)
        print(f"res128 per-sample done {time.time() - t0:.0f}s", flush=True)
        return
    eng = engineering(models, runs=runs)
    _dump("engineering", {"note": DEF_NOTE, "native_note": NATIVE_NOTE, **eng}, md_engineering(eng), out_dir, runs)
    print(f"engineering done {time.time() - t0:.0f}s", flush=True)
    ps, arrays = per_sample(models, runs=runs)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "per_sample_errors.npz", **arrays)
    _dump("per_sample_errors", {"set": "test", "res": 64, "fields": list(FIELDS), "models": ps}, md_per_sample(ps),
          out_dir, runs)
    disc, lab = discretization(arrays["index"])
    ref = load_ensemble(runs["heronet"], "test", seeds_of(runs["heronet"]))
    if not np.array_equal(ref.y, lab):
        raise ValueError("res64/labels at the test index differ from the prediction-file labels")
    ctx = {m: ps[m] for m in CTX_MODELS}
    _dump("discretization_context", {"set": "test", "res": 64, "n": int(len(arrays["index"])),
                                     "discretization_native64_vs_labels64": disc, "surrogates": ctx},
          md_discretization(disc, ps), out_dir, runs)
    per_sample_res128(models, PRED_ROOT, runs, out_dir)
    print(f"all done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
