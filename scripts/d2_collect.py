"""Aggregate D2 training summaries into main_table.{json,md}.

Reads <root>/<model>/seed_*/summary.json of the main runs (run directory = model name; tagged Plan 2b
runs <model>__<tag> are not part of the main table). For every metric present, reports the mean and
the sample standard deviation (ddof=1) over seeds; with a single seed std is null (JSON) and the
markdown shows the mean only.

128^2 (Plan 2b Task 6c): the test_res128 metrics come from <seed>/metrics_res128_cpu.json (CPU
re-prediction, scripts/d2_recompute_res128.py), never from summary.json. The summary.json values were
computed on the GPU and are a cuFFT artefact (see TEST_RES128_NOTE); they are kept in the JSON under
"test_res128_gpu_invalid" only to document the correction. A seed with GPU test_res128 metrics but no
metrics_res128_cpu.json raises.
"""
import argparse
import json
import math
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT / "src", _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from hero_no.d2eval.load import PRED_ROOT, load_ensemble  # noqa: E402
from hero_no.d2eval.profiles import DEV, get_profile, get_runs, seeds_of  # noqa: E402
from hero_no.d2nn.metrics import field_metrics  # noqa: E402

FIELDS = ("x_h2", "eta", "jt")
OOD_SETS = ("ood_epstau", "ood_T", "ood_rib")
MODEL_ORDER = ("prior", "heronet", "fno", "unet", "lno", "deeponet", "mlp", "pinn")
CPU_METRICS = "metrics_res128_cpu.json"
TEST_RES128_NOTE = (
    "test@128 is the CPU re-prediction (metrics_res128_cpu.json). The earlier test@128 numbers were computed "
    "on the GPU and are invalid: neuralop's SpectralConv leaves the ky = 0 column of the half spectrum "
    "non-Hermitian, and cuFFT's batched C2R transform (torch.fft.irfftn, >= 32 transforms per call) at "
    "128x128 resolves it differently from the canonical Hermitian projection that the CPU computes. The irfftn "
    "paths agree to 3e-7 at 64²; full-model GPU vs CPU predictions at 64² differ at TF32 level (≤ 6.4e-4 of the "
    "field max; measured on HERO-NO and FNO, seeds 0–1, test split), so training and every 64² column are unaffected.")
CONVENTION = ("Accuracy tables report single models as mean ± s.d. over seeds; conformal, paired tests, QoIs and "
              "per-sample errors use the 5-seed ensemble mean.")


def _mean_std(vals):
    n = len(vals)
    mean = sum(vals) / n
    if n < 2:
        return {"mean": mean, "std": None, "n": n}
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    return {"mean": mean, "std": math.sqrt(var), "n": n}


def _aggregate(summaries):
    out = {"n_seeds": len(summaries), "seeds": sorted(s["seed"] for s in summaries)}
    out["n_parameters"] = summaries[0].get("n_parameters")
    walls = [s["wall_s"] for s in summaries if s.get("wall_s") is not None]
    out["minutes_per_seed"] = sum(walls) / len(walls) / 60.0 if walls else None
    acc = {}
    for s in summaries:
        for split, fields in s.get("metrics", {}).items():
            for f, ms in fields.items():
                for k, v in ms.items():
                    acc.setdefault(split, {}).setdefault(f, {}).setdefault(k, []).append(v)
    out["metrics"] = {sp: {f: {k: _mean_std(v) for k, v in ms.items()} for f, ms in fs.items()}
                      for sp, fs in acc.items()}
    gates = {}
    for s in summaries:
        for f, v in (s.get("gate") or {}).items():
            gates.setdefault(f, []).append(v)
    if gates:
        out["gate"] = {f: sum(v) / len(v) for f, v in gates.items()}
    return out


def _with_cpu_res128(s, seed_dir):
    """Returns (summary with metrics.test_res128 replaced by the CPU metrics, GPU test_res128 metrics)."""
    gpu = s.get("metrics", {}).get("test_res128")
    if gpu is None:
        return s, None
    p = seed_dir / CPU_METRICS
    if not p.exists():
        raise FileNotFoundError(f"{p}: missing; run scripts/d2_recompute_res128.py (GPU test_res128 is invalid)")
    cpu = json.loads(p.read_text(encoding="utf-8"))
    if set(cpu) != set(gpu):
        raise ValueError(f"{p}: fields {sorted(cpu)} differ from summary.json {sorted(gpu)}")
    return {**s, "metrics": {**s["metrics"], "test_res128": cpu}}, gpu


def _finish(root, models, gpu128, runs, profile):
    for m, v in gpu128.items():
        models[m]["test_res128_gpu_invalid"] = _aggregate(v)["metrics"]["test_res128"]
    result = {"profile": profile.name, "runs": dict(runs), "root": str(root), "models": models}
    if gpu128:
        result["test_res128_note"] = TEST_RES128_NOTE
    return result


def collect_from_summaries(root, runs, profile=DEV) -> dict:
    """Dev path: aggregates <root>/<run dir>/seed_*/summary.json for every label -> run dir of `runs`."""
    root = Path(root)
    by_model, gpu128 = {}, {}
    for label, run in runs.items():
        for p in sorted((root / run).glob("seed_*/summary.json")):
            s = json.loads(p.read_text(encoding="utf-8"))
            if s["model"] != label:
                raise ValueError(f"{p}: model {s['model']!r} != run label {label!r}")
            s, gpu = _with_cpu_res128(s, p.parent)
            by_model.setdefault(label, []).append(s)
            if gpu is not None:
                gpu128.setdefault(label, []).append({"seed": s["seed"], "metrics": {"test_res128": gpu}})
    models = {m: _aggregate(v) for m, v in by_model.items()}
    return _finish(root, models, gpu128, runs, profile)


def collect_from_preds(runs: dict, profile, root=PRED_ROOT) -> dict:
    """Per-seed field_metrics on the pred files of the sets test, test_res128 (key test_res128_cpu),
    ood_epstau, ood_T, ood_rib (file keys mapped through profile.key), aggregated like _aggregate.
    n_parameters / wall_s / gate come from the seed's summary.json when present.
    Seeds are seeds_of(run dir); under a non-dev profile a missing pred file raises FileNotFoundError (naming
    run, seed and key). Under dev, OOD / 128² files that were never produced are skipped, as in the summaries."""
    root = Path(root)
    sets = {"test": "test", "test_res128": "test_res128_cpu", "ood_epstau": "ood_epstau", "ood_T": "ood_T",
            "ood_rib": "ood_rib"}
    models = {}
    for label, run in runs.items():
        sums = []
        for seed in seeds_of(run):
            sd = root / run / f"seed_{seed}"
            strict = profile.name != "dev"
            if not (sd / f"pred_{profile.key('test')}.npz").exists():
                if strict:
                    raise FileNotFoundError(f"{label} ({run}) seed {seed}: missing pred_{profile.key('test')}.npz")
                continue
            s = {"seed": seed, "metrics": {}}
            sp = sd / "summary.json"
            if sp.exists():
                raw = json.loads(sp.read_text(encoding="utf-8"))
                s.update({k: raw[k] for k in ("n_parameters", "wall_s", "gate") if k in raw})
            for name, key in sets.items():
                if strict and not (sd / f"pred_{profile.key(key)}.npz").exists():
                    raise FileNotFoundError(f"{label} ({run}) seed {seed}: missing pred_{profile.key(key)}.npz")
                if (sd / f"pred_{profile.key(key)}.npz").exists():
                    e = load_ensemble(run, profile.key(key), (seed,), root)
                    s["metrics"][name] = field_metrics(e.mean, e.y)
            sums.append(s)
        if sums:
            models[label] = _aggregate(sums)
    return _finish(root, models, {}, runs, profile)


def collect(root="outputs/d2nn", runs=None, profile=DEV, name="main_table", out=None) -> dict:
    """Aggregates the runs and writes <out>/<name>.{json,md} (out defaults to root).
    runs: label -> run directory (default: the round-1 run map)."""
    runs = get_runs("r1") if runs is None else dict(runs)
    result = (collect_from_summaries(root, runs, profile) if profile.name == "dev"
              else collect_from_preds(runs, profile, root))
    out = Path(root if out is None else out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out / f"{name}.md").write_text(_markdown(result["models"]), encoding="utf-8")
    return result


def _fmt(stat, nd=3):
    if stat is None:
        return "–"
    if stat["std"] is None:
        return f"{stat['mean']:.{nd}f}"
    return f"{stat['mean']:.{nd}f} ± {stat['std']:.{nd}f}"


def _get(m, split, field, metric):
    return m["metrics"].get(split, {}).get(field, {}).get(metric)


def _markdown(models):
    cols = [("test R² " + f, "test", f, "r2") for f in FIELDS]
    cols += [("test rel L2/var " + f, "test", f, "rel_l2_var") for f in FIELDS]
    cols += [("test@128 (CPU) R² " + f, "test_res128", f, "r2") for f in FIELDS]
    cols += [(f"{o} R² {f}", o, f, "r2") for o in OOD_SETS for f in FIELDS]
    head = ["model", "seeds"] + [c[0] for c in cols] + ["params", "min/seed"]
    lines = [CONVENTION, "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    order = [m for m in MODEL_ORDER if m in models] + sorted(m for m in models if m not in MODEL_ORDER)
    for name in order:
        m = models[name]
        row = [name, str(m["n_seeds"])] + [_fmt(_get(m, sp, f, k)) for _, sp, f, k in cols]
        row.append("–" if m["n_parameters"] is None else f"{m['n_parameters']:,}")
        row.append("–" if m["minutes_per_seed"] is None else f"{m['minutes_per_seed']:.1f}")
        lines.append("| " + " | ".join(row) + " |")
    gated = [(n, models[n]["gate"]) for n in order if models[n].get("gate")]
    if gated:
        lines += ["", "HERO-NO gate values (mean over seeds):", "",
                  "| model | " + " | ".join(FIELDS) + " |", "|---|---|---|---|"]
        for n, g in gated:
            lines.append(f"| {n} | " + " | ".join(f"{g[f]:.3f}" if f in g else "–" for f in FIELDS) + " |")
    lines += ["", "mean ± sample std (ddof=1) over seeds; single-seed rows show the mean only; "
              "– = split not evaluated.", ""]
    dev = [(n, models[n]) for n in order if models[n].get("test_res128_gpu_invalid")]
    if dev:
        lines += [TEST_RES128_NOTE, "", "128² test R², GPU (invalid, shown only to document the correction) vs "
                  "CPU (reported above):", "",
                  "| model | η GPU (invalid) | η CPU | j̃ GPU (invalid) | j̃ CPU |", "|---|---|---|---|---|"]
        for n, m in dev:
            g = m["test_res128_gpu_invalid"]
            lines.append(f"| {n} | {_fmt(g['eta']['r2'], 4)} | {_fmt(_get(m, 'test_res128', 'eta', 'r2'), 4)} | "
                         f"{_fmt(g['jt']['r2'], 4)} | {_fmt(_get(m, 'test_res128', 'jt', 'r2'), 4)} |")
        lines += ["", "Models without spectral (FFT) layers differ only by floating-point precision. The largest such "
                  "difference is UNet's (max relative pointwise difference up to 1.0e-2); a measured check on UNet "
                  "seed 1 (16 test samples at 128²) attributes it to TF32 cuDNN convolutions: GPU inference with "
                  "TF32 on reproduces the stored GPU predictions exactly, and with TF32 off it is within 1.9e-4 of "
                  "the CPU (unet_tf32_check in res128_device_check.json). Per-seed GPU-vs-CPU prediction "
                  "differences are in res128_device_check.json (scripts/d2_recompute_res128.py).", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/d2nn", help="directory holding the run directories")
    ap.add_argument("--profile", default="dev", choices=("dev", "fresh"))
    ap.add_argument("--runs", default="r2", choices=("r1", "r2"))
    ap.add_argument("--out", default=None, help="output directory (default: --root for dev, the profile's "
                    "out_root for fresh)")
    ap.add_argument("--name", default="main_table", help="output file stem")
    args = ap.parse_args()
    prof = get_profile(args.profile)
    out = args.out or (args.root if prof.name == "dev" else str(prof.out_root))
    r = collect(args.root, get_runs(args.runs), prof, args.name, out)
    print(f"collected {len(r['models'])} models: {', '.join(r['models'])}")
