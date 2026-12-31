"""Plan 2b Task 11: parameters, latency, throughput, peak GPU memory vs the FV solver wall time.

Per model (seed-0 checkpoint, 64^2 inputs, test split): parameter count, latency at batch 1 (median / p90 over
synchronized forward passes), throughput at batch 64 (samples/s), peak GPU memory (torch max_memory_allocated:
weights + activations + input batch). HERO-NO is also timed as a 5-member ensemble (seeds 0-4 run one after the
other inside one timed call; measured, not 5x assumed). The FV solver is timed on 8 test samples regenerated from
scalars/seed with draw_sample / build_problem(fine=fine_inputs) / solve_coupled at n=64 and n=256, with one BLAS
thread (OMP/MKL/OPENBLAS_NUM_THREADS=1 set before numpy is imported, as in scripts/d2_generate.py). Speedup =
solver median / model median; the training labels are the 256^2 solve, the 64^2 solve is reported separately.
CPU load (psutil, 1 s) is recorded before every measurement block. 64^2 only: 128^2 GPU timings of FFT models
carry the cuFFT batched C2R artefact (see scripts/d2_predict.py) and are not reported.

--models a,b restricts the measured models (labels of --runs; default: all of them). --merge measures only the
listed models and inserts them into the existing <out>/efficiency.{json,md}: every other entry (hardware, models,
ensembles, solver, speedup rows) is kept as is, the solver is not re-run, speedups of the new models use the stored
solver medians, and the new measurement's own GPU state is recorded under "merged".

Run:  python scripts/d2_efficiency.py [--no-solver] [--runs {r1,r2}] [--models fno_res --merge] [--out DIR]
Out:  <out>/efficiency.{json,md} (default outputs/d2eval)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"                     # hard-set, before numpy loads

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT / "src"), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hero_no.d2.coupled import build_problem, solve_coupled  # noqa: E402
from hero_no.d2.sampling import ID_RANGES, draw_sample, fine_inputs  # noqa: E402
from hero_no.d2nn.dataset import DATA_DIR, load_split  # noqa: E402
from hero_no.d2eval.profiles import get_runs  # noqa: E402
from scripts.d2_predict import load_model  # noqa: E402
from scripts.d2_train import _to  # noqa: E402

PRED_ROOT = _ROOT / "outputs" / "d2nn"
OUT = _ROOT / "outputs" / "d2eval"
N_SOLVER = 8


def time_model(model, x, phys, reps=200, warmup=20, device="cuda"):
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    ts = []
    with torch.no_grad():
        for i in range(warmup + reps):
            sync()
            t0 = time.perf_counter()
            model(x, phys)
            sync()
            if i >= warmup:
                ts.append((time.perf_counter() - t0) * 1e3)
    ts = np.asarray(ts)
    return {"median_ms": float(np.median(ts)), "p90_ms": float(np.percentile(ts, 90))}


def cpu_load():
    return float(psutil.cpu_percent(interval=1.0))


def _batch(ds, n, dev):
    x, _, phys = _to(next(iter(DataLoader(ds, batch_size=n))), dev)
    return x, phys


def measure_model(name, dev, ds, seeds=(0,), reps=200, shared_prior=False, run=None):
    """Efficiency record of `name` (one model, or an ensemble of the given seeds); checkpoints of run dir `run`."""
    models = []
    for s in seeds:
        ck = PRED_ROOT / (run or name) / f"seed_{s}" / "best.pt"
        if name != "prior" and not ck.exists():
            raise FileNotFoundError(ck)             # never fall back to random weights
        models.append(load_model(name, None, ck if name != "prior" else None, dev).eval())
    n_par = sum(p.numel() for p in models[0].parameters())

    def call(x, phys):
        for m in models:
            m(x, phys)

    if shared_prior:
        def call(x, phys):                           # noqa: F811  timing-only structural lower bound
            v0, _ = models[0].prior_fields(x, phys)
            for m in models:
                v = m.l2(v0)
                v = m.l3.forward_aux(v, x)
                v = m.l4.forward_aux(v, x)
                m.prior_gate * v + (1.0 - m.prior_gate) * v0

    rec = {"parameters": n_par, "members": len(models), "cpu_percent_b1": cpu_load()}
    torch.cuda.synchronize()
    rec["baseline_mem_mb"] = torch.cuda.memory_allocated() / 2**20   # weights (+ nothing else yet)
    x1, p1 = _batch(ds, 1, dev)
    torch.cuda.reset_peak_memory_stats()
    rec["latency_b1"] = time_model(call, x1, p1, reps=reps, warmup=20, device=dev)
    rec["peak_mem_mb_b1"] = torch.cuda.max_memory_allocated() / 2**20
    rec["cpu_percent_b64"] = cpu_load()
    del x1, p1
    x64, p64 = _batch(ds, 64, dev)                   # allocated only after the b=1 peak was read
    torch.cuda.reset_peak_memory_stats()
    t = time_model(call, x64, p64, reps=max(reps // 4, 20), warmup=10, device=dev)
    rec["latency_b64"] = t
    rec["throughput_b64_per_s"] = 64 / (t["median_ms"] / 1e3)
    rec["peak_mem_mb_b64"] = torch.cuda.max_memory_allocated() / 2**20
    del models
    torch.cuda.empty_cache()
    return rec


def solver_samples(ds, k=N_SOLVER, data_dir=DATA_DIR):
    with h5py.File(Path(data_dir) / "d2_id.h5", "r") as f:
        seeds = f["scalars/seed"][:]
    idx = [int(i) for i in ds.indices[:k]]
    return idx, [int(seeds[i]) for i in idx]


def verify_spec(idx, seeds, data_dir=DATA_DIR):
    """Raise unless the regenerated spec equals the stored scalars and the stored 64^2 inputs of every row."""
    from hero_no.d2.sampling import evaluate_inputs
    with h5py.File(Path(data_dir) / "d2_id.h5", "r") as f:
        for i, sd in zip(idx, seeds):
            spec = draw_sample(sd, ID_RANGES)
            for key in f["scalars"]:
                if key in ("seed", "rejected", "feas_xmin"):
                    continue
                a, b = float(getattr(spec, key)), float(f[f"scalars/{key}"][i])
                if not np.isclose(a, b, rtol=1e-6, atol=0):
                    raise ValueError(f"row {i}: spec.{key}={a} != stored {b}")
            _, inp = evaluate_inputs(spec, 64, fine=fine_inputs(spec))
            from hero_no.d2.grid import cell_average
            for name in ("eps_tau", "sigma", "lam", "chan"):
                got = getattr(inp, name)
                if name in ("sigma", "lam"):             # stored depth-averaged from 4n AFL rows (io.write_sample)
                    got = cell_average(got, 4, 1)
                if not np.allclose(got, f[f"res64/inputs/{name}"][i], rtol=1e-5, atol=1e-12):
                    raise ValueError(f"row {i}: regenerated 64^2 input {name} differs from the stored one")
    return True


def time_solver(seeds, n):
    ts, conv, fine_ts = [], [], []
    for sd in seeds:
        spec = draw_sample(sd, ID_RANGES)
        t0 = time.perf_counter()
        fine = fine_inputs(spec)
        fine_ts.append(time.perf_counter() - t0)     # timed separately, NOT inside wall_s
        t0 = time.perf_counter()
        r = solve_coupled(build_problem(spec, n, fine=fine))
        ts.append(time.perf_counter() - t0)
        conv.append(bool(r.converged))
    return {"n": n, "wall_s": ts, "fine_inputs_s": fine_ts, "median_s": float(np.median(ts)),
            "min_s": float(min(ts)), "max_s": float(max(ts)), "converged": conv}


def solver_worker(out, idx, seeds):
    """Runs in a subprocess with the BLAS thread variables hard-set to 1 in its environment."""
    info = {"env": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}
    try:
        import threadpoolctl
        info["threadpool"] = threadpoolctl.threadpool_info()
    except ImportError:
        info["threadpool"] = None
    info["spec_verified_rows"] = idx if verify_spec(idx, seeds) else []
    info["cpu_percent_before"] = cpu_load()
    info["n64"] = time_solver(seeds, 64)
    info["n256"] = time_solver(seeds, 256)
    info["cpu_percent_after"] = float(psutil.cpu_percent(interval=1.0))
    Path(out).write_text(json.dumps(info), encoding="utf-8")


def run_solver_subprocess(idx, seeds):
    env = dict(os.environ)
    env.update({v: "1" for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "solver.json"
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--solver-worker", str(out),
                        "--indices", ",".join(map(str, idx)), "--seeds", ",".join(map(str, seeds))],
                       env=env, check=True)
        return json.loads(out.read_text(encoding="utf-8"))


def gpu_state():
    q = "utilization.gpu,memory.used,clocks.sm,clocks.mem,power.draw,pstate,temperature.gpu"
    try:
        o = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                           capture_output=True, text=True).stdout.strip()
    except OSError:
        return {"raw": "n/a"}
    return {"fields": q, "raw": o}


def device_info():
    """Hardware identity of a measurement: GPU name (or "cpu"), torch and CUDA versions (the fields of
    res["hardware"] that identify the measured device and software)."""
    return {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__, "cuda": torch.version.cuda}


def sci(x):
    e = int(np.floor(np.log10(x)))
    return f"{x / 10 ** e:.1f}x10^{e}"


def fmt_md(res):
    hw = res["hardware"]
    L = ["# Efficiency: parameters, latency, throughput, memory vs the FV solver", "",
         f"Hardware: CPU `{hw['cpu']}` ({hw['cpu_threads_logical']} logical threads), GPU `{hw['gpu']}`, "
         f"torch {hw['torch']}, CUDA {hw['cuda']}, {hw['os']}. Inference at 64x64, fp32, batch 1 and 64, "
         "seed-0 checkpoints, forward pass only. 128x128 GPU timings are not reported (cuFFT batched C2R artefact "
         "for FFT models).", "",
         f"Measurement state: {res['conditions']}", "",
         "Scope: model timings are the GPU forward pass with inputs already on the device; they exclude channel "
         "packing, data loading, the fine-field generation (`fine_inputs`) that produces the model inputs, and all "
         "training and dataset-generation cost. Peak memory is `torch.cuda.max_memory_allocated` (weights + "
         "activations + that batch's input); it excludes cuFFT plan workspace and the CUDA context, so it "
         "understates FNO and HERO-NO.", "",
         "| model | parameters | latency b=1 median / p90 (ms) | throughput b=64 (samples/s) | peak GPU mem b=1 / b=64 (MB) | CPU load before b=1 / b=64 (%) |",
         "|---|---|---|---|---|---|"]
    rows = list(res["models"].items())
    if "heronet_ensemble5" in res:
        rows.append(("heronet 5-member ensemble (independent, upper bound)", res["heronet_ensemble5"]))
    if "heronet_ensemble5_shared_prior" in res:
        rows.append(("heronet 5-member, shared prior (timing-only lower bound)", res["heronet_ensemble5_shared_prior"]))
    for k, r in rows:
        npar = r["parameters"] * r["members"]
        L.append(f"| {k} | {npar:,} | {r['latency_b1']['median_ms']:.2f} / {r['latency_b1']['p90_ms']:.2f} | "
                 f"{r['throughput_b64_per_s']:.0f} | {r['peak_mem_mb_b1']:.0f} / {r['peak_mem_mb_b64']:.0f} | "
                 f"{r['cpu_percent_b1']:.0f} / {r['cpu_percent_b64']:.0f} |")
    if "merged" in res:
        L += ["", "Merged measurements (taken separately from the table above, under the conditions listed here): "
              + "; ".join(f"{k}: {v['conditions']}" for k, v in res["merged"].items())]
    L += ["", "The 5-member ensemble runs the five seed checkpoints independently, one after the other, inside one "
          "timed call; each member recomputes its own prior (the prior depends on the member through its L1 K "
          "factors), so this is an upper bound for an ensemble. The shared-prior row is timing-only: the prior is "
          "evaluated once (with the first member's K) and the five L2-L4 residual stacks run on it; it is not the "
          "same prediction as the true ensemble and bounds the cost from below."]
    if "ensemble_estimate" in res:
        L.append(f"Arithmetic estimate from measured parts: prior-only {res['ensemble_estimate']['prior_ms']:.2f} ms + "
                 f"5 x (single member - prior) = {res['ensemble_estimate']['shared_ms']:.2f} ms.")
    s = res.get("solver")
    if s:
        t64, t256 = s["n64"], s["n256"]
        L += ["", f"## FV solver wall time (subprocess, BLAS threads hard-set to 1, {len(s['seeds'])} test samples, dataset indices {s['indices']})",
              "", "| grid | median (s) | min - max (s) | all converged |", "|---|---|---|---|"]
        for t in (t64, t256):
            L.append(f"| {t['n']}^2 | {t['median_s']:.2f} | {t['min_s']:.2f} - {t['max_s']:.2f} | {all(t['converged'])} |")
        L += ["", "Timer scope: `build_problem` + `solve_coupled`. Fine-field generation (`fine_inputs`) is excluded from "
              f"these timings; it took a median of {np.median(t256['fine_inputs_s']):.2f} s per sample (timed separately). "
              "Specs regenerated from `scalars/seed` were verified against the stored scalars and stored 64^2 inputs "
              f"for all {len(s['spec_verified_rows'])} rows. CPU load before / after the solver block: "
              f"{s['cpu_percent_before']:.0f} / {s['cpu_percent_after']:.0f} %. Thread environment: `{s['env']}`.", "",
              "## Speedup (solver time / batch-1 model median)", "",
              "Median over 8 samples, with the range from the fastest to the slowest solve.", "",
              "| model | vs 256^2 label solve | vs 64^2 solve |", "|---|---|---|"]
        for k, r in res["speedup"].items():
            L.append(f"| {k} | ~{sci(r['vs_256'])} (range {sci(r['vs_256_min'])} - {sci(r['vs_256_max'])}) | "
                     f"~{sci(r['vs_64'])} (range {sci(r['vs_64_min'])} - {sci(r['vs_64_max'])}) |")
        L += ["", "The training labels come from the 256^2 solve, so the 256^2 column is the like-for-like comparison; "
               "the 64^2 solve is the same-grid-size reference. Solver time is one sample on one CPU core; model "
               "time is the GPU forward pass of one sample, so the comparison is across different hardware."]
    return "\n".join(L) + "\n"


def speedup_entry(solver, latency_ms):
    m = latency_ms / 1e3
    return {"vs_256": solver["n256"]["median_s"] / m, "vs_256_min": solver["n256"]["min_s"] / m,
            "vs_256_max": solver["n256"]["max_s"] / m, "vs_64": solver["n64"]["median_s"] / m,
            "vs_64_min": solver["n64"]["min_s"] / m, "vs_64_max": solver["n64"]["max_s"] / m}


def merge_models(a, names, runs, dev, ds):
    """Measure `names` only and insert them into the existing efficiency.json / .md under a.out."""
    jp = a.out / "efficiency.json"
    res = json.loads(jp.read_text(encoding="utf-8"))
    dev_info = device_info()
    diff = {k: (res["hardware"].get(k), v) for k, v in dev_info.items() if res["hardware"].get(k) != v}
    if diff:
        raise ValueError("--merge: this machine differs from the hardware of the existing efficiency.json "
                         f"(stored, now): {diff}; timings from different hardware must not share a table")
    gs = gpu_state()
    merged = res.setdefault("merged", {})
    new = {}
    for name in names:
        r = measure_model(name, dev, ds, reps=a.reps, run=runs[name])
        new[name] = r
        res["models"][name] = r
        merged[name] = {"hardware": dev_info, "gpu_state_before": gs, "conditions": (
            f"measured separately and merged; nvidia-smi before start ({gs.get('fields', '')}): {gs['raw']}; "
            f"reps {a.reps}; CPU load per row as in the table")}
        print(name, r["parameters"], r["latency_b1"], f"{r['throughput_b64_per_s']:.0f}/s",
              f"{r['peak_mem_mb_b64']:.0f} MB", flush=True)
    if "speedup" in res and "solver" in res:        # model rows first (existing order), then the new ones, then the rest
        old = res["speedup"]
        sp = {k: v for k, v in old.items() if k in res["models"]}
        sp.update({n: speedup_entry(res["solver"], r["latency_b1"]["median_ms"]) for n, r in new.items()})
        sp.update({k: v for k, v in old.items() if k not in sp})
        res["speedup"] = sp
    jp.write_text(json.dumps(res, indent=2), encoding="utf-8")
    (a.out / "efficiency.md").write_text(fmt_md(res), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-solver", dest="solver", action="store_false")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--runs", default="r2", choices=("r1", "r2"))
    ap.add_argument("--models", default=None, help="comma-separated labels of --runs (default: all)")
    ap.add_argument("--merge", action="store_true",
                    help="measure only --models and insert them into the existing efficiency.json/.md")
    ap.add_argument("--solver-worker", default=None)
    ap.add_argument("--indices", default="")
    ap.add_argument("--seeds", default="")
    a = ap.parse_args(argv)
    if a.merge and not a.models:
        ap.error("--merge requires --models (it measures only the listed models; stale ensemble/solver entries "
                 "would otherwise be left behind)")
    if a.solver_worker:
        solver_worker(a.solver_worker, [int(v) for v in a.indices.split(",")], [int(v) for v in a.seeds.split(",")])
        return
    dev = "cuda"
    runs = get_runs(a.runs)
    names = [m for m in (a.models.split(",") if a.models else runs) if m]
    bad = [m for m in names if m not in runs]
    if bad:
        raise ValueError(f"unknown model labels {bad} for --runs {a.runs}; valid: {list(runs)}")
    ds = load_split("test", res=64)
    if a.merge:
        return merge_models(a, names, runs, dev, ds)
    gs0 = gpu_state()
    res = {"hardware": {"cpu": platform.processor(), "cpu_threads_logical": psutil.cpu_count(),
                        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                        "cuda": torch.version.cuda, "os": platform.platform()},
           "resolution": 64, "reps": a.reps, "gpu_state_before": gs0, "models": {}}
    res["conditions"] = (f"no other job of ours on the GPU; nvidia-smi before start ({gs0.get('fields', '')}): "
                         f"{gs0['raw']}. CPU load (psutil.cpu_percent over 1 s) is listed per row; another unrelated "
                         "CPU job may run occasionally.")
    for name in names:
        r = measure_model(name, dev, ds, reps=a.reps, run=runs[name])
        res["models"][name] = r
        print(name, r["parameters"], r["latency_b1"], f"{r['throughput_b64_per_s']:.0f}/s",
              f"{r['peak_mem_mb_b64']:.0f} MB", flush=True)
    e = measure_model("heronet", dev, ds, seeds=(0, 1, 2, 3, 4), reps=a.reps)
    res["heronet_ensemble5"] = e
    print("ensemble5", e["latency_b1"], f"{e['throughput_b64_per_s']:.0f}/s", flush=True)
    es = measure_model("heronet", dev, ds, seeds=(0, 1, 2, 3, 4), reps=a.reps, shared_prior=True)
    res["heronet_ensemble5_shared_prior"] = es
    print("ensemble5 shared prior", es["latency_b1"], flush=True)
    pm, hm = res["models"]["prior"]["latency_b1"]["median_ms"], res["models"]["heronet"]["latency_b1"]["median_ms"]
    res["ensemble_estimate"] = {"prior_ms": pm, "shared_ms": pm + 5 * (hm - pm)}
    res["gpu_state_after"] = gpu_state()
    if a.solver:
        idx, seeds = solver_samples(ds)
        s = run_solver_subprocess(idx, seeds)
        s.update({"indices": idx, "seeds": seeds})
        res["solver"] = s
        print("solver", s["n64"]["median_s"], s["n256"]["median_s"], flush=True)
        res["speedup"] = {}
        for k, r in list(res["models"].items()) + [("heronet 5-member ensemble (independent)", e),
                                                   ("heronet 5-member, shared prior (timing-only)", es)]:
            m = r["latency_b1"]["median_ms"] / 1e3
            res["speedup"][k] = {"vs_256": s["n256"]["median_s"] / m, "vs_256_min": s["n256"]["min_s"] / m,
                                 "vs_256_max": s["n256"]["max_s"] / m, "vs_64": s["n64"]["median_s"] / m,
                                 "vs_64_min": s["n64"]["min_s"] / m, "vs_64_max": s["n64"]["max_s"] / m}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "efficiency.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (a.out / "efficiency.md").write_text(fmt_md(res), encoding="utf-8")


if __name__ == "__main__":
    main()
