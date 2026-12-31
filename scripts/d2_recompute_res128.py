"""Plan 2b Task 6c: device-independent 128^2 evaluation. Recompute every 128^2 test prediction on the CPU.

Why: neuralop's SpectralConv multiplies the kept modes by unconstrained complex weights, so the ky = 0
column of the half spectrum is not Hermitian-consistent. torch.fft.irfftn on CUDA (cuFFT C2R) at
128x128 resolves that ambiguity differently once a call batches >= 32 two-dimensional transforms
(batch x channels; relative difference up to ~0.1), while CPU irfftn equals the explicitly
Hermitian-symmetrized result (the canonical C2R projection). The irfftn paths agree to 3e-7 at 64^2 and
full-model GPU vs CPU predictions at 64^2 differ at TF32 level (<= 6.4e-4 of the field max), so training and
every 64^2 result are unaffected; every 128^2 prediction made on the GPU (pred_test_res128.npz and the
test_res128 metrics in summary.json) is an implementation artefact. Those files are kept for audit and
never modified.

Targets every finished seed directory outputs/d2nn/<run>/seed_<s>/ (main and tagged runs). A directory
without summary.json may still be training and is skipped. The model is built from summary["model"] and
summary["model_kw"] (main runs carry no model_kw) with the weights of best.pt; the parameter-free
prior-only model has no best.pt and is rebuilt as is. fno_res runs are built the same way (summary["model"] =
"fno_res"); the target-mean/std buffers y_mean / y_std are persistent buffers restored by load_state_dict. Writes, per seed directory, only:
  pred_test_res128_cpu.npz   pred, y, index (Plan 2a layout)
  metrics_res128_cpu.json    field_metrics(pred, y)
An existing pred_test_res128_cpu.npz (Task 6b) is reused, not re-predicted; existing outputs are skipped
unless --force is given. --force never overwrites the Task 6b files (heronet and fno, seeds 0-4), which back
the committed cp_target outputs: for those it only recomputes the metrics from the existing file, unless
--force-overwrite-task6b is also given. The run also writes outputs/d2nn/res128_device_check.json (per run and seed:
GPU vs CPU field metrics and the GPU-vs-CPU prediction difference) and prints the per-run table.

Run:  python scripts/d2_recompute_res128.py [--runs a,b,...] [--force [--force-overwrite-task6b]] [--threads 8]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
for _p in (str(_SRC), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hero_no.d2nn.dataset import DATA_DIR  # noqa: E402
from hero_no.d2nn.metrics import field_metrics  # noqa: E402
from scripts.d2_predict import PRED_ROOT, infer, load_model  # noqa: E402

FIELDS = ("x_h2", "eta", "jt")
PRED_NAME = "pred_test_res128_cpu.npz"
METRICS_NAME = "metrics_res128_cpu.json"
GPU_NAME = "pred_test_res128.npz"
CHECK_NAME = "res128_device_check.json"
# Recorded measurement (not re-run by this script; it needs the GPU): why UNet, which has no FFT layers,
# differs from the CPU by up to 1e-2 relative at 128^2.
UNET_TF32_CHECK = {
    "measured": "2026-10-15, Task 6c, RTX 4060, torch CUDA vs CPU (8 threads)",
    "protocol": ("unet seed 1 best.pt; first 16 samples of the 128^2 test split; batch 8; max over fields of "
                 "max|a - b| / max|b| per field; GPU inference repeated with torch.backends.cudnn.allow_tf32 and "
                 "torch.backends.cuda.matmul.allow_tf32 both True (PyTorch default for cuDNN) and both False"),
    "stored_gpu_file_vs_cpu": 9.756e-3,
    "gpu_tf32_on_vs_stored_gpu_file": 0.0,
    "gpu_tf32_on_vs_cpu": 9.710e-3,
    "gpu_tf32_off_vs_cpu": 1.942e-4,
    "gpu_tf32_off_vs_stored_gpu_file": 9.805e-3,
    "conclusion": ("the UNet GPU-vs-CPU difference is reproduced exactly by TF32 cuDNN convolutions and drops to "
                   "1.9e-4 with TF32 off: floating-point precision, not the cuFFT C2R artefact"),
    "r2_effect": ("full 128^2 test split, all 5 seeds (runs.unet below): |R2 GPU - R2 CPU| per seed <= 9.2e-4 "
                  "(x_h2), 4.8e-3 (eta), 7.0e-4 (jt); the 5-seed mean R2 changes by 9e-4 (eta) and 1e-4 (jt)"),
}
TASK6B_FILES = frozenset((r, s) for r in ("heronet", "fno") for s in range(5))   # back cp_target (Task 6b)
FFT_MODELS = ("heronet", "fno", "fno_res")   # spectral layers: fno, fno_res (same neuralop FNO) and HERO-NO L4 (neuralop FNO), HERO-NO L2 (irfft2); lno is attention-based


def _cpu_only(device) -> None:
    if torch.device(device).type != "cpu":
        raise ValueError(f"device {device!r}: the 128^2 recompute runs on the cpu only "
                         "(cuFFT batched C2R at 128^2 is not Hermitian-canonical)")


def compare_preds(gpu: np.ndarray, cpu: np.ndarray) -> dict:
    """GPU-vs-CPU prediction difference: max |d| overall, and per field max |d_f| / max |gpu_f| (max over
    fields reported with the field it comes from), and the global relative L2 ||d|| / ||gpu||."""
    g, c = gpu.astype(np.float64), cpu.astype(np.float64)
    if g.shape != c.shape:
        raise ValueError(f"shape mismatch GPU {g.shape} vs CPU {c.shape}")
    d = np.abs(c - g)
    rel = [float(d[:, i].max() / max(np.abs(g[:, i]).max(), 1e-30)) for i in range(len(FIELDS))]
    i_max = int(np.argmax(rel))
    return {"max_abs_diff": float(d.max()), "max_rel_diff": rel[i_max], "max_rel_diff_field": FIELDS[i_max],
            "max_rel_diff_per_field": dict(zip(FIELDS, rel)),
            "rel_l2": float(np.linalg.norm(c - g) / max(np.linalg.norm(g), 1e-30))}


def finished_seed_dirs(root=PRED_ROOT, runs=None):
    """[(run, seed, dir)] of every seed directory holding summary.json, sorted by run then seed."""
    root = Path(root)
    if runs:
        missing = [r for r in runs if not (root / r).is_dir()]
        if missing:
            raise FileNotFoundError(f"no run directory for {missing} under {root}")
    out = []
    for d in root.glob("*/seed_*"):
        run = d.parent.name
        if runs and run not in runs:
            continue
        if d.is_dir() and (d / "summary.json").exists():
            out.append((run, int(d.name.split("_", 1)[1]), d))
    return sorted(out, key=lambda t: (t[0], t[1]))


def recompute_seed(seed_dir, device="cpu", data_dir=DATA_DIR, batch=8, force=False, force_task6b=False) -> dict:
    """CPU 128^2 test prediction and metrics for one finished seed directory. Returns a comparison row.

    force re-predicts, except for the Task 6b files (TASK6B_FILES), whose prediction is kept and whose metrics
    are recomputed from it (status "protected_task6b"); force_task6b lifts that protection."""
    _cpu_only(device)
    seed_dir = Path(seed_dir)
    summary = json.loads((seed_dir / "summary.json").read_text(encoding="utf-8"))
    pred_p, met_p, gpu_p = seed_dir / PRED_NAME, seed_dir / METRICS_NAME, seed_dir / GPU_NAME
    key = (seed_dir.parent.name, int(seed_dir.name.split("_", 1)[1]))
    protect = force and not force_task6b and key in TASK6B_FILES and pred_p.exists()
    t0 = time.perf_counter()
    if pred_p.exists() and (not force or protect):
        z = np.load(pred_p)
        p, y, idx = z["pred"], z["y"], z["index"]
        status = "protected_task6b" if protect else ("skip" if met_p.exists() else "metrics_only")
    else:
        ck = seed_dir / "best.pt"
        model = load_model(summary["model"], summary.get("model_kw"), ck if ck.exists() else None, device)
        p, y, idx = infer(model, "test", 128, device, data_dir, batch, label=str(seed_dir))
        status = "computed"
    if p.shape[-1] != 128 or not np.isfinite(p).all():
        raise ValueError(f"{seed_dir}: CPU prediction is not a finite 128^2 field (shape {p.shape})")
    gpu = None
    if gpu_p.exists():
        gpu = np.load(gpu_p)
        if not np.array_equal(gpu["index"], idx):
            raise ValueError(f"{seed_dir}: index of {PRED_NAME} differs from {GPU_NAME}")
        if not np.array_equal(gpu["y"], y):
            raise ValueError(f"{seed_dir}: labels of {PRED_NAME} differ from {GPU_NAME}")
    if status == "computed":
        np.savez_compressed(pred_p, pred=p, y=y, index=idx)
    if status == "skip":
        cpu_m = json.loads(met_p.read_text(encoding="utf-8"))
    else:
        cpu_m = field_metrics(p, y)
        met_p.write_text(json.dumps(cpu_m, indent=2), encoding="utf-8")
    return {"run": seed_dir.parent.name, "seed": int(seed_dir.name.split("_", 1)[1]), "model": summary["model"],
            "tag": summary.get("tag"), "status": status, "n": int(len(idx)), "wall_s": time.perf_counter() - t0,
            "gpu": summary.get("metrics", {}).get("test_res128"), "cpu": cpu_m,
            "diff": None if gpu is None else compare_preds(gpu["pred"], p)}


def run_all(root=PRED_ROOT, data_dir=DATA_DIR, runs=None, force=False, device="cpu", batch=8,
            force_task6b=False) -> list:
    _cpu_only(device)
    rows = []
    for run, seed, d in finished_seed_dirs(root, runs):
        r = recompute_seed(d, device, data_dir, batch, force, force_task6b)
        if r["status"] == "protected_task6b":
            print(f"{run} seed {seed}: --force keeps {PRED_NAME} (Task 6b file, backs cp_target); metrics "
                  "recomputed from it; pass --force-overwrite-task6b to re-predict", flush=True)
        diff = "–" if r["diff"] is None else f"{r['diff']['max_rel_diff']:.2e} ({r['diff']['max_rel_diff_field']})"
        print(f"{run:<24} seed {seed}  {r['status']:<12} n={r['n']}  max rel |dpred| GPU vs CPU {diff}"
              f"  ({r['wall_s']:.1f} s)", flush=True)
        rows.append(r)
    return rows


def _r2(m, f):
    return None if m is None else m[f]["r2"]


def table(rows) -> list:
    """Per-run lines: mean over seeds of GPU and CPU eta / jt R^2 at 128^2, and the max relative
    prediction difference over seeds."""
    by = {}
    for r in rows:
        by.setdefault(r["run"], []).append(r)
    lines = [f"{'run':<24} {'seeds':>5}  {'eta R2 GPU':>10} {'eta R2 CPU':>10}  {'jt R2 GPU':>10} {'jt R2 CPU':>10}"
             f"  {'max rel dpred':>13}", "-" * 92]

    def mean(v):
        v = [x for x in v if x is not None]
        return f"{sum(v) / len(v):10.4f}" if v else f"{'–':>10}"
    for run in sorted(by):
        rs = by[run]
        diffs = [r["diff"]["max_rel_diff"] for r in rs if r["diff"] is not None]
        lines.append(f"{run:<24} {len(rs):>5}  {mean([_r2(r['gpu'], 'eta') for r in rs])} "
                     f"{mean([_r2(r['cpu'], 'eta') for r in rs])}  {mean([_r2(r['gpu'], 'jt') for r in rs])} "
                     f"{mean([_r2(r['cpu'], 'jt') for r in rs])}  "
                     f"{(f'{max(diffs):13.2e}' if diffs else f'{chr(8211):>13}')}")
    return lines


def write_check(rows, root=PRED_ROOT) -> Path:
    """Merge the comparison rows into <root>/res128_device_check.json (keyed run -> seed)."""
    p = Path(root) / CHECK_NAME
    old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    runs = old.get("runs", {})
    for r in rows:
        runs.setdefault(r["run"], {})[str(r["seed"])] = {k: r[k] for k in ("model", "tag", "n", "gpu", "cpu", "diff")}
    out = {"note": ("GPU = Plan 2a/2b training-time pred_test_res128.npz and summary.json test_res128 metrics "
                    "(cuFFT batched C2R artefact at 128^2, invalid; kept for audit). CPU = "
                    f"{PRED_NAME} / {METRICS_NAME} (canonical Hermitian C2R). max_rel_diff = max over fields "
                    "of max|cpu - gpu| / max|gpu| per field."),
           "fft_models": list(FFT_MODELS),
           "unet_tf32_check": UNET_TF32_CHECK,
           "runs": {k: dict(sorted(v.items(), key=lambda t: int(t[0]))) for k, v in sorted(runs.items())}}
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return p


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="", help="comma-separated run names (default: every finished run)")
    ap.add_argument("--force", action="store_true",
                    help="re-predict existing outputs, except the Task 6b files (heronet and fno seeds 0-4, which "
                         "back the committed cp_target outputs): for those only the metrics are recomputed from "
                         "the existing prediction")
    ap.add_argument("--force-overwrite-task6b", action="store_true",
                    help="with --force, also re-predict and overwrite the Task 6b files")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--root", type=Path, default=PRED_ROOT)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = ap.parse_args(argv)
    if args.force_overwrite_task6b and not args.force:
        ap.error("--force-overwrite-task6b requires --force")
    _cpu_only(args.device)
    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    runs = [r for r in args.runs.split(",") if r] or None
    rows = run_all(args.root, args.data_dir, runs, args.force, args.device, args.batch, args.force_overwrite_task6b)
    p = write_check(rows, args.root)
    print("\n128^2 test, GPU (invalid, cuFFT artefact) vs CPU (canonical); R^2 means over seeds")
    print("\n".join(table(rows)))
    counts = {s: sum(r["status"] == s for r in rows) for s in ("computed", "metrics_only", "skip", "protected_task6b")}
    print(f"\n{len(rows)} seed directories: {counts}; check -> {p}; wall time {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
