"""Plan 2b Task 6b: inference only. Re-predict a split with a trained run checkpoint (main or tagged run).

Builds the model of outputs/d2nn/<run>/seed_<s>/ from its summary.json (summary["model"] and
summary["model_kw"]; R2 task 9) and loads best.pt (absent only for the parameter-free prior). A summary without
model_kw (runs trained before R2) is rebuilt with {} for a main run; for a tagged run (<model>__<tag>) the
configuration cannot be reconstructed and predict() raises ValueError. Predicts load_key(<split>, res=<res>)
(dev splits and dev OOD sets) with the same batching and phys
handling as scripts/d2_train.py (_predict / _to), and writes outputs/d2nn/<run>/seed_<s>/<name> with
arrays pred, y, index (Plan 2a layout). <name> follows Plan 2a: pred_<split><suffix>.npz at 64^2 and
pred_<split>_res<res><suffix>.npz otherwise. --suffix (default "") keeps a re-prediction apart from a
Plan 2a file of the same name: the CPU re-prediction of the 128^2 test split is pred_test_res128_cpu.npz.
Plan 2a's GPU pred_test_res128.npz is an implementation artefact, not a valid measurement: neuralop's
SpectralConv multiplies the kept modes by unconstrained complex weights, so the ky = 0 column of the half
spectrum is not Hermitian-consistent, and torch.fft.irfftn on CUDA at 128x128 with >= 32 batched
transforms resolves that ambiguity differently from CPU (relative difference 0.117). The irfftn paths agree
to 3e-7 at 64^2; full-model GPU vs CPU predictions at 64^2 differ at TF32 level (<= 6.4e-4 of the field max;
measured for heronet and fno, seeds 0-1, test split). The CPU result equals the explicitly
Hermitian-symmetrized irfftn to 3e-8, i.e. the canonical C2R projection.
An existing output is never overwritten unless --force is given; the guard is checked for every seed
before any inference. --verify predicts and compares against the existing file and writes nothing. The
tolerance is per field: max|pred - ref| <= ATOL + RTOL * max|ref| over the split, with ATOL = 1e-5 and
RTOL = 2e-3. RTOL is relative because the references may be GPU-made (Plan 2a training-time files): a CPU
re-prediction then differs at TF32 level (<= 6.4e-4 of the field max at 64^2, absolute up to 1.5e-2 in the
j~ field), which an absolute 1e-5 would flag; 2e-3 stays far below the 0.117 cuFFT artefact at 128^2.
load_model / infer are the shared internals; scripts/d2_recompute_res128.py reuses them for tagged runs
(model + model_kw from summary.json) and the parameter-free prior (no best.pt).
Fresh-set keys (id_fresh_*, *_fresh; R2 protocol) are refused by predict() and the CLI: fresh sets are predicted only
by scripts/d2_predict_fresh.py, after the freeze-manifest, commit and hash checks. infer() itself accepts them
(d2_predict_fresh.py uses it).

Run:  python scripts/d2_predict.py --run heronet --split cal --res 128 [--seeds 0,1,2,3,4] [--device cpu]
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
from hero_no.d2eval.profiles import FRESH  # noqa: E402
from hero_no.d2nn.baselines import build  # noqa: E402
from hero_no.d2nn.dataset import DATA_DIR, load_key  # noqa: E402
from scripts.d2_train import _predict  # noqa: E402

PRED_ROOT = _ROOT / "outputs" / "d2nn"
ATOL = 1e-5
RTOL = 2e-3      # --verify: per-field tolerance ATOL + RTOL * max|ref| (GPU-made references, TF32)


def out_path(root, run, seed, split, res, suffix="") -> Path:
    """Plan 2a naming: pred_<split>.npz at 64^2, pred_<split>_res<res>.npz otherwise (+ suffix)."""
    tail = "" if res == 64 else f"_res{res}"
    return Path(root) / run / f"seed_{seed}" / f"pred_{split}{tail}{suffix}.npz"


def is_fresh_key(split) -> bool:
    """True for a fresh-set key (R2 protocol): contains "fresh" or is a FRESH profile prediction key."""
    return "fresh" in str(split) or str(split) in FRESH.keymap.values()


def _refuse_fresh(split) -> None:
    if is_fresh_key(split):
        raise ValueError(f"{split}: fresh-set key; fresh sets are predicted only by scripts/d2_predict_fresh.py "
                         "(freeze manifest, commit and hash checks)")


def guard_overwrite(path, force: bool) -> None:
    """Raise FileExistsError if `path` exists and force is False. Never deletes anything."""
    if Path(path).exists() and not force:
        raise FileExistsError(f"{path} exists; pass --force to overwrite")


def load_model(model_name, model_kw, ckpt, device="cpu"):
    """build(model_name, **model_kw) on `device`, with the weights of `ckpt` loaded.

    ckpt may be None only for a parameter-free model (the prior-only model has no best.pt)."""
    dev = torch.device(device)
    model = build(model_name, **(model_kw or {})).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    if ckpt is None or not Path(ckpt).exists():
        if n_par:
            raise FileNotFoundError(f"{ckpt}: checkpoint missing for {model_name} ({n_par} parameters)")
        return model
    model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=False)["model"])
    return model


def infer(model, split, res, device="cpu", data_dir=DATA_DIR, batch=8, label="model"):
    """Returns (pred float32, y float32, index int) of `model` on load_key(split, res)."""
    ds = load_key(split, res, data_dir)
    if not len(ds):
        raise ValueError(f"{split} at res {res}: empty dataset")
    if not ds.has_labels:
        raise ValueError(f"{split} at res {res}: no labels in the data file")
    p, y = _predict(model, ds, torch.device(device), batch)
    if not np.isfinite(p).all():
        raise ValueError(f"{label}/{split}@{res}: non-finite predictions")
    return p, y, np.asarray(ds.indices)


def run_spec(run, seed, root=PRED_ROOT) -> tuple[str, dict]:
    """(model name, model_kw) of one seed of a run, from its summary.json.

    model_kw absent (runs trained before R2): {} for a main run; ValueError for a tagged run, whose
    configuration cannot be reconstructed."""
    sp = Path(root) / run / f"seed_{seed}" / "summary.json"
    summary = json.loads(sp.read_text(encoding="utf-8"))
    kw = summary.get("model_kw")
    if kw is None:
        if "__" in run:
            raise ValueError(f"{run}: {sp} has no model_kw; the tagged run's configuration cannot be reconstructed")
        kw = {}
    return summary["model"], kw


def load_run(run, seed, device="cpu", root=PRED_ROOT):
    """Model of one seed of a run (main or tagged): run_spec() + best.pt (absent only for a parameter-free model)."""
    name, kw = run_spec(run, seed, root)
    ck = Path(root) / run / f"seed_{seed}" / "best.pt"
    return load_model(name, kw, ck, device)        # load_model accepts a missing ckpt only for 0 parameters


def predict(run, seed, split, res, device="cpu", root=PRED_ROOT, data_dir=DATA_DIR, batch=8):
    """Returns (pred float32, y float32, index int) for one seed of a run (main or tagged). Dev keys only:
    a fresh-set key raises ValueError (use scripts/d2_predict_fresh.py)."""
    _refuse_fresh(split)
    model = load_run(run, seed, device, root)
    return infer(model, split, res, device, data_dir, batch, label=f"{run}/seed_{seed}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--res", type=int, required=True)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify", action="store_true",
                    help="compare with the existing output file (or, if absent, the unsuffixed one); write nothing")
    ap.add_argument("--root", type=Path, default=PRED_ROOT)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = ap.parse_args(argv)
    _refuse_fresh(args.split)                         # before any file is read or written
    seeds = [int(s) for s in args.seeds.split(",") if s]
    ok, dsts, refs = True, {}, {}
    for s in seeds:                                   # all checks before any inference
        dst = out_path(args.root, args.run, s, args.split, args.res, args.suffix)
        if args.verify:
            ref_p = dst if dst.exists() else out_path(args.root, args.run, s, args.split, args.res)
            if not ref_p.exists():
                raise FileNotFoundError(f"--verify: no reference file {dst} or {ref_p}")
            refs[s] = ref_p
        else:
            guard_overwrite(dst, args.force)
        dsts[s] = dst
    for s in seeds:
        dst, ref_p = dsts[s], refs.get(s)
        t0 = time.perf_counter()
        p, y, idx = predict(args.run, s, args.split, args.res, args.device, args.root, args.data_dir, args.batch)
        dt = time.perf_counter() - t0
        if args.verify:
            ref = np.load(ref_p)
            same_idx = np.array_equal(ref["index"], idx)
            same_y = same_idx and np.array_equal(ref["y"], y)
            if same_idx:
                rp = ref["pred"].astype(np.float64)
                errs = [float(np.abs(rp[:, f] - p[:, f]).max()) for f in range(rp.shape[1])]
                mxs = [float(np.abs(rp[:, f]).max()) for f in range(rp.shape[1])]
                err, within = max(errs), all(e <= ATOL + RTOL * m for e, m in zip(errs, mxs))
                rel = max(e / m if m > 0 else float("inf") for e, m in zip(errs, mxs))
            else:
                err, within, rel = float("nan"), False, float("nan")
            good = same_idx and same_y and within
            ok &= good
            print(f"{args.run} seed {s} {args.split}@{args.res}: verify vs {ref_p.name}  index_equal={same_idx} "
                  f"y_equal={same_y} max|dpred|={err:.3e} (max over fields of |dpred|/max|ref| = {rel:.2e}, "
                  f"rtol {RTOL:g})  {'OK' if good else 'MISMATCH'}  ({dt:.1f} s)", flush=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dst, pred=p, y=y, index=idx)
            print(f"{args.run} seed {s} {args.split}@{args.res}: n={len(idx)} -> {dst}  ({dt:.1f} s)", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
