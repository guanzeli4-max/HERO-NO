"""R2 task 9: manifest-guarded CPU inference on the fresh sets (pre-registered protocol sections 3 and 5,
paper/drafts/r2_fresh_protocol.md).

Before any inference (and before any fresh data file is opened):
  1. the device is the CPU (protocol: fresh predictions are made on CPU at every resolution);
  2. the freeze manifest (scripts/d2_freeze.py, outputs/d2eval/r2_freeze_manifest.json) exists, lies in this
     repository (git rev-parse --show-toplevel in its directory is `repo`, default the hero_no root), is tracked by
     git and has no staged or unstaged change against HEAD (git ls-files --error-unmatch; git diff --quiet HEAD --);
  3. every requested run is in the manifest, and the SHA-256 of summary.json and best.pt of every frozen seed of
     it equals the manifest entry (null = best.pt absent);
  4. no output file exists (guard_overwrite; --force overwrites, nothing is ever deleted).
Any failure raises (RuntimeError for 2-3) and nothing is written. Check 3 is repeated for each seed immediately
before its model is loaded, so weights changed after the up-front check are never used.

Then, for every requested run and every seed frozen for it, the model is built from summary.json (model +
model_kw) with best.pt (scripts/d2_predict.load_run) and predicts, batch 8:
  64^2:  id_fresh_cal, id_fresh_test, ood_epstau_fresh, ood_T_fresh, ood_rib_fresh -> pred_<key>.npz
  128^2: id_fresh_cal, id_fresh_test                                         -> pred_<key>_res128_cpu.npz
into <root>/<run>/seed_<k>/ (arrays pred, y, index; the names of FRESH.keymap in hero_no.d2eval.profiles).
<out_root>/predictions_manifest.json records {"created", "git_head", "freeze_manifest",
"freeze_manifest_sha256", "pred_root", "files": {path relative to pred_root: sha256}}; it is rewritten after
every file (LF line endings on every OS), and entries of an earlier call with the same freeze manifest and
pred_root are kept.

Run:  python scripts/d2_predict_fresh.py [--runs heronet,fno__b18k,...] [--manifest PATH] [--force]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
for _p in (str(_SRC), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hero_no.d2eval.profiles import FRESH, RUNS  # noqa: E402
from hero_no.d2nn.dataset import DATA_DIR, load_key  # noqa: E402
from scripts.d2_freeze import MANIFEST, git_head, sha256  # noqa: E402
from scripts.d2_predict import PRED_ROOT, guard_overwrite, infer, load_run, out_path  # noqa: E402

KEYS64 = ("id_fresh_cal", "id_fresh_test", "ood_epstau_fresh", "ood_T_fresh", "ood_rib_fresh")
KEYS128 = ("id_fresh_cal", "id_fresh_test")
JOBS = tuple((k, 64, "") for k in KEYS64) + tuple((k, 128, "_cpu") for k in KEYS128)   # (key, res, suffix)
PRED_MANIFEST = "predictions_manifest.json"
REPO = _ROOT         # the freeze manifest must be committed in this repository
BATCH = 8


def _git(args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)


def _same_dir(a, b) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def verify_committed(path, repo=REPO) -> None:
    """RuntimeError unless `path` lies in the git repository `repo`, is tracked, and equals its HEAD version (no
    staged or unstaged change). git prints forward-slash paths on Windows, so the toplevel is compared with
    os.path.samefile, not as a string."""
    p = Path(path).resolve()
    cwd = p.parent if p.parent.is_dir() else None
    top = _git(["rev-parse", "--show-toplevel"], cwd) if cwd is not None else None
    if top is None or top.returncode or not _same_dir(top.stdout.strip(), repo):
        found = "none" if top is None or top.returncode else top.stdout.strip()
        raise RuntimeError(f"{p}: freeze manifest not in the repository {Path(repo)} (git toplevel: {found})")
    if _git(["ls-files", "--error-unmatch", "--", p.name], cwd).returncode:
        raise RuntimeError(f"{p}: freeze manifest not tracked by git; commit it before predicting the fresh sets")
    d = _git(["diff", "--quiet", "HEAD", "--", p.name], cwd)
    if d.returncode == 1:
        raise RuntimeError(f"{p}: freeze manifest has uncommitted changes; commit it before predicting the fresh sets")
    if d.returncode:
        raise RuntimeError(f"{p}: git diff against HEAD failed (exit {d.returncode}): {d.stderr.strip()}")


def _current_hashes(seed_dir) -> dict:
    d = Path(seed_dir)
    return {"summary_sha256": sha256(d / "summary.json") if (d / "summary.json").exists() else None,
            "best_pt_sha256": sha256(d / "best.pt") if (d / "best.pt").exists() else None}


def _seed_matches(root, run, seed, ref) -> bool:
    now = _current_hashes(Path(root) / run / f"seed_{seed}")
    return now["summary_sha256"] is not None and now == {k: ref.get(k) for k in now}


def verify_freeze(manifest_path, runs, root=PRED_ROOT) -> dict[str, dict[int, dict]]:
    """{run: {frozen seed: manifest entry}} after checking every hash of every requested run; RuntimeError on any
    mismatch."""
    m = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    frozen = m.get("runs", {})
    missing = [r for r in runs if r not in frozen or not frozen[r]]
    if missing:
        raise RuntimeError(f"runs {missing} are not in the freeze manifest {manifest_path}")
    bad = [f"{run}/seed_{s}" for run in runs for s, ref in frozen[run].items() if not _seed_matches(root, run, s, ref)]
    if bad:
        raise RuntimeError(f"hash mismatch against the freeze manifest {manifest_path}: {bad}")
    return {run: {int(s): ref for s, ref in sorted(frozen[run].items(), key=lambda t: int(t[0]))} for run in runs}


def _check_data(data_dir) -> None:
    for key, res, _ in JOBS:
        ds = load_key(key, res, data_dir)
        if not len(ds) or not ds.has_labels:
            raise ValueError(f"{key} at res {res}: {len(ds)} valid samples, labels present = {ds.has_labels}")


def _start_pred_manifest(path, manifest_path, root, force) -> dict:
    fm = {"freeze_manifest": Path(manifest_path).as_posix(), "freeze_manifest_sha256": sha256(manifest_path),
          "pred_root": Path(root).as_posix()}
    files = {}
    if Path(path).exists():
        old = json.loads(Path(path).read_text(encoding="utf-8"))
        same = all(old.get(k) == v for k, v in fm.items() if k != "freeze_manifest")
        if same:
            files = old.get("files", {})
        elif not force:
            raise FileExistsError(f"{path} records another freeze manifest or pred root; pass --force to overwrite")
    return {"created": None, "git_head": git_head(), **fm, "files": files}


def _write_pred_manifest(path, pm) -> None:
    pm["created"] = datetime.now(UTC).isoformat(timespec="seconds")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(pm, indent=2), encoding="utf-8", newline="\n")


def predict_fresh(runs=None, manifest_path=MANIFEST, root=PRED_ROOT, data_dir=DATA_DIR, device="cpu", force=False,
                  out_root=FRESH.out_root, require_committed=True, batch=BATCH, repo=REPO) -> list[Path]:
    """Predict the fresh sets for every frozen seed of `runs` (default: the R2 main table). Returns the paths
    written. All checks (module docstring) run before any fresh data file is opened."""
    if torch.device(device).type != "cpu":
        raise ValueError(f"device {device!r}: fresh-set predictions are made on the cpu (protocol section 5)")
    runs = list(dict.fromkeys(RUNS["r2"].values() if runs is None else runs))
    mp = Path(manifest_path)
    if not mp.is_file():
        raise RuntimeError(f"{mp}: freeze manifest missing; run scripts/d2_freeze.py and commit its output first")
    if require_committed:
        verify_committed(mp, repo)
    frozen = verify_freeze(mp, runs, root)
    for run in runs:
        for s in frozen[run]:
            for key, res, sfx in JOBS:
                guard_overwrite(out_path(root, run, s, key, res, sfx), force)
    pm_path = Path(out_root) / PRED_MANIFEST
    pm = _start_pred_manifest(pm_path, mp, root, force)
    _check_data(data_dir)
    written = []
    for run in runs:
        for s, ref in frozen[run].items():
            if not _seed_matches(root, run, s, ref):          # re-check right before the weights are loaded
                raise RuntimeError(f"hash mismatch against the freeze manifest {mp}: {run}/seed_{s} changed after "
                                   "the up-front check; nothing was predicted for it")
            model = load_run(run, s, device, root)
            for key, res, sfx in JOBS:
                dst = out_path(root, run, s, key, res, sfx)
                t0 = time.perf_counter()
                p, y, idx = infer(model, key, res, device, data_dir, batch, label=f"{run}/seed_{s}")
                np.savez_compressed(dst, pred=p, y=y, index=idx)
                pm["files"][dst.relative_to(root).as_posix()] = sha256(dst)
                _write_pred_manifest(pm_path, pm)
                written.append(dst)
                print(f"{run} seed {s} {key}@{res}: n={len(idx)} -> {dst}  ({time.perf_counter() - t0:.1f} s)",
                      flush=True)
    return written


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="", help="comma-separated run directories (default: RUNS['r2'] values)")
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--force", action="store_true", help="overwrite existing fresh prediction files")
    ap.add_argument("--out-root", type=Path, default=FRESH.out_root)
    ap.add_argument("--root", type=Path, default=PRED_ROOT)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = ap.parse_args(argv)
    runs = [r for r in args.runs.split(",") if r] or None
    t0 = time.perf_counter()
    written = predict_fresh(runs=runs, manifest_path=args.manifest, root=args.root, data_dir=args.data_dir,
                            device=args.device, force=args.force, out_root=args.out_root)
    print(f"{len(written)} fresh prediction files; manifest -> {Path(args.out_root) / PRED_MANIFEST}; "
          f"wall time {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
