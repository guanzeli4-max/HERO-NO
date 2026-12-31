"""Resumable D2 dataset generator (spec 3, 4.6; Amendment B, Task B3).

Run (main stage, then the 512^2 reference stage for the in-distribution set):
    python scripts/d2_generate.py --set id --workers W
    python scripts/d2_generate.py --set ood_epstau --workers W      (and ood_T, ood_rib)
    python scripts/d2_generate.py --set id --stage 512 --workers W512
Rerunning a command resumes: samples with /done (or /done512) set are skipped and never rewritten.
Default worker counts come from outputs/d2/generate_sizing.json (workers x peak memory <= 0.6 RAM)."""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")           # one BLAS thread per worker (set before numpy loads)

import argparse  # noqa: E402
import json
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np

from hero_no.d2.coupled import build_problem, is_feasible, solve_coupled
from hero_no.d2.io import IN_RES, create_file, done512_mask, done_mask, write_512, write_sample
from hero_no.d2.sampling import ID_RANGES, OOD_RANGES, draw_sample, evaluate_inputs, fine_inputs

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data" / "d2"
SIZING = ROOT / "outputs" / "d2" / "generate_sizing.json"
OFFSET = {"id": 0, "ood_epstau": 10_000_000, "ood_T": 20_000_000, "ood_rib": 30_000_000,
          "id_fresh": 40_000_000, "ood_epstau_fresh": 50_000_000, "ood_T_fresh": 60_000_000,
          "ood_rib_fresh": 70_000_000}
FRESH_N = {"id_fresh": 640}
FRESH_PARTS = {"cal": 320, "test": 320}
SPLIT = {"train": 960, "val": 160, "cal": 320, "test": 320}
MAIN_RES = (64, 128, 256)
REF_RES = 512
N_REF = 32


def _ranges(set_name):
    base = set_name.removesuffix("_fresh")
    return ID_RANGES if base == "id" else OOD_RANGES[base]


def _one(set_name: str, k: int):
    ranges = _ranges(set_name)
    j = 0
    while True:
        spec = draw_sample(OFFSET[set_name] + 1000 * k + j, ranges)
        ok, m = is_feasible(spec)
        if ok:
            break
        j += 1
    fine = fine_inputs(spec)
    inputs = {n: evaluate_inputs(spec, n, fine=fine)[1] for n in IN_RES}
    native = {n: solve_coupled(build_problem(spec, n, fine=fine)) for n in MAIN_RES}
    return k, spec, inputs, native, j, m


def _star(args):
    return _one(*args)


def _write_splits(out_path: Path, n_samples: int) -> None:
    perm = np.random.default_rng(42).permutation(n_samples).tolist()
    cuts = np.cumsum([0] + list(SPLIT.values()))
    splits = {name: sorted(perm[a:b]) for name, a, b in zip(SPLIT, cuts[:-1], cuts[1:])}
    (out_path.parent / "splits_id.json").write_text(json.dumps(splits), encoding="utf-8")


def _write_fresh_splits(out_path: Path, n: int) -> None:
    perm = np.random.default_rng(42).permutation(n).tolist()
    cuts = np.cumsum([0] + list(FRESH_PARTS.values()))
    splits = {name: sorted(perm[a:b]) for name, a, b in zip(FRESH_PARTS, cuts[:-1], cuts[1:])}
    (Path(out_path).parent / "splits_id_fresh.json").write_text(json.dumps(splits), encoding="utf-8")


def generate(set_name: str, n_samples: int, out_path, workers: int = 1) -> dict:
    out_path = Path(out_path)
    if not out_path.exists():
        create_file(out_path, n_samples, set_name)
    todo = [k for k, d in enumerate(done_mask(out_path)) if not d]
    jobs = [(set_name, k) for k in todo]
    failed, rejected = [], 0

    def _store(k, spec, inputs, native, j, m):
        nonlocal rejected
        rejected += j
        failed.extend((k, n) for n, r in native.items() if not r.converged)
        write_sample(out_path, k, spec, inputs, native, j, m, label_from=max(native))

    if workers > 1 and jobs:
        with Pool(workers) as pool:
            for out in pool.imap_unordered(_star, jobs):
                _store(*out)
                print(f"sample {out[0]} done", flush=True)
    else:
        for job in jobs:
            _store(*_one(*job))
    if set_name == "id" and n_samples == sum(SPLIT.values()):
        _write_splits(out_path, n_samples)
    if set_name == "id_fresh" and n_samples == FRESH_N["id_fresh"]:
        _write_fresh_splits(out_path, n_samples)
    return {"done": int(done_mask(out_path).sum()), "rejected_total": rejected, "failed": failed}


def _solve_ref(seed: int):
    spec = draw_sample(seed, ID_RANGES)
    return solve_coupled(build_problem(spec, REF_RES))


def _star_ref(args):
    k, seed = args
    return k, _solve_ref(seed)


def generate_512(out_path, n_ref: int = N_REF, workers: int = 1) -> dict:
    out_path = Path(out_path)
    done, done512 = done_mask(out_path), done512_mask(out_path)
    with h5py.File(out_path, "r") as f:
        seeds = f["scalars/seed"][:]
    jobs = [(k, int(seeds[k])) for k in range(min(n_ref, done.size)) if done[k] and not done512[k]]
    failed = []

    def _store(k, r):
        if not r.converged:
            failed.append(k)
        write_512(out_path, k, r)

    if workers > 1 and jobs:
        with Pool(workers) as pool:
            for k, r in pool.imap_unordered(_star_ref, jobs):
                _store(k, r)
                print(f"ref512 sample {k} done", flush=True)
    else:
        for job in jobs:
            _store(*_star_ref(job))
    return {"done512": int(done512_mask(out_path).sum()), "failed": failed}


def _default_workers(stage: str) -> int:
    try:
        return int(json.loads(SIZING.read_text(encoding="utf-8"))["workers"][stage])
    except Exception:
        return 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=list(OFFSET))
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--stage", choices=("main", "512"), default="main")
    a = ap.parse_args()
    out = Path(a.out) if a.out else DATA / f"d2_{a.set}.h5"
    workers = a.workers or _default_workers(a.stage)
    if a.stage == "512":
        if a.set != "id":
            raise SystemExit("the 512^2 reference stage is defined for the in-distribution set only")
        rep = generate_512(out, N_REF, workers)
        tag = f"{a.set}_512"
    else:
        n = a.n or (sum(SPLIT.values()) if a.set == "id" else FRESH_N.get(a.set, 200))
        rep = generate(a.set, n, out, workers)
        tag = a.set
    print(json.dumps(rep, indent=2))
    (ROOT / "outputs" / "d2").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "d2" / f"generate_{tag}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
