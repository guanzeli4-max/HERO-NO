"""Validation-curve aggregate of every R1 and R2 run.

Per run: epochs, optimizer updates (0 for an untrained run with n_parameters == 0), mean and sample s.d.
(ddof=1; null with one seed) of val_history per epoch over seeds, best_val_nmse mean and s.d., best_epoch per
seed. Per retrained label (BUDGET_12K): ratio_b18k_vs_12k = mean best_val_nmse(<label>__b18k) / mean
best_val_nmse(<label>). Reads outputs/d2nn/<run>/seed_<k>/summary.json only; nothing is trained or evaluated.
A missing run or seed, or val_history lengths that differ between seeds of one run, raise.

Run:  python scripts/d2_val_curves.py [--runs {r1,r2,all}] [--out FILE]
Out:  outputs/d2eval/val_curves.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from hero_no.d2eval.profiles import RUNS, seeds_of  # noqa: E402
from scripts.d2_model_config import BUDGET_12K, PRED_ROOT, optimizer_steps  # noqa: E402

OUT = ROOT / "outputs" / "d2eval" / "val_curves.json"


def _sd(a, axis=0):
    a = np.asarray(a, float)
    return None if a.shape[axis] < 2 else a.std(axis=axis, ddof=1)


def _run(run, root, seeds):
    ss = []
    for s in seeds:
        f = Path(root) / run / f"seed_{s}" / "summary.json"
        if not f.exists():
            raise FileNotFoundError(f"{run}: {f} missing (run absent or unfinished)")
        ss.append(json.loads(f.read_text(encoding="utf-8")))
    lens = {len(d["val_history"]) for d in ss}
    if len(lens) != 1:
        raise ValueError(f"{run}: val_history lengths differ between seeds {list(seeds)}: "
                         f"{[len(d['val_history']) for d in ss]}")
    for k in ("epochs", "n_train", "batch", "n_parameters"):
        if len({d[k] for d in ss}) != 1:
            raise ValueError(f"{run}: {k} differs between seeds: {[d[k] for d in ss]}")
    d0 = ss[0]
    H = np.array([d["val_history"] for d in ss], float)
    b = np.array([d["best_val_nmse"] for d in ss], float)
    sd, bsd = _sd(H), _sd(b)
    updates = 0 if d0["n_parameters"] == 0 else optimizer_steps(d0["epochs"], d0["n_train"], d0["batch"])[1]
    return {"epochs": d0["epochs"], "budget_updates": updates, "seeds": [int(s) for s in seeds],
            "mean": H.mean(0).tolist(), "sd": None if sd is None else sd.tolist(),
            "best_val_nmse": {"mean": float(b.mean()), "sd": None if bsd is None else float(bsd)},
            "best_epoch": {str(s): int(d["best_epoch"]) for s, d in zip(seeds, ss)}}


def compute(runs, root=PRED_ROOT, seeds=seeds_of) -> dict:
    out = {"runs": {r: _run(r, root, seeds(r)) for r in runs}, "ratio_b18k_vs_12k": {}}
    for m in BUDGET_12K:
        if m in out["runs"] and f"{m}__b18k" in out["runs"]:
            out["ratio_b18k_vs_12k"][m] = (out["runs"][f"{m}__b18k"]["best_val_nmse"]["mean"]
                                           / out["runs"][m]["best_val_nmse"]["mean"])
    out["meta"] = {"root": str(root), "sd": "sample s.d. (ddof=1) over seeds; null with one seed",
                   "budget_updates": "epochs * ceil(n_train / batch); 0 when n_parameters == 0"}
    return out


def run_set(which: str) -> list[str]:
    names = ("r1", "r2") if which == "all" else (which,)
    return list(dict.fromkeys(r for n in names for r in RUNS[n].values()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="all", choices=("r1", "r2", "all"))
    ap.add_argument("--out", default=None, help="output file (default: outputs/d2eval/val_curves.json)")
    a = ap.parse_args(argv)
    d = compute(run_set(a.runs))
    d["meta"]["runs"] = a.runs
    out = Path(a.out) if a.out else OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d, indent=1), encoding="utf-8")
    for r, v in d["runs"].items():
        print(r, v["epochs"], v["budget_updates"], v["best_val_nmse"])
    print("ratio_b18k_vs_12k", d["ratio_b18k_vs_12k"])


if __name__ == "__main__":
    main()
