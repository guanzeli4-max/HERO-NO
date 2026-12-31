"""Full-dataset verification report (spec 4.3, 4.6; Amendment B, Task B6).

Per set: samples done, converged per resolution, rejected feasibility draws; GCI (Celik 2008,
gci_three) per QoI on 64/128/256 for every sample (and 128/256/512 on the reference subset):
median, p95, max, fraction < 1 %, count of oscillatory / non-monotone sequences; 64^2 discretization
error per field = rel L2 of the native 64^2 solution vs the labels (cell averages of the 256^2
solution), normalized by the label's in-sample variation — the number the paper puts next to the
surrogate error. Writes outputs/d2/dataset_report.{json,md}. The development sets only: the fresh sets
(d2_*_fresh.h5) are never opened in this mode.

--fresh (R2 protocol, fresh sets d2_*_fresh.h5): flags and scalars only, never a field, input or label array
(the fresh sets are not looked at before the freeze). Per set: n, done, converged per resolution among done,
rejected feasibility draws, valid = done and 256^2 converged (the loader rule, hero_no.d2nn.dataset.valid_indices);
for d2_id_fresh also n and valid per split of splits_id_fresh.json. Writes outputs/d2/dataset_report_fresh.json.

Run:  python scripts/d2_dataset_report.py [FILE.h5 ...]
      python scripts/d2_dataset_report.py --fresh [FILE.h5 ...]"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from hero_no.d2.gci import gci_three
from hero_no.d2.io import QOIS
from hero_no.d2nn.dataset import FRESH_FILE, FRESH_SPLITS, valid_indices

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data" / "d2"
OUT = ROOT / "outputs" / "d2"
FIELDS = ("x_s", "p_s", "eta", "jt")
MAIN_RES = (64, 128, 256)


def _is_fresh(h5) -> bool:
    return Path(h5).stem.endswith("_fresh")


def _gci_stats(f, levels, rows):
    out = {}
    for q in QOIS:
        vals = [f[f"res{n}/native/qoi/{q}"][:] for n in levels]          # coarse, mid, fine
        g, osc, div = [], 0, 0
        for i in rows:
            r = gci_three(float(vals[2][i]), float(vals[1][i]), float(vals[0][i]))
            g.append(r["gci_fine"])
            osc += r["oscillatory"]
            div += r["diverging"]
        g = np.asarray(g)
        out[q] = {"median": float(np.median(g)), "p95": float(np.percentile(g, 95)), "max": float(g.max()),
                  "frac_below_1pct": float(np.mean(g < 0.01)), "n_oscillatory": int(osc),
                  "n_nonmonotone": int(div), "n": int(g.size)}
    return out


def _disc_err(f, rows):
    out = {}
    for k in FIELDS:
        lab = f[f"res64/labels/{k}"][rows].astype(np.float64)
        nat = f[f"res64/native/{k}"][rows].astype(np.float64)
        spread = np.linalg.norm(lab - lab.mean(axis=(1, 2), keepdims=True), axis=(1, 2))
        e = np.linalg.norm(nat - lab, axis=(1, 2)) / np.maximum(spread, 1e-30)
        out[k] = {"median": float(np.median(e)), "p95": float(np.percentile(e, 95)), "max": float(e.max())}
    return out


def report_file(h5) -> dict:
    with h5py.File(h5, "r") as f:
        done = f["done"][:]
        rows = np.flatnonzero(done)
        conv = {n: int(f[f"res{n}/native/converged"][rows].sum()) for n in (64, 128, 256)}
        ok_rows = [i for i in rows if all(f[f"res{n}/native/converged"][i] for n in (64, 128, 256))]
        rep = {"n": int(done.size), "done": int(done.sum()), "converged": conv,
               "rejected_total": int(f["scalars/rejected"][rows].sum()),
               "gci_64_128_256": _gci_stats(f, (64, 128, 256), ok_rows),
               "disc_err_64_vs_labels": _disc_err(f, np.asarray(ok_rows))}
        d512 = f["done512"][:]
        ref = [i for i in np.flatnonzero(d512) if f["res512/native/converged"][i]]
        if ref:
            rep["gci_128_256_512"] = _gci_stats(f, (128, 256, 512), ref)
            rep["n_ref512"] = len(ref)
    return rep


def report_fresh_file(h5, splits=None) -> dict:
    """Fresh set: reads the done and converged flags and scalars/rejected only. splits: {name: indices} (id_fresh)."""
    with h5py.File(h5, "r") as f:
        done = f["done"][:]
        rows = np.flatnonzero(done)
        conv = {n: int(f[f"res{n}/native/converged"][rows].sum()) for n in MAIN_RES}
        rejected = int(f["scalars/rejected"][rows].sum())
    rep = {"n": int(done.size), "done": int(done.sum()), "converged": conv, "rejected_total": rejected,
           "valid": len(valid_indices(h5, range(done.size))[0])}
    if splits is not None:
        rep["splits"] = {k: {"n": len(v), "valid": len(valid_indices(h5, v)[0])} for k, v in splits.items()}
    return rep


def to_markdown(rep: dict) -> str:
    L = ["# D2 dataset verification report\n"]
    for name, r in rep.items():
        L += [f"## {name}", f"done {r['done']}/{r['n']}; converged {r['converged']}; rejected draws {r['rejected_total']}", ""]
        for key in ("gci_64_128_256", "gci_128_256_512"):
            if key not in r:
                continue
            L += [f"GCI {key[4:].replace('_', '/')} (fine-grid, relative)", "",
                  "| QoI | median | p95 | max | frac < 1 % | oscillatory | non-monotone |", "|---|---|---|---|---|---|---|"]
            L += [f"| {q} | {v['median']:.2e} | {v['p95']:.2e} | {v['max']:.2e} | {v['frac_below_1pct']:.3f} | "
                  f"{v['n_oscillatory']} | {v['n_nonmonotone']} |" for q, v in r[key].items()]
            L.append("")
        L += ["64^2 discretization error (native 64^2 vs labels, rel L2 / in-sample variation)", "",
              "| field | median | p95 | max |", "|---|---|---|---|"]
        L += [f"| {k} | {v['median']:.2e} | {v['p95']:.2e} | {v['max']:.2e} |" for k, v in r["disc_err_64_vs_labels"].items()]
        L.append("")
    return "\n".join(L) + "\n"


def main(files=None) -> dict:
    """Development sets: dataset_report.{json,md}. Refuses fresh files (their labels are not read before the freeze)."""
    files = files or [h for h in sorted(DATA.glob("d2_*.h5")) if not _is_fresh(h)]
    fresh = [str(h) for h in files if _is_fresh(h)]
    if fresh:
        raise ValueError(f"fresh set(s) {fresh}: use --fresh (flags only; labels are not read before the freeze)")
    rep = {Path(h).stem: report_file(h) for h in files}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dataset_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    md = to_markdown(rep)
    (OUT / "dataset_report.md").write_text(md, encoding="utf-8")
    print(md)
    return rep


def main_fresh(files=None) -> dict:
    """Fresh sets: dataset_report_fresh.json (flags and scalars only)."""
    files = files or sorted(DATA.glob("d2_*_fresh.h5"))
    bad = [str(h) for h in files if not _is_fresh(h)]
    if bad:
        raise ValueError(f"not a fresh set: {bad}")
    rep = {}
    for h in files:
        splits = None
        if Path(h).name == FRESH_FILE:
            splits = json.loads((Path(h).parent / FRESH_SPLITS).read_text(encoding="utf-8"))
        rep[Path(h).stem] = report_fresh_file(h, splits)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dataset_report_fresh.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    for name, r in rep.items():
        print(f"{name}: n {r['n']}, done {r['done']}, converged {r['converged']}, valid {r['valid']}, rejected draws "
              f"{r['rejected_total']}" + "".join(f"; {k} {v['valid']}/{v['n']} valid" for k, v in
                                                 r.get("splits", {}).items()))
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--fresh", action="store_true", help="fresh sets: flags and scalars only")
    a = ap.parse_args()
    (main_fresh if a.fresh else main)(a.files or None)
