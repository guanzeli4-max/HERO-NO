"""R2 task 9: freeze manifest of the trained runs (pre-registered protocol section 3,
paper/drafts/r2_fresh_protocol.md).

Writes outputs/d2eval/r2_freeze_manifest.json =
  {"created": ISO time (UTC), "git_head": sha,
   "runs": {run: {seed: {"summary_sha256": ..., "best_pt_sha256": ... | null}}}}
for every run of scripts/d2_queue_r2.json (<model> or <model>__<tag>) and every R2 main-table run (RUNS["r2"]).
Seeds: the queue entry's seeds for a queue run, otherwise every existing seed_<k> directory (at least one).
Every listed seed must hold summary.json; best.pt may be absent only for a parameter-free model
(summary["n_parameters"] == 0: the prior), recorded as null. The file is written with LF line endings on every OS,
so its bytes (and SHA-256) equal what git stores.
The fresh sets are predicted (scripts/d2_predict_fresh.py) only after this manifest is committed; that script
re-hashes every file of every requested run against the manifest before any inference.

Run:  python scripts/d2_freeze.py [--runs a,b,...] [--out outputs/d2eval/r2_freeze_manifest.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
for _p in (str(_SRC), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hero_no.d2eval.load import OUT_ROOT  # noqa: E402
from hero_no.d2eval.profiles import RUNS  # noqa: E402
from scripts.d2_predict import PRED_ROOT  # noqa: E402
from scripts.d2_train import run_name  # noqa: E402

QUEUE = _ROOT / "scripts" / "d2_queue_r2.json"
MANIFEST = OUT_ROOT / "r2_freeze_manifest.json"


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head(repo=_ROOT) -> str:
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()


def queue_seeds(queue=QUEUE) -> dict[str, list[int]]:
    """{run directory: sorted seeds} of every queue entry (run directory = <model> or <model>__<tag>)."""
    out: dict[str, list[int]] = {}
    for e in json.loads(Path(queue).read_text(encoding="utf-8")):
        run = run_name(e["model"], e.get("tag"))
        out[run] = sorted(set(out.get(run, [])) | {int(s) for s in e["seeds"]})
    return out


def default_runs(queue=QUEUE) -> list[str]:
    """Every queue run, then every R2 main-table run directory, without duplicates."""
    return list(dict.fromkeys([*queue_seeds(queue), *RUNS["r2"].values()]))


def seeds_of(run, root=PRED_ROOT, qseeds=None) -> list[int]:
    if qseeds and run in qseeds:
        return list(qseeds[run])
    d = Path(root) / run
    seeds = sorted(int(p.name.split("_", 1)[1]) for p in d.glob("seed_*") if p.is_dir()) if d.is_dir() else []
    if not seeds:
        raise FileNotFoundError(f"{run}: no seed_<k> directory under {Path(root)}")
    return seeds


def seed_entry(seed_dir) -> dict:
    seed_dir = Path(seed_dir)
    sp, bp = seed_dir / "summary.json", seed_dir / "best.pt"
    if not sp.exists():
        raise FileNotFoundError(f"{sp}: missing (run absent or unfinished); nothing is frozen")
    if not bp.exists():
        n_par = json.loads(sp.read_text(encoding="utf-8")).get("n_parameters")
        if n_par != 0:
            raise FileNotFoundError(f"{bp}: missing for a model with n_parameters = {n_par}")
    return {"summary_sha256": sha256(sp), "best_pt_sha256": sha256(bp) if bp.exists() else None}


def build_manifest(runs=None, root=PRED_ROOT, out=MANIFEST, queue=QUEUE) -> dict:
    """Hash every listed seed of every run; write the manifest to `out` (None: do not write). Raises before
    writing if any listed seed lacks summary.json (or a trained model lacks best.pt)."""
    qseeds = queue_seeds(queue)
    runs = default_runs(queue) if runs is None else list(dict.fromkeys(runs))
    m = {"created": datetime.now(UTC).isoformat(timespec="seconds"), "git_head": git_head(), "runs": {}}
    for run in runs:
        m["runs"][run] = {str(s): seed_entry(Path(root) / run / f"seed_{s}") for s in seeds_of(run, root, qseeds)}
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(m, indent=2), encoding="utf-8", newline="\n")   # LF: git stores LF
    return m


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="", help="comma-separated run directories (default: queue + RUNS['r2'])")
    ap.add_argument("--out", type=Path, default=MANIFEST)
    ap.add_argument("--root", type=Path, default=PRED_ROOT)
    args = ap.parse_args(argv)
    runs = [r for r in args.runs.split(",") if r] or None
    m = build_manifest(runs, root=args.root, out=args.out)
    n = sum(len(v) for v in m["runs"].values())
    print(f"froze {len(m['runs'])} runs, {n} seed directories at git HEAD {m['git_head']} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
