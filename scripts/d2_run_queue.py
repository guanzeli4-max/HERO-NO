"""Plan 2b: resumable sequential runner over a JSON queue of d2_train.py runs (one subprocess per run)."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def expand(queue: list[dict]) -> list[dict]:
    return [{"model": e["model"], "seed": s, "tag": e.get("tag"), "model_kw": e.get("model_kw", {}),
             "n_train": e.get("n_train", 0), "epochs": e.get("epochs"), "lr": e.get("lr")}
            for e in queue for s in e["seeds"]]


def run_name(model: str, tag: str | None) -> str:
    """Identical to d2_train.run_name (kept here to avoid importing torch; a test asserts equality)."""
    return model if not tag else f"{model}__{tag}"


def log_name(queue_path: Path) -> str:
    return f"queue_{Path(queue_path).stem.removeprefix('d2_queue_')}.log"


def run_dir(job: dict, out: Path) -> Path:
    return Path(out) / run_name(job["model"], job["tag"]) / f"seed_{job['seed']}"


def pending(jobs: list[dict], out: Path) -> list[dict]:
    return [j for j in jobs if not (run_dir(j, out) / "summary.json").exists()]


def _cmd(j: dict, out: Path) -> list[str]:
    c = [PY, str(ROOT / "scripts" / "d2_train.py"), "--model", j["model"], "--seed", str(j["seed"]),
         "--out", str(out)]
    if j["tag"]:
        c += ["--tag", j["tag"]]
    if j["model_kw"]:
        c += ["--model-kw", json.dumps(j["model_kw"])]
    if j["n_train"]:
        c += ["--n-train", str(j["n_train"])]
    if j["epochs"]:
        c += ["--epochs", str(j["epochs"])]
    if j["lr"]:
        c += ["--lr", str(j["lr"])]
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=Path, default=ROOT / "scripts" / "d2_queue_2b.json")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "d2nn")
    a = ap.parse_args()
    log = a.out / log_name(a.queue)
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = pending(expand(json.loads(a.queue.read_text(encoding="utf-8"))), a.out)
    failed = []
    with log.open("a", encoding="utf-8") as fh:
        for j in jobs:
            name = f"{run_name(j['model'], j['tag'])} seed {j['seed']}"
            fh.write(f"=== START {name} {dt.datetime.now().isoformat(timespec='seconds')}\n")
            fh.flush()
            r = subprocess.run(_cmd(j, a.out), cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
            tag = "OK" if r.returncode == 0 else f"FAILED exit={r.returncode}"
            if r.returncode:
                failed.append(name)
            fh.write(f"=== {tag} {name} {dt.datetime.now().isoformat(timespec='seconds')}\n")
            fh.flush()
        fh.write(f"=== ALL DONE failed={failed}\n")


if __name__ == "__main__":
    main()
