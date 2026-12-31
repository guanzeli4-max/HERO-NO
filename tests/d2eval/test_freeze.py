"""Task 9: R2 freeze manifest (protocol section 3): SHA-256 of every summary.json / best.pt and the git HEAD."""
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from hero_no.d2eval.profiles import RUNS

REPO = Path(__file__).resolve().parents[2]


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _seed(root, run, seed, n_par=10, best=True):
    d = root / run / f"seed_{seed}"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"model": run.split("__")[0], "seed": seed, "n_parameters": n_par}))
    if best:
        (d / "best.pt").write_bytes(f"{run}-{seed}".encode())
    return d


def test_manifest_hashes(tmp_path):
    from scripts.d2_freeze import build_manifest
    root = tmp_path / "runs"
    for s in range(5):
        _seed(root, "fno_res", s)                       # queue run: seeds 0-4 from d2_queue_r2.json
    _seed(root, "fno_res", 7)                           # not a queue seed: not frozen
    _seed(root, "heronet", 0)                           # not a queue run: every existing seed directory
    _seed(root, "heronet", 2)
    _seed(root, "prior__S1", 0, n_par=0, best=False)    # parameter-free: no best.pt
    out = tmp_path / "m" / "r2_freeze_manifest.json"

    m = build_manifest(["fno_res", "heronet", "prior__S1"], root=root, out=out)

    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    assert m["git_head"] == head and m["created"]
    assert set(m["runs"]) == {"fno_res", "heronet", "prior__S1"}
    assert sorted(m["runs"]["fno_res"]) == ["0", "1", "2", "3", "4"]
    assert sorted(m["runs"]["heronet"]) == ["0", "2"]
    for run, seeds in m["runs"].items():
        for s, h in seeds.items():
            d = root / run / f"seed_{s}"
            assert h["summary_sha256"] == _sha(d / "summary.json")
            assert h["best_pt_sha256"] == (_sha(d / "best.pt") if (d / "best.pt").exists() else None)
    assert m["runs"]["prior__S1"]["0"]["best_pt_sha256"] is None
    assert json.loads(out.read_text(encoding="utf-8")) == m
    assert b"\r\n" not in out.read_bytes()            # LF on every OS: the committed bytes are the hashed bytes


def test_manifest_missing_summary_raises(tmp_path):
    from scripts.d2_freeze import build_manifest
    root = tmp_path / "runs"
    for s in range(4):                                  # queue seed 4 never finished
        _seed(root, "fno_res", s)
    (root / "fno_res" / "seed_4").mkdir()
    (root / "fno_res" / "seed_4" / "best.pt").write_bytes(b"training")
    out = tmp_path / "m.json"
    with pytest.raises(FileNotFoundError, match="summary.json"):
        build_manifest(["fno_res"], root=root, out=out)
    with pytest.raises(FileNotFoundError, match="seed_"):
        build_manifest(["mlp"], root=root, out=out)     # not a queue run and no seed directory
    assert not out.exists()


def test_manifest_missing_best_pt_of_trained_model_raises(tmp_path):
    from scripts.d2_freeze import build_manifest
    root = tmp_path / "runs"
    _seed(root, "heronet", 0, n_par=10, best=False)
    with pytest.raises(FileNotFoundError, match="best.pt"):
        build_manifest(["heronet"], root=root, out=None)


def test_default_runs_cover_queue_and_r2_table():
    from scripts.d2_freeze import QUEUE, default_runs, queue_seeds
    runs = default_runs()
    q = json.loads(QUEUE.read_text(encoding="utf-8"))
    queue_runs = [e["model"] if e["tag"] is None else f"{e['model']}__{e['tag']}" for e in q]
    assert len(runs) == len(set(runs))
    assert set(runs) == set(queue_runs) | set(RUNS["r2"].values())
    assert {"heronet", "prior", "mlp", "pinn", "fno__b18k", "fno_res", "heronet__S1", "fno__b18k_n120"} <= set(runs)
    seeds = queue_seeds()
    assert seeds["prior__T1"] == [0] and seeds["heronet__S2"] == [0, 1, 2, 3, 4]


def test_freeze_main(tmp_path):
    import scripts.d2_freeze as fz
    root = tmp_path / "runs"
    _seed(root, "heronet", 0)
    _seed(root, "prior", 0, n_par=0, best=False)
    out = tmp_path / "m.json"
    assert fz.main(["--runs", "heronet,prior", "--out", str(out), "--root", str(root)]) == 0
    m = json.loads(out.read_text(encoding="utf-8"))
    assert set(m["runs"]) == {"heronet", "prior"} and m["runs"]["prior"]["0"]["best_pt_sha256"] is None
