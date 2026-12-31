"""Task 9: tagged-run prediction (d2_predict.predict builds from summary.json) and manifest-guarded fresh
inference (scripts/d2_predict_fresh.py; protocol sections 3 and 5)."""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest

from hero_no.d2eval.profiles import FRESH

TINY = {"n_modes": [4, 4], "hidden_channels": 8, "n_layers": 1}
CAL, TEST = [0, 2], [1]
OOD_FRESH = ("ood_epstau_fresh", "ood_T_fresh", "ood_rib_fresh")
FRESH_NAMES = {f"pred_{v}.npz" for v in FRESH.keymap.values()}


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _fresh_data(dd):
    """Fresh files as copies of the synthetic d2_id.h5; each copy's x_s labels get their own offset so that the
    y of every prediction file can be traced to its source file. Sample 3 is unconverged (dropped)."""
    for off, name in enumerate(("d2_id_fresh",) + tuple(f"d2_{k}" for k in OOD_FRESH), start=1):
        p = dd / f"{name}.h5"
        shutil.copy(dd / "d2_id.h5", p)
        with h5py.File(p, "r+") as f:
            for n in (64, 128):
                f[f"res{n}/labels/x_s"][...] = f[f"res{n}/labels/x_s"][...] + 10.0 * off
    (dd / "splits_id_fresh.json").write_text(json.dumps({"cal": CAL, "test": TEST}))


def _fake_seed(root, run, seed, n_par=10, best=True):
    d = root / run / f"seed_{seed}"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"model": run.split("__")[0], "seed": seed, "n_parameters": n_par}))
    if best:
        (d / "best.pt").write_bytes(f"{run}-{seed}".encode())
    return d


class _Reached(Exception):
    """Raised by a patched inference entry point: every guard before inference has passed."""


def _no_inference(monkeypatch, exc=AssertionError):
    import scripts.d2_predict_fresh as pf

    def boom(*a, **k):
        raise exc("inference must not start")
    for name in ("load_run", "infer", "load_key"):
        monkeypatch.setattr(pf, name, boom)


def _tree(*dirs):
    return sorted(str(p) for d in dirs if Path(d).exists() for p in Path(d).rglob("*"))


def test_predict_fresh_refuses_without_manifest(tmp_path, monkeypatch):
    from scripts.d2_freeze import build_manifest
    from scripts.d2_predict_fresh import predict_fresh
    _no_inference(monkeypatch)
    root, out = tmp_path / "runs", tmp_path / "fresh_out"
    _fake_seed(root, "fno", 0)
    before = _tree(root / "fno")
    with pytest.raises(RuntimeError, match="manifest"):
        predict_fresh(["fno"], tmp_path / "absent.json", root, tmp_path, out_root=out, require_committed=False)
    _fake_seed(root, "heronet", 0)
    m = tmp_path / "m.json"
    build_manifest(["heronet"], root=root, out=m)
    with pytest.raises(RuntimeError, match="fno"):           # requested run not in the manifest
        predict_fresh(["fno"], m, root, tmp_path, out_root=out, require_committed=False)
    assert _tree(root / "fno") == before and not out.exists()


@pytest.mark.parametrize("victim", ["best.pt", "summary.json"])
def test_predict_fresh_refuses_on_hash_mismatch(tmp_path, monkeypatch, victim):
    from scripts.d2_freeze import build_manifest
    from scripts.d2_predict_fresh import predict_fresh
    _no_inference(monkeypatch)
    root, out = tmp_path / "runs", tmp_path / "fresh_out"
    for s in range(2):
        _fake_seed(root, "fno", s)
    _fake_seed(root, "prior", 0, n_par=0, best=False)
    m = tmp_path / "m.json"
    build_manifest(["fno", "prior"], root=root, out=m)
    p = root / "fno" / "seed_1" / victim
    orig = p.read_bytes()
    b = bytearray(orig)
    b[0] ^= 0x01                                             # flip one bit of one byte after the freeze
    p.write_bytes(bytes(b))
    before = _tree(root)
    with pytest.raises(RuntimeError, match="fno/seed_1"):
        predict_fresh(["fno", "prior"], m, root, tmp_path, out_root=out, require_committed=False)
    assert _tree(root) == before and not out.exists()
    p.write_bytes(orig)                                      # restored; now a best.pt appears after a null hash
    (root / "prior" / "seed_0" / "best.pt").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="prior/seed_0"):
        predict_fresh(["fno", "prior"], m, root, tmp_path, out_root=out, require_committed=False)


def _git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a],
                          check=True, capture_output=True)


def _repo(path):
    """A git repository with one initial commit, so that HEAD exists and `git diff HEAD` exits 0/1 (not 128)."""
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    (path / "README").write_text("tmp repo\n", encoding="utf-8")
    _git(path, "add", "README")
    _git(path, "commit", "-q", "-m", "init")
    return path


def test_predict_fresh_requires_committed_manifest(tmp_path, monkeypatch):
    from scripts.d2_freeze import build_manifest
    from scripts.d2_predict_fresh import predict_fresh, verify_committed
    _no_inference(monkeypatch, exc=_Reached)
    root, out = tmp_path / "runs", tmp_path / "fresh_out"
    repo = _repo(tmp_path / "repo")
    _fake_seed(root, "fno", 0)
    m = repo / "outputs" / "r2_freeze_manifest.json"
    build_manifest(["fno"], root=root, out=m)

    def call():
        predict_fresh(["fno"], m, root, tmp_path, out_root=out, repo=repo)   # require_committed defaults to True

    with pytest.raises(RuntimeError, match="not tracked"):        # untracked
        call()
    _git(repo, "add", "outputs/r2_freeze_manifest.json")
    with pytest.raises(RuntimeError, match="uncommitted"):        # staged, not committed (HEAD exists: exit 1)
        call()
    _git(repo, "commit", "-q", "-m", "freeze")
    verify_committed(m, repo=repo)                               # committed: passes
    with pytest.raises(_Reached):                                # ... and predict_fresh gets past every guard
        call()
    m.write_bytes(m.read_bytes() + b" ")
    with pytest.raises(RuntimeError, match="uncommitted"):        # modified after the commit
        call()
    with pytest.raises(RuntimeError, match="not in the repository"):   # outside any repository
        verify_committed(tmp_path / "m_outside.json", repo=repo)
    assert not out.exists()


def test_predict_fresh_manifest_must_be_committed_in_this_repo(tmp_path, monkeypatch):
    """A manifest committed in another repository does not satisfy the commit check."""
    from scripts.d2_freeze import build_manifest
    from scripts.d2_predict_fresh import predict_fresh, verify_committed
    _no_inference(monkeypatch)
    root, out = tmp_path / "runs", tmp_path / "fresh_out"
    repo1, repo2 = _repo(tmp_path / "repo1"), _repo(tmp_path / "repo2")
    _fake_seed(root, "fno", 0)
    m = repo2 / "r2_freeze_manifest.json"
    build_manifest(["fno"], root=root, out=m)
    _git(repo2, "add", m.name)
    _git(repo2, "commit", "-q", "-m", "freeze elsewhere")
    verify_committed(m, repo=repo2)                              # committed in repo2
    with pytest.raises(RuntimeError, match="not in the repository"):
        verify_committed(m, repo=repo1)
    with pytest.raises(RuntimeError, match="not in the repository"):
        predict_fresh(["fno"], m, root, tmp_path, out_root=out, repo=repo1)
    assert not out.exists()


def test_predict_fresh_rechecks_hashes_before_each_seed(tmp_path, monkeypatch):
    """A frozen best.pt rewritten after the up-front check (here: during the data pre-check) is caught right before
    that seed's model is loaded; nothing is written for that seed."""
    import scripts.d2_predict_fresh as pf
    from scripts.d2_freeze import build_manifest
    loaded = []
    monkeypatch.setattr(pf, "load_run", lambda run, s, *a, **k: loaded.append((run, s)))
    monkeypatch.setattr(pf, "infer", lambda m, key, res, *a, **k: (np.zeros((2, 3, res, res), np.float32),
                                                                   np.zeros((2, 3, res, res), np.float32),
                                                                   np.array([0, 1])))
    root, out = tmp_path / "runs", tmp_path / "fresh_out"
    for s in (0, 1):
        _fake_seed(root, "fno", s)
    m = tmp_path / "m.json"
    build_manifest(["fno"], root=root, out=m)
    monkeypatch.setattr(pf, "_check_data", lambda *a, **k: (root / "fno" / "seed_1" / "best.pt").write_bytes(b"new"))
    with pytest.raises(RuntimeError, match="fno/seed_1"):
        pf.predict_fresh(["fno"], m, root, tmp_path, out_root=out, require_committed=False)
    assert loaded == [("fno", 0)]                                # seed 1 never loaded
    assert len(list((root / "fno" / "seed_0").glob("pred_*fresh*.npz"))) == 7
    assert not list((root / "fno" / "seed_1").glob("pred_*"))
    pm = json.loads((out / pf.PRED_MANIFEST).read_text(encoding="utf-8"))
    assert all(k.startswith("fno/seed_0/") for k in pm["files"]) and len(pm["files"]) == 7


def test_predict_rejects_fresh_keys(tmp_path, monkeypatch):
    """Fresh keys go only through d2_predict_fresh.py (manifest, commit and hash checks): predict() and the
    d2_predict CLI refuse them before touching any run or data file."""
    import scripts.d2_predict as dp
    monkeypatch.setattr(dp, "load_run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no model load")))
    for key in sorted(FRESH.keymap.values()) + ["ood_T_fresh", "id_fresh_cal"]:
        with pytest.raises(ValueError, match="d2_predict_fresh.py"):
            dp.predict("heronet", 0, key, 64, root=tmp_path, data_dir=tmp_path)
    for key, res in (("id_fresh_test", "64"), ("id_fresh_cal", "128"), ("ood_rib_fresh", "64")):
        for extra in ([], ["--verify"], ["--force"]):
            with pytest.raises(ValueError, match="d2_predict_fresh.py"):
                dp.main(["--run", "heronet", "--split", key, "--res", res, "--seeds", "0", "--root", str(tmp_path),
                         "--data-dir", str(tmp_path)] + extra)
    assert not list(tmp_path.rglob("*"))
    assert not dp.is_fresh_key("test") and not dp.is_fresh_key("ood_T") and dp.is_fresh_key("id_fresh_test")


def test_predict_fresh_guard_and_cpu_only(tmp_path, monkeypatch):
    from scripts.d2_freeze import build_manifest
    from scripts.d2_predict_fresh import predict_fresh
    _no_inference(monkeypatch)
    root, out = tmp_path / "runs", tmp_path / "fresh_out"
    _fake_seed(root, "fno", 0)
    d = _fake_seed(root, "fno", 1)
    m = tmp_path / "m.json"
    build_manifest(["fno"], root=root, out=m)
    with pytest.raises(ValueError, match="cpu"):
        predict_fresh(["fno"], m, root, tmp_path, device="cuda", out_root=out, require_committed=False)
    (d / "pred_ood_T_fresh.npz").write_bytes(b"dummy")             # seed 1 exists, seed 0 does not
    with pytest.raises(FileExistsError):
        predict_fresh(["fno"], m, root, tmp_path, out_root=out, require_committed=False)
    assert (d / "pred_ood_T_fresh.npz").read_bytes() == b"dummy"
    assert not any(p.name.startswith("pred_") for p in (root / "fno" / "seed_0").iterdir()) and not out.exists()


def test_predict_fresh_writes_expected_keys(synth_h5, tmp_path):
    from scripts.d2_freeze import build_manifest
    from scripts.d2_predict import infer, load_run
    from scripts.d2_predict_fresh import PRED_MANIFEST, predict_fresh
    from scripts.d2_train import train
    dd, root, out = synth_h5.parent, tmp_path / "runs", tmp_path / "fresh_out"
    for s in (0, 1):
        train("fno", s, root, data_dir=dd, epochs=1, batch=2, device="cpu", model_kw=TINY)
    pd = root / "prior" / "seed_0"                       # parameter-free run without best.pt (as the real prior)
    pd.mkdir(parents=True)
    (pd / "summary.json").write_text(json.dumps({"model": "prior", "seed": 0, "n_parameters": 0}))
    _fresh_data(dd)
    m = tmp_path / "m.json"
    build_manifest(["fno", "prior"], root=root, out=m)

    written = predict_fresh(["fno", "prior"], m, root, dd, out_root=out, require_committed=False)

    seeds = {"fno": (0, 1), "prior": (0,)}
    assert len(written) == len(set(written)) == 7 * 3
    assert {(p.parent.parent.name, p.parent.name) for p in written} == {(r, f"seed_{s}") for r, ss in seeds.items()
                                                                         for s in ss}
    for run, ss in seeds.items():
        for s in ss:
            d = root / run / f"seed_{s}"
            assert {p.name for p in d.glob("pred_*fresh*.npz")} == FRESH_NAMES
            for name in FRESH_NAMES:
                z = np.load(d / name)
                n = 128 if "_res128" in name else 64
                assert z["pred"].shape[1:] == (3, n, n) and np.isfinite(z["pred"]).all()
                key = name.removeprefix("pred_").removesuffix(".npz").removesuffix("_res128_cpu")
                src = "d2_id_fresh" if key.startswith("id_fresh") else f"d2_{key}"
                idx = {"id_fresh_cal": CAL, "id_fresh_test": TEST}.get(key, [0, 1, 2])   # sample 3 unconverged
                np.testing.assert_array_equal(z["index"], idx)
                with h5py.File(dd / f"{src}.h5", "r") as f:
                    np.testing.assert_array_equal(z["y"][:, 0], f[f"res{n}/labels/x_s"][...][idx].astype(np.float32))
    ref = np.load(root / "fno" / "seed_1" / "pred_id_fresh_test_res128_cpu.npz")
    p, y, idx = infer(load_run("fno", 1, "cpu", root), "id_fresh_test", 128, "cpu", dd)   # same model, CPU path
    np.testing.assert_array_equal(p, ref["pred"])

    assert b"\r\n" not in (out / PRED_MANIFEST).read_bytes()      # LF on every OS (git stores LF)
    pm = json.loads((out / PRED_MANIFEST).read_text(encoding="utf-8"))
    assert pm["freeze_manifest_sha256"] == _sha(m) and Path(pm["freeze_manifest"]) == m
    assert pm["git_head"] and pm["created"]
    assert pm["files"] == {p.relative_to(root).as_posix(): _sha(p) for p in written}


def test_predictions_manifest_merges_same_freeze(tmp_path, monkeypatch):
    """A later call with the same freeze manifest keeps the earlier entries; another freeze manifest is refused
    unless forced."""
    import scripts.d2_predict_fresh as pf
    from scripts.d2_freeze import build_manifest
    monkeypatch.setattr(pf, "load_run", lambda *a, **k: None)
    monkeypatch.setattr(pf, "_check_data", lambda *a, **k: None)
    monkeypatch.setattr(pf, "infer", lambda m, key, res, *a, **k: (np.zeros((2, 3, res, res), np.float32),
                                                                   np.zeros((2, 3, res, res), np.float32),
                                                                   np.array([0, 1])))
    root, out = tmp_path / "runs", tmp_path / "fresh_out"
    for run in ("fno", "heronet", "mlp"):
        _fake_seed(root, run, 0)
    m = tmp_path / "m.json"
    build_manifest(["fno", "heronet"], root=root, out=m)
    w1 = pf.predict_fresh(["fno"], m, root, tmp_path, out_root=out, require_committed=False)
    w2 = pf.predict_fresh(["heronet"], m, root, tmp_path, out_root=out, require_committed=False)
    pm = json.loads((out / pf.PRED_MANIFEST).read_text(encoding="utf-8"))
    assert pm["files"] == {p.relative_to(root).as_posix(): _sha(p) for p in w1 + w2} and len(pm["files"]) == 14
    m2 = tmp_path / "m2.json"
    build_manifest(["mlp"], root=root, out=m2)                    # another freeze manifest
    with pytest.raises(FileExistsError, match="another freeze manifest"):
        pf.predict_fresh(["mlp"], m2, root, tmp_path, out_root=out, require_committed=False)
    assert not list((root / "mlp" / "seed_0").glob("pred_*"))
    w3 = pf.predict_fresh(["mlp"], m2, root, tmp_path, out_root=out, require_committed=False, force=True)
    pm = json.loads((out / pf.PRED_MANIFEST).read_text(encoding="utf-8"))
    assert pm["freeze_manifest_sha256"] == _sha(m2) and set(pm["files"]) == {p.relative_to(root).as_posix() for p in w3}


def test_predict_tagged_run(synth_h5, tmp_path):
    """A tagged run is built from summary.json model + model_kw (the tiny FNO does not fit the default build)."""
    from scripts.d2_predict import predict
    from scripts.d2_train import train
    root, dd = tmp_path / "runs", synth_h5.parent
    train("fno", 0, root, data_dir=dd, epochs=1, batch=2, device="cpu", tag="x", model_kw=TINY)
    ref = np.load(root / "fno__x" / "seed_0" / "pred_test.npz")
    p, y, idx = predict("fno__x", 0, "test", 64, root=root, data_dir=dd)
    np.testing.assert_allclose(p, ref["pred"], atol=1e-6)
    np.testing.assert_array_equal(y, ref["y"])
    np.testing.assert_array_equal(idx, ref["index"])


def test_predict_parameter_free_run_without_checkpoint(synth_h5, tmp_path):
    """The prior has no best.pt and is predicted as built; a trained model without best.pt still raises."""
    from scripts.d2_predict import predict
    root, dd = tmp_path / "runs", synth_h5.parent
    for run in ("prior", "fno"):
        d = root / run / "seed_0"
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps({"model": run, "seed": 0}))   # pre-R2 summary: no model_kw
    p, y, idx = predict("prior", 0, "test", 64, root=root, data_dir=dd)
    assert np.isfinite(p).all() and list(idx) == [2]
    with pytest.raises(FileNotFoundError, match="checkpoint missing"):
        predict("fno", 0, "test", 64, root=root, data_dir=dd)


def test_predict_fresh_main_passes_args(tmp_path, monkeypatch):
    import scripts.d2_predict_fresh as pf
    seen = {}
    monkeypatch.setattr(pf, "predict_fresh", lambda *a, **k: seen.update(a=a, k=k) or [])
    m, root, out, dd = tmp_path / "m.json", tmp_path / "runs", tmp_path / "o", tmp_path / "data"
    assert pf.main(["--runs", "heronet,fno__b18k", "--manifest", str(m), "--root", str(root), "--data-dir", str(dd),
                    "--out-root", str(out), "--force"]) == 0
    k = seen["k"]
    assert k["runs"] == ["heronet", "fno__b18k"] and k["manifest_path"] == m and k["root"] == root
    assert k["data_dir"] == dd and k["out_root"] == out and k["force"] is True and k["device"] == "cpu"
    assert k.get("require_committed", True) is True                # the CLI cannot skip the commit check
    pf.main(["--manifest", str(m), "--root", str(root)])
    assert seen["k"]["runs"] is None and seen["k"]["force"] is False
