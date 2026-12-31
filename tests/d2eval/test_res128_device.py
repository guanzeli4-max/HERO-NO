"""Plan 2b Task 6c: device-independent 128^2 evaluation (CPU recompute of every 128^2 test prediction)."""
import json

import numpy as np
import pytest
import torch


def _hermitian_project(X: torch.Tensor, n_last: int) -> torch.Tensor:
    """Hermitian-symmetrize the self-conjugate columns (ky = 0 and, for even n, Nyquist) of a half spectrum."""
    Y = X.clone()
    cols = [0] + ([n_last // 2] if n_last % 2 == 0 else [])
    for c in cols:
        col = X[..., c]                                           # (..., n_first)
        flipped = torch.roll(torch.flip(col, dims=[-1]), shifts=1, dims=-1)   # index k -> (-k) mod n
        Y[..., c] = 0.5 * (col + flipped.conj())
    return Y


def test_cpu_irfftn_is_the_hermitian_projection():
    """(a) Pins the canonical C2R semantics: CPU irfftn of a non-Hermitian half spectrum equals irfftn of
    its Hermitian-symmetrized version."""
    g = torch.Generator().manual_seed(0)
    n = 128
    shape = (4, 3, n, n // 2 + 1)
    X = torch.complex(torch.randn(shape, generator=g, dtype=torch.float64),
                      torch.randn(shape, generator=g, dtype=torch.float64))
    Xs = _hermitian_project(X, n)
    assert (Xs - X).abs().max() > 0.1                             # the input really is non-Hermitian
    a = torch.fft.irfftn(X, s=(n, n), dim=(-2, -1))
    b = torch.fft.irfftn(Xs, s=(n, n), dim=(-2, -1))
    assert float((a - b).norm() / b.norm()) <= 1e-6
    a32 = torch.fft.irfftn(X.to(torch.complex64), s=(n, n), dim=(-2, -1))
    assert float((a32.double() - b).norm() / b.norm()) <= 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_tiny_fno_cpu_equals_cuda_at_128_with_batch_1(synth_h5):
    """(b) Few batched transforms stay on the consistent cuFFT path: CPU and CUDA agree at 128^2.

    The count that matters is the number of 2-D transforms per irfftn call, batch x hidden_channels.
    Measured on this machine (RTX 4060): <= 16 transforms agree to ~2e-7; >= 32 transforms differ by
    1e-2 to 9e-2 relative, so hidden_channels=32 with batch 1 (the brief's original configuration) is
    already on the inconsistent path. The safe configuration pinned here is batch 1 x 16 channels.
    The production FNO (hidden 64) and the HERO-NO L4 block (hidden 32) exceed 16 transforms even at batch 1."""
    from hero_no.d2nn.baselines import build
    from hero_no.d2nn.dataset import load_split
    from scripts.d2_train import _clean_state, _predict
    torch.manual_seed(0)
    kw = dict(n_modes=(8, 8), hidden_channels=16, n_layers=1)
    model = build("fno", **kw)
    twin = build("fno", **kw)                     # separate instance: neuralop caches its grid embedding
    twin.load_state_dict(_clean_state(model))     # on the device of the first call
    ds = load_split("train", res=128, data_dir=synth_h5.parent)
    p_cpu, _ = _predict(model, ds, torch.device("cpu"), 1)
    tf32 = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False   # TF32 alone: ~1.5e-4
    try:
        p_gpu, _ = _predict(twin.to("cuda"), ds, torch.device("cuda"), 1)
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = tf32
    assert p_cpu.shape[-1] == 128
    rel = np.linalg.norm(p_gpu.astype(np.float64) - p_cpu) / np.linalg.norm(p_cpu.astype(np.float64))
    assert rel <= 1e-4


def test_recompute_refuses_non_cpu_device(tmp_path):
    """(c) The recompute is CPU-only."""
    import scripts.d2_recompute_res128 as rr
    with pytest.raises(ValueError, match="cpu"):
        rr.recompute_seed(tmp_path / "fno" / "seed_0", device="cuda")
    with pytest.raises(ValueError, match="cpu"):
        rr.main(["--device", "cuda", "--root", str(tmp_path)])
    with pytest.raises(ValueError, match="cpu"):
        rr.main(["--device", "cuda:0", "--root", str(tmp_path)])


def _mtimes(d):
    return {p.name: p.stat().st_mtime_ns for p in d.iterdir()}


def test_recompute_main_tagged_and_prior_runs(synth_h5, tmp_path):
    """Main runs (no model_kw), tagged runs (model + model_kw from summary.json) and the parameter-free
    prior (no best.pt) are re-predicted on the CPU; existing files are never touched; unfinished seed
    directories (no summary.json) are skipped; a second call is a no-op unless forced."""
    import scripts.d2_recompute_res128 as rr
    from hero_no.d2nn.metrics import field_metrics
    from scripts.d2_predict import predict
    from scripts.d2_train import train
    root = tmp_path / "runs"
    dd = synth_h5.parent
    train("fno", 0, root, data_dir=dd, epochs=1, batch=2, device="cpu")
    kw = {"n_modes": [4, 4], "hidden_channels": 8, "n_layers": 1}
    train("fno", 0, root, data_dir=dd, epochs=1, batch=2, device="cpu", tag="tiny", model_kw=kw)
    train("prior", 0, root, data_dir=dd, batch=2, device="cpu")
    unfinished = root / "fno__tiny" / "seed_1"
    unfinished.mkdir(parents=True)
    (unfinished / "best.pt").write_bytes(b"training")
    before = {r: _mtimes(root / r / "seed_0") for r in ("fno", "fno__tiny", "prior")}
    assert not (root / "prior" / "seed_0" / "best.pt").exists()

    rows = rr.run_all(root=root, data_dir=dd)

    assert sorted((r["run"], r["seed"]) for r in rows) == [("fno", 0), ("fno__tiny", 0), ("prior", 0)]
    assert sorted(p.name for p in unfinished.iterdir()) == ["best.pt"]
    for run in ("fno", "fno__tiny", "prior"):
        d = root / run / "seed_0"
        after = _mtimes(d)
        for name, t in before[run].items():                  # nothing pre-existing was rewritten
            assert after[name] == t, f"{run}/{name} modified"
        assert set(after) - set(before[run]) == {rr.PRED_NAME, rr.METRICS_NAME}
        z = np.load(d / rr.PRED_NAME)
        assert z["pred"].shape[-1] == 128
        gpu = np.load(d / "pred_test_res128.npz")             # training ran on the CPU here: identical
        np.testing.assert_allclose(z["pred"], gpu["pred"], atol=1e-5)
        np.testing.assert_array_equal(z["index"], gpu["index"])
        m = json.loads((d / rr.METRICS_NAME).read_text(encoding="utf-8"))
        ref = field_metrics(z["pred"], z["y"])
        for f, ms in ref.items():
            for k, v in ms.items():
                assert m[f][k] == pytest.approx(v)
    p_main, _, _ = predict("fno", 0, "test", 128, device="cpu", root=root, data_dir=dd)
    np.testing.assert_allclose(np.load(root / "fno" / "seed_0" / rr.PRED_NAME)["pred"], p_main, atol=1e-6)

    snap = {r: _mtimes(root / r / "seed_0") for r in ("fno", "fno__tiny", "prior")}
    rows2 = rr.run_all(root=root, data_dir=dd)                 # idempotent: nothing rewritten
    assert {r: _mtimes(root / r / "seed_0") for r in snap} == snap
    assert all(r["status"] == "skip" for r in rows2)
    assert rows2[0]["cpu"]["eta"]["r2"] == pytest.approx(rows[0]["cpu"]["eta"]["r2"])

    only = rr.run_all(root=root, data_dir=dd, runs=["fno__tiny"], force=True)
    assert [(r["run"], r["status"]) for r in only] == [("fno__tiny", "computed")]


def test_recompute_reuses_existing_cpu_prediction(synth_h5, tmp_path):
    """An existing pred_test_res128_cpu.npz (Task 6b) is reused, not re-predicted; metrics are written."""
    import scripts.d2_recompute_res128 as rr
    from scripts.d2_train import train
    root = tmp_path / "runs"
    train("prior", 0, root, data_dir=synth_h5.parent, batch=2, device="cpu")
    d = root / "prior" / "seed_0"
    ref = np.load(d / "pred_test_res128.npz")
    np.savez(d / rr.PRED_NAME, pred=ref["pred"] + 1.0, y=ref["y"], index=ref["index"])  # marker offset
    t = (d / rr.PRED_NAME).stat().st_mtime_ns
    rows = rr.run_all(root=root, data_dir=synth_h5.parent)
    assert rows[0]["status"] == "metrics_only"
    assert (d / rr.PRED_NAME).stat().st_mtime_ns == t
    m = json.loads((d / rr.METRICS_NAME).read_text(encoding="utf-8"))
    from hero_no.d2nn.metrics import field_metrics
    assert m["eta"]["r2"] == pytest.approx(field_metrics(ref["pred"] + 1.0, ref["y"])["eta"]["r2"])


def test_comparison_row_reports_gpu_vs_cpu():
    import scripts.d2_recompute_res128 as rr
    rng = np.random.default_rng(0)
    y = rng.normal(size=(4, 3, 8, 8))
    gpu = y + 0.1
    cpu = y + 0.1
    cpu[:, 1] += 0.5
    d = rr.compare_preds(gpu, cpu)
    assert d["max_abs_diff"] == pytest.approx(0.5)
    assert d["max_rel_diff"] == pytest.approx(0.5 / np.abs(gpu[:, 1]).max())
    assert d["max_rel_diff_field"] == "eta"


def _fake_seed(root, run, seed, rng):
    d = root / run / f"seed_{seed}"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"model": run.split("__")[0], "seed": seed, "metrics": {}}))
    arr = rng.normal(size=(2, 3, 128, 128)).astype(np.float32)
    np.savez(d / "pred_test_res128_cpu.npz", pred=arr, y=arr + 0.1, index=np.array([3, 4]))
    return d


def test_force_does_not_overwrite_task6b_files(tmp_path, monkeypatch, capsys):
    """heronet/fno seeds 0-4 pred_test_res128_cpu.npz back Task 6b's committed cp_target outputs: --force
    leaves them in place (metrics recomputed from the file) unless --force-overwrite-task6b is given."""
    import scripts.d2_recompute_res128 as rr
    rng = np.random.default_rng(0)
    protected = [_fake_seed(tmp_path, r, s, rng) for r in ("heronet", "fno") for s in (0, 4)]
    other = [_fake_seed(tmp_path, "fno", 5, rng), _fake_seed(tmp_path, "heronet__noL1", 0, rng)]
    new = (rng.normal(size=(2, 3, 128, 128)).astype(np.float32),) * 2 + (np.array([3, 4]),)
    calls = []
    monkeypatch.setattr(rr, "load_model", lambda *a, **k: calls.append(a) or object())
    monkeypatch.setattr(rr, "infer", lambda *a, **k: new)
    before = {d: ((d / rr.PRED_NAME).read_bytes(), (d / rr.PRED_NAME).stat().st_mtime_ns) for d in protected}

    rows = {(r["run"], r["seed"]): r for r in rr.run_all(root=tmp_path, force=True)}
    assert "Task 6b" in capsys.readouterr().out
    for d in protected:
        assert ((d / rr.PRED_NAME).read_bytes(), (d / rr.PRED_NAME).stat().st_mtime_ns) == before[d]
        assert rows[(d.parent.name, int(d.name[5:]))]["status"] == "protected_task6b"
        assert (d / rr.METRICS_NAME).exists()
    for d in other:                                            # not Task 6b files: --force recomputes
        assert rows[(d.parent.name, int(d.name[5:]))]["status"] == "computed"
        np.testing.assert_array_equal(np.load(d / rr.PRED_NAME)["pred"], new[0])
    assert len(calls) == len(other)

    rows = {(r["run"], r["seed"]): r for r in rr.run_all(root=tmp_path, force=True, force_task6b=True)}
    for d in protected:
        assert rows[(d.parent.name, int(d.name[5:]))]["status"] == "computed"
        np.testing.assert_array_equal(np.load(d / rr.PRED_NAME)["pred"], new[0])


def test_force_overwrite_task6b_requires_force(tmp_path):
    import scripts.d2_recompute_res128 as rr
    with pytest.raises(SystemExit):
        rr.main(["--force-overwrite-task6b", "--root", str(tmp_path)])


def test_check_json_records_unet_tf32_measurement(tmp_path):
    import scripts.d2_recompute_res128 as rr
    out = json.loads(rr.write_check([], tmp_path).read_text(encoding="utf-8"))
    c = out["unet_tf32_check"]
    assert "seed 1" in c["protocol"] and "16 samples" in c["protocol"]
    assert c["gpu_tf32_on_vs_stored_gpu_file"] == 0.0 and c["gpu_tf32_off_vs_cpu"] < 2e-4
