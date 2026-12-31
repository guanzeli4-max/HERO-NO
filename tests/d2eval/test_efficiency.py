import pytest
import torch

from scripts.d2_efficiency import time_model


def test_time_model_cpu():
    m = torch.nn.Conv2d(13, 3, 1)
    r = time_model(lambda x, p: m(x), torch.randn(1, 13, 8, 8), None, reps=5, warmup=1, device="cpu")
    assert r["median_ms"] > 0 and r["p90_ms"] >= r["median_ms"]


def _fake_rec(p, lat):
    return {"parameters": p, "members": 1, "cpu_percent_b1": 1.0, "baseline_mem_mb": 1.0,
            "latency_b1": {"median_ms": lat, "p90_ms": lat * 1.1}, "peak_mem_mb_b1": 2.0, "cpu_percent_b64": 2.0,
            "latency_b64": {"median_ms": lat * 2, "p90_ms": lat * 2.2}, "throughput_b64_per_s": 64 / (lat * 2e-3),
            "peak_mem_mb_b64": 3.0}


def test_efficiency_merge_keeps_other_entries(tmp_path, monkeypatch):
    import json

    import scripts.d2_efficiency as eff
    solver = {"n64": {"n": 64, "median_s": 2.0, "min_s": 1.0, "max_s": 3.0, "converged": [True], "fine_inputs_s": [0.1]},
              "n256": {"n": 256, "median_s": 20.0, "min_s": 10.0, "max_s": 30.0, "converged": [True],
                       "fine_inputs_s": [0.1]},
              "env": {}, "cpu_percent_before": 1.0, "cpu_percent_after": 1.0, "indices": [0], "seeds": [1],
              "spec_verified_rows": [0]}
    models = {"heronet": _fake_rec(10, 2.0), "prior": _fake_rec(0, 1.0), "fno": _fake_rec(30, 4.0)}
    res = {"hardware": {"cpu": "c", "cpu_threads_logical": 8, "gpu": "g", "torch": "t", "cuda": "c", "os": "o"},
           "resolution": 64, "reps": 5, "gpu_state_before": {"raw": "x"}, "models": models, "conditions": "orig",
           "heronet_ensemble5": _fake_rec(50, 9.0), "heronet_ensemble5_shared_prior": _fake_rec(50, 7.0),
           "ensemble_estimate": {"prior_ms": 1.0, "shared_ms": 6.0}, "gpu_state_after": {"raw": "y"},
           "solver": solver,
           "speedup": {**{k: eff.speedup_entry(solver, r["latency_b1"]["median_ms"]) for k, r in models.items()},
                       "heronet 5-member ensemble (independent)": eff.speedup_entry(solver, 9.0),
                       "heronet 5-member, shared prior (timing-only)": eff.speedup_entry(solver, 7.0)}}
    old_json = json.dumps(res, indent=2)
    (tmp_path / "efficiency.json").write_text(old_json, encoding="utf-8")
    (tmp_path / "efficiency.md").write_text(eff.fmt_md(res), encoding="utf-8")
    calls = []
    monkeypatch.setattr(eff, "load_split", lambda *a, **k: "ds")
    monkeypatch.setattr(eff, "gpu_state", lambda: {"fields": "f", "raw": "idle"})
    monkeypatch.setattr(eff, "device_info", lambda: {"gpu": "g", "torch": "t", "cuda": "c"})
    monkeypatch.setattr(eff, "measure_model", lambda name, dev, ds, **k: calls.append((name, k)) or _fake_rec(40, 5.0))

    eff.main(["--models", "fno_res", "--merge", "--out", str(tmp_path), "--reps", "5"])

    assert calls == [("fno_res", {"reps": 5, "run": "fno_res"})]
    new = json.loads((tmp_path / "efficiency.json").read_text(encoding="utf-8"))
    assert list(new["models"]) == ["heronet", "prior", "fno", "fno_res"]
    assert new["models"]["fno_res"]["parameters"] == 40 and "fno_res" in new["speedup"]
    assert new["speedup"]["fno_res"]["vs_256"] == pytest.approx(20.0 / 5e-3)
    assert new["merged"]["fno_res"]["hardware"] == {"gpu": "g", "torch": "t", "cuda": "c"}
    assert "fno_res" in new["merged"] and "idle" in new["merged"]["fno_res"]["conditions"]
    for k in ("merged",):
        del new[k]
    del new["models"]["fno_res"], new["speedup"]["fno_res"]
    assert json.dumps(new, indent=2) == old_json                      # every other entry byte-identical
    md_old = eff.fmt_md(res).splitlines()
    md_new = (tmp_path / "efficiency.md").read_text(encoding="utf-8").splitlines()
    assert all(line in md_new for line in md_old if line.startswith("| "))
    assert any(line.startswith("| fno_res |") for line in md_new)


def test_efficiency_merge_rejects_unknown_label(tmp_path, monkeypatch):
    import scripts.d2_efficiency as eff
    monkeypatch.setattr(eff, "load_split", lambda *a, **k: "ds")
    with pytest.raises(ValueError, match="unknown model labels"):
        eff.main(["--models", "nope", "--merge", "--out", str(tmp_path)])


def _merge_setup(tmp_path, monkeypatch, now):
    import json

    import scripts.d2_efficiency as eff
    res = {"hardware": {"cpu": "c", "cpu_threads_logical": 8, "gpu": "g", "torch": "t", "cuda": "c", "os": "o"},
           "resolution": 64, "reps": 5, "gpu_state_before": {"raw": "x"}, "models": {"heronet": _fake_rec(10, 2.0)},
           "conditions": "orig"}
    (tmp_path / "efficiency.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    monkeypatch.setattr(eff, "load_split", lambda *a, **k: "ds")
    monkeypatch.setattr(eff, "gpu_state", lambda: {"fields": "f", "raw": "idle"})
    monkeypatch.setattr(eff, "device_info", lambda: now)
    monkeypatch.setattr(eff, "measure_model", lambda *a, **k: _fake_rec(40, 5.0))
    return eff


@pytest.mark.parametrize("now", [{"gpu": "other GPU", "torch": "t", "cuda": "c"},
                                 {"gpu": "g", "torch": "t2", "cuda": "c"},
                                 {"gpu": "g", "torch": "t", "cuda": "c2"}])
def test_efficiency_merge_hardware_mismatch_raises(tmp_path, monkeypatch, now):
    eff = _merge_setup(tmp_path, monkeypatch, now)
    before = (tmp_path / "efficiency.json").read_bytes()
    with pytest.raises(ValueError, match="differs from the hardware"):
        eff.main(["--models", "fno_res", "--merge", "--out", str(tmp_path)])
    assert (tmp_path / "efficiency.json").read_bytes() == before


def test_efficiency_merge_hardware_match_passes(tmp_path, monkeypatch):
    import json
    eff = _merge_setup(tmp_path, monkeypatch, {"gpu": "g", "torch": "t", "cuda": "c"})
    eff.main(["--models", "fno_res", "--merge", "--out", str(tmp_path)])
    d = json.loads((tmp_path / "efficiency.json").read_text(encoding="utf-8"))
    assert "fno_res" in d["models"] and d["merged"]["fno_res"]["hardware"]["gpu"] == "g"


def test_efficiency_merge_requires_models(tmp_path, monkeypatch):
    eff = _merge_setup(tmp_path, monkeypatch, {"gpu": "g", "torch": "t", "cuda": "c"})
    with pytest.raises(SystemExit):
        eff.main(["--merge", "--out", str(tmp_path)])
