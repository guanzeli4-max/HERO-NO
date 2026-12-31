import json
import math

import pytest


def _fm(r2, rl2v):
    return {"r2": r2, "rmse": 0.1, "rel_l2": 0.2, "rel_l2_var": rl2v}


def _summary(model, seed, r2, wall_s, with_ood=True, gate=None):
    fields = ("x_h2", "eta", "jt")
    metrics = {
        "test": {f: _fm(r2, 0.5 * r2) for f in fields},
        "test_res128": {f: _fm(r2 - 0.1, 0.5) for f in fields},
    }
    if with_ood:
        metrics["ood_T"] = {f: _fm(r2 - 0.2, 0.5) for f in fields}
    s = {"model": model, "seed": seed, "n_parameters": 1000, "wall_s": wall_s, "metrics": metrics}
    if gate:
        s["gate"] = gate
    return s


def _write(root, s, cpu_shift=0.05, run=None):
    """summary.json plus the Task 6c CPU 128^2 metrics (GPU test_res128 r2 + cpu_shift)."""
    d = root / (run or s["model"]) / f"seed_{s['seed']}"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps(s))
    if cpu_shift is not None and "test_res128" in s["metrics"]:
        cpu = {f: {**m, "r2": m["r2"] + cpu_shift} for f, m in s["metrics"]["test_res128"].items()}
        (d / "metrics_res128_cpu.json").write_text(json.dumps(cpu))


def test_collect_mean_std_and_markdown(tmp_path):
    from scripts.d2_collect import collect

    _write(tmp_path, _summary("fno", 0, 0.8, 600, gate={"x_h2": 0.2, "eta": 0.4, "jt": 0.6}))
    _write(tmp_path, _summary("fno", 1, 0.9, 1200, gate={"x_h2": 0.4, "eta": 0.4, "jt": 0.8}))
    _write(tmp_path, _summary("prior", 0, 0.5, 60, with_ood=False))
    out = collect(tmp_path)

    fno = out["models"]["fno"]
    assert fno["n_seeds"] == 2
    assert fno["n_parameters"] == 1000
    assert fno["minutes_per_seed"] == pytest.approx(15.0)
    r2 = fno["metrics"]["test"]["eta"]["r2"]
    assert r2["mean"] == pytest.approx(0.85)
    assert r2["std"] == pytest.approx(math.sqrt(0.005))  # ddof=1
    assert fno["metrics"]["ood_T"]["jt"]["r2"]["mean"] == pytest.approx(0.65)
    assert fno["gate"]["x_h2"] == pytest.approx(0.3)
    assert fno["gate"]["jt"] == pytest.approx(0.7)

    prior = out["models"]["prior"]
    assert prior["n_seeds"] == 1
    assert prior["metrics"]["test"]["eta"]["r2"]["mean"] == pytest.approx(0.5)
    assert prior["metrics"]["test"]["eta"]["r2"]["std"] is None  # single seed
    assert "ood_T" not in prior["metrics"]
    assert "gate" not in prior or prior["gate"] == {}

    assert (tmp_path / "main_table.json").exists()
    md = (tmp_path / "main_table.md").read_text(encoding="utf-8")
    assert "fno" in md and "prior" in md
    assert "0.850 ± 0.071" in md
    assert "–" in md  # prior has no OOD
    assert json.loads((tmp_path / "main_table.json").read_text())["models"]["fno"]["n_seeds"] == 2


def test_collect_res128_from_cpu_metrics_and_main_runs_only(tmp_path):
    """Task 6c: test@128 comes from metrics_res128_cpu.json; the GPU values are kept apart as invalid;
    tagged runs (<model>__<tag>) do not enter the main table."""
    from scripts.d2_collect import collect

    _write(tmp_path, _summary("fno", 0, 0.8, 600))
    _write(tmp_path, _summary("fno", 1, 0.9, 600))
    tagged = _summary("fno", 0, 0.1, 600)
    tagged["tag"] = "layoutb"
    _write(tmp_path, tagged, run="fno__layoutb")
    out = collect(tmp_path)

    fno = out["models"]["fno"]
    assert fno["n_seeds"] == 2                                       # the tagged seed is not merged in
    assert fno["metrics"]["test_res128"]["eta"]["r2"]["mean"] == pytest.approx(0.75 + 0.05)
    assert fno["test_res128_gpu_invalid"]["eta"]["r2"]["mean"] == pytest.approx(0.75)
    assert fno["metrics"]["test"]["eta"]["r2"]["mean"] == pytest.approx(0.85)   # 64^2 untouched
    assert "fno__layoutb" not in out["models"]
    assert "GPU" in out["test_res128_note"]
    md = (tmp_path / "main_table.md").read_text(encoding="utf-8")
    assert "test@128 (CPU) R² eta" in md
    assert "| fno | 0.7500 ± 0.0707 | 0.8000 ± 0.0707 |" in md


def test_collect_missing_cpu_metrics_raises(tmp_path):
    from scripts.d2_collect import collect

    _write(tmp_path, _summary("fno", 0, 0.8, 600), cpu_shift=None)
    with pytest.raises(FileNotFoundError, match="metrics_res128_cpu"):
        collect(tmp_path)
