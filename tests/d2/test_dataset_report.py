from pathlib import Path

import h5py
import numpy as np
import pytest

from hero_no.d2.gci import gci_three
from hero_no.d2.io import QOIS, create_file
from scripts.d2_dataset_report import report_file


def _fill(p, n_samples=4):
    create_file(p, n_samples, "synthetic")
    rng = np.random.default_rng(0)
    with h5py.File(p, "r+") as f:
        for i in range(n_samples):
            for n, h in ((64, 4.0), (128, 2.0), (256, 1.0), (512, 0.5)):
                for q in QOIS:
                    f[f"res{n}/native/qoi/{q}"][i] = 1.0 + 1e-3 * (i + 1) * h      # first-order convergence
                f[f"res{n}/native/converged"][i] = True
            for k in ("x_s", "p_s", "eta", "jt"):
                lab = rng.normal(size=(64, 64))
                f[f"res64/labels/{k}"][i] = lab
                f[f"res64/native/{k}"][i] = lab + 0.01 * rng.normal(size=(64, 64))
            f["scalars/rejected"][i] = i
        f["done"][:] = True
        f["done512"][0] = True


def test_report_on_synthetic_file(tmp_path):
    p = tmp_path / "s.h5"
    _fill(p)
    r = report_file(p)
    assert r["done"] == 4 and r["rejected_total"] == 6 and r["converged"][256] == 4
    expect = [gci_three(1 + 1e-3 * (i + 1), 1 + 2e-3 * (i + 1), 1 + 4e-3 * (i + 1))["gci_fine"] for i in range(4)]
    assert r["gci_64_128_256"]["eta_el"]["max"] == pytest.approx(max(expect), rel=1e-6)
    assert r["gci_64_128_256"]["eta_el"]["n_oscillatory"] == 0
    assert r["n_ref512"] == 1 and r["gci_128_256_512"]["x_min"]["n"] == 1
    assert 0.005 < r["disc_err_64_vs_labels"]["eta"]["median"] < 0.02


def test_unconverged_samples_excluded_from_gci(tmp_path):
    p = tmp_path / "s.h5"
    _fill(p)
    with h5py.File(p, "r+") as f:
        f["res128/native/converged"][2] = False
    r = report_file(p)
    assert r["converged"][128] == 3
    assert r["gci_64_128_256"]["eta_el"]["n"] == 3


# ---------------------------------------------------------------- fresh sets (R2 protocol: flags and scalars only)
def _fresh_flags_only(p, n_samples=6):
    """A fresh-like file whose field, label and input arrays are deleted: the fresh report must not need them."""
    create_file(p, n_samples, "synthetic fresh")
    with h5py.File(p, "r+") as f:
        f["done"][:] = [True] * (n_samples - 1) + [False]
        for n in (64, 128, 256):
            f[f"res{n}/native/converged"][:n_samples - 1] = True
        f["res256/native/converged"][1] = False                     # valid = done and 256^2 converged
        f["res128/native/converged"][2] = False
        f["scalars/rejected"][:] = [0, 2, 0, 1, 0, -1]
        for name in list(f.keys()):
            if name.startswith("res"):
                for g in list(f[name].keys()):
                    if g == "native":
                        for k in list(f[name]["native"].keys()):
                            if k != "converged":
                                del f[name]["native"][k]
                    else:
                        del f[name][g]                                # labels, inputs


def test_fresh_report_reads_flags_only(tmp_path):
    from scripts.d2_dataset_report import report_fresh_file
    p = tmp_path / "d2_id_fresh.h5"
    _fresh_flags_only(p)
    r = report_fresh_file(p, splits={"cal": [0, 1, 2], "test": [3, 4, 5]})
    assert (r["n"], r["done"], r["valid"], r["rejected_total"]) == (6, 5, 4, 3)
    assert r["converged"] == {64: 5, 128: 4, 256: 4}
    assert r["splits"] == {"cal": {"n": 3, "valid": 2}, "test": {"n": 3, "valid": 2}}
    assert "splits" not in report_fresh_file(p)


def test_dev_mode_never_opens_fresh_files(tmp_path, monkeypatch):
    import scripts.d2_dataset_report as dr
    for s in ("d2_id", "d2_ood_T", "d2_id_fresh", "d2_ood_T_fresh"):
        (tmp_path / f"{s}.h5").write_bytes(b"")
    seen = []
    monkeypatch.setattr(dr, "DATA", tmp_path)
    monkeypatch.setattr(dr, "OUT", tmp_path / "out")
    monkeypatch.setattr(dr, "report_file", lambda h: seen.append(Path(h).stem) or {"n": 0})
    monkeypatch.setattr(dr, "to_markdown", lambda rep: "")
    dr.main()
    assert seen == ["d2_id", "d2_ood_T"]
    with pytest.raises(ValueError, match="fresh"):
        dr.main([tmp_path / "d2_id_fresh.h5"])
    seen.clear()
    rec = {"n": 0, "done": 0, "converged": {}, "rejected_total": 0, "valid": 0}
    monkeypatch.setattr(dr, "report_fresh_file", lambda h, splits=None: seen.append((Path(h).stem, splits)) or rec)
    (tmp_path / "splits_id_fresh.json").write_text('{"cal": [0], "test": [1]}')
    dr.main_fresh()
    assert seen == [("d2_id_fresh", {"cal": [0], "test": [1]}), ("d2_ood_T_fresh", None)]
    assert (tmp_path / "out" / "dataset_report_fresh.json").exists()
    assert not (tmp_path / "out" / "dataset_report.json").read_text().count("fresh")
