import importlib.util
from pathlib import Path

import numpy as np
import pytest

from hero_no.d2.grid import cell_average
from hero_no.d2.sampling import ID_RANGES, draw_sample, evaluate_inputs, fine_inputs

_p = Path(__file__).resolve().parents[2] / "scripts" / "d2_export_fem_test.py"
_s = importlib.util.spec_from_file_location("d2_export_fem_test", _p)
exp = importlib.util.module_from_spec(_s)
_s.loader.exec_module(exp)


def test_selection_deterministic_sorted_unique_subset():
    cand = list(range(0, 640, 2))
    a = exp.select_indices(cand)
    assert a == exp.select_indices(cand[::-1])
    assert a == sorted(a) and len(set(a)) == 16 and set(a) <= set(cand)
    assert exp.select_indices(cand, seed=1) != a


def test_selection_too_few_raises():
    with pytest.raises(ValueError):
        exp.select_indices(range(5))


@pytest.fixture(scope="module")
def stored():
    spec = draw_sample(12345, ID_RANGES)
    fine = fine_inputs(spec)
    _, inp = evaluate_inputs(spec, 32, fine=fine)
    si = {"eps_tau": inp.eps_tau.astype(np.float32), "sigma": cell_average(inp.sigma, 4, 1).astype(np.float32),
          "lam": cell_average(inp.lam, 4, 1).astype(np.float32), "chan": inp.chan.astype(np.float32)}
    ss = {k: float(getattr(spec, k)) for k in exp.SCALAR_KEYS}
    return spec, fine, si, ss


def test_reconstruction_ok(stored):
    spec, fine, si, ss = stored
    dev = exp.check_reconstruction(spec, si, ss, n=32, fine=fine)
    assert max(dev.values()) < 1e-6


def test_reconstruction_input_mismatch_raises(stored):
    spec, fine, si, ss = stored
    bad = dict(si, sigma=si["sigma"] * 1.001)
    with pytest.raises(ValueError, match="sigma"):
        exp.check_reconstruction(spec, bad, ss, n=32, fine=fine)


def test_reconstruction_scalar_mismatch_raises(stored):
    spec, fine, si, ss = stored
    with pytest.raises(ValueError, match="rib_frac"):
        exp.check_reconstruction(spec, si, dict(ss, rib_frac=ss["rib_frac"] * 1.01), n=32, fine=fine)
