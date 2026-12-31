import h5py
import numpy as np

import scripts.d2_generate as g
from hero_no.d2.fields import SpectralField
from hero_no.d2.sampling import ID_RANGES, draw_sample, evaluate_inputs
from scripts.d2_write_spectral import write_spectral


def test_coefficients_reproduce_stored_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "MAIN_RES", (64,))
    out = tmp_path / "g.h5"
    g.generate("id", 2, out, workers=1)
    assert write_spectral(out) == 2
    with h5py.File(out, "r") as f:
        seed = int(f["scalars/seed"][1])
        fld = SpectralField(omega=f["spectral/support/omega"][1], a=f["spectral/support/a"][1],
                            b=f["spectral/support/b"][1])
        stored = f["res64/inputs/eps_tau"][1]
    sp = draw_sample(seed, ID_RANGES)
    np.testing.assert_array_equal(fld.omega, sp.f_support.omega)
    np.testing.assert_allclose(evaluate_inputs(sp, 64)[1].eps_tau, stored, rtol=1e-6)
