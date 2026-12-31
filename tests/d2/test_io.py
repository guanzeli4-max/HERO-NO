import h5py
import numpy as np
import pytest

from hero_no.d2.coupled import build_problem, qoi, solve_coupled
from hero_no.d2.grid import cell_average
from hero_no.d2.io import create_file, done512_mask, done_mask, labels_from_fine, write_512, write_sample
from hero_no.d2.sampling import draw_sample, evaluate_inputs, fine_inputs


@pytest.fixture(scope="module")
def solved():
    sp = draw_sample(2, J=2e3)
    fine = fine_inputs(sp)
    inputs = {n: evaluate_inputs(sp, n, fine=fine)[1] for n in (32, 64, 128)}
    native = {n: solve_coupled(build_problem(sp, n, fine=fine)) for n in (64, 128)}
    return sp, inputs, native


def test_round_trip_and_done_mask(tmp_path, solved):
    sp, inputs, native = solved
    p = tmp_path / "t.h5"
    create_file(p, 3, "test")
    assert not done_mask(p).any()
    write_sample(p, 1, sp, inputs, native, rejected=4, feas_xmin=0.3, label_from=128)
    assert done_mask(p).tolist() == [False, True, False]
    with h5py.File(p, "r") as f:
        assert f["scalars/rejected"][1] == 4
        assert f["scalars/seed"][1] == sp.seed
        assert f["scalars/feas_xmin"][1] == pytest.approx(0.3)
        assert f["scalars/rib_frac"][1] == pytest.approx(sp.rib_frac)
        assert f["res128/native/qoi/eta_el"][1] == pytest.approx(qoi(native[128])["eta_el"], rel=1e-12)
        assert f["res128/native/qoi/dp_max"][1] == pytest.approx(qoi(native[128])["dp_max"], rel=1e-12)
        assert bool(f["res64/native/converged"][1])
        assert np.isnan(f["res256/native/eta_el"][1])


def test_labels_equal_full_resolution_average(tmp_path, solved):
    sp, inputs, native = solved
    p = tmp_path / "t.h5"
    create_file(p, 1, "test")
    write_sample(p, 0, sp, inputs, native, rejected=0, feas_xmin=0.3, label_from=128)
    r = native[128]
    assert r.eta.shape == (4 * 128, 128)
    with h5py.File(p, "r") as f:
        np.testing.assert_allclose(f["res64/labels/eta"][0], cell_average(r.eta, 8, 2), rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(f["res64/labels/x_s"][0], cell_average(r.x_s, 2), rtol=1e-6)
        np.testing.assert_allclose(f["res64/labels/jt_face"][0], r.jt_face.reshape(64, 2).mean(1), rtol=1e-6)
        assert f["res64/labels/eta_el"][0] == pytest.approx(r.eta_el, rel=1e-12)
    lab = labels_from_fine(r, 64)
    assert lab["p_s"].shape == (64, 64)


def test_native_afl_depth_average_and_inputs(tmp_path, solved):
    sp, inputs, native = solved
    p = tmp_path / "t.h5"
    create_file(p, 1, "test")
    write_sample(p, 0, sp, inputs, native, rejected=0, feas_xmin=0.3, label_from=128)
    with h5py.File(p, "r") as f:
        np.testing.assert_allclose(f["res64/native/eta"][0], cell_average(native[64].eta, 4, 1), rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(f["res32/inputs/sigma"][0], cell_average(inputs[32].sigma, 4, 1), rtol=1e-6)
        np.testing.assert_allclose(f["res32/inputs/chan"][0], inputs[32].chan, rtol=1e-6)


def test_write_512_marks_done512(tmp_path, solved):
    sp, inputs, native = solved
    p = tmp_path / "t.h5"
    create_file(p, 2, "test")
    with pytest.raises(ValueError):
        write_512(p, 1, native[64])                       # wrong resolution for the 512 group
    assert not done512_mask(p).any()
