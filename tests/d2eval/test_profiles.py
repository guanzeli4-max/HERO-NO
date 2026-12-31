import pytest

from hero_no.d2eval import profiles as P
from hero_no.d2eval.load import OUT_ROOT, ROOT


def test_dev_profile_identity():
    d = P.get_profile("dev")
    assert d is P.DEV
    assert d.out_root == OUT_ROOT
    for k in ("test", "cal", "test_res128_cpu", "ood_epstau", "train"):
        assert d.key(k) == k


def test_fresh_profile_keys():
    f = P.get_profile("fresh")
    assert f.out_root == ROOT / "outputs" / "d2eval_fresh"
    assert f.key("cal") == "id_fresh_cal"
    assert f.key("test") == "id_fresh_test"
    assert f.key("cal_res128") == "id_fresh_cal_res128_cpu"
    assert f.key("test_res128_cpu") == "id_fresh_test_res128_cpu"
    assert f.key("ood_epstau") == "ood_epstau_fresh"
    assert f.key("ood_T") == "ood_T_fresh"
    assert f.key("ood_rib") == "ood_rib_fresh"
    assert f.key("train") == "train"
    assert f.key("val") == "val"


def test_runs_r2_map():
    r1, r2 = P.get_runs("r1"), P.get_runs("r2")
    assert set(r1) == {"heronet", "prior", "mlp", "unet", "deeponet", "fno", "lno", "pinn"}
    assert all(k == v for k, v in r1.items())
    assert r2["fno"] == "fno__b18k"
    for n in ("unet", "deeponet", "lno"):
        assert r2[n] == f"{n}__b18k"
    for n in ("mlp", "heronet", "prior", "pinn"):
        assert r2[n] == n
    assert r2["fno_res"] == "fno_res"
    assert "fno_res" not in r1


def test_get_runs_returns_copy_and_unknown_raises():
    r = P.get_runs("r1")
    r["fno"] = "x"
    assert P.get_runs("r1")["fno"] == "fno"
    with pytest.raises(ValueError):
        P.get_runs("r3")
    with pytest.raises(ValueError):
        P.get_profile("nope")


def test_seeds_of():
    assert P.seeds_of("prior") == (0,)
    assert P.seeds_of("prior__b18k") == (0,)
    assert P.seeds_of("fno") == (0, 1, 2, 3, 4)
    assert P.seeds_of("fno__b18k") == (0, 1, 2, 3, 4)
