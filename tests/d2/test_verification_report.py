import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "d2_verification_report", Path(__file__).resolve().parents[2] / "scripts" / "d2_verification_report.py")
vr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vr)


def test_report_fast_keys_and_mms_order():
    r = vr.report(fast=True)
    assert {"commit", "solver_tolerances", "mms", "isobaric_analytic", "dgm_ode", "cosh_afl",
            "conservation"} <= set(r)
    for key in ("dirichlet_first", "neumann_first"):
        assert r["mms"][key]["asymptotic_order"] >= 1.9
    assert all(x["converged"] for x in r["dgm_ode"]["rows"])
    assert "Scope" in vr.to_md(r)
