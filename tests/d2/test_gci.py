import pytest

from hero_no.d2.gci import gci_three


def test_second_order_sequence():
    phi = lambda h: 1.0 + 0.3 * h ** 2
    out = gci_three(phi(0.25), phi(0.5), phi(1.0))
    assert out["p"] == pytest.approx(2.0, rel=1e-10)
    exact_rel_err = abs(phi(0.25) - 1.0) / phi(0.25)
    assert out["gci_fine"] == pytest.approx(1.25 * exact_rel_err, rel=1e-6)
    assert not out["oscillatory"]


def test_converged_to_roundoff_gives_zero():
    out = gci_three(1.0, 1.0, 1.0)
    assert out["gci_fine"] == 0.0


def _conservative(fine, mid, coarse):
    return 3.0 * max(abs((mid - fine) / fine), abs((coarse - mid) / mid))


def test_oscillatory_flagged_and_conservative():
    out = gci_three(1.00, 1.02, 0.99)
    assert out["oscillatory"] and not out["diverging"]
    assert out["gci_fine"] == pytest.approx(_conservative(1.00, 1.02, 0.99))


@pytest.mark.parametrize("fine, mid, coarse", [(1.0, 1.1, 1.2), (2.0, 2.5, 3.0), (0.5, 0.6, 0.7)])
def test_ratio_one_is_diverging_not_error(fine, mid, coarse):
    # e32 == e21 -> ratio == 1 -> p == 0 would divide by r**0 - 1 = 0; must be flagged, not raised
    out = gci_three(fine, mid, coarse)
    assert out["diverging"] is True and out["oscillatory"] is False
    assert out["gci_fine"] == pytest.approx(_conservative(fine, mid, coarse))


def test_diverging_sequence_flagged():
    out = gci_three(1.0, 1.05, 1.06)   # e21 = 0.05, e32 = 0.01, ratio 0.2
    assert out["diverging"] is True
    assert out["gci_fine"] == pytest.approx(_conservative(1.0, 1.05, 1.06))


def test_converging_and_oscillatory_not_diverging():
    assert gci_three(1.0 + 0.3 * 0.0625, 1.0 + 0.3 * 0.25, 1.0 + 0.3)["diverging"] is False
    assert gci_three(1.00, 1.02, 0.99)["diverging"] is False
