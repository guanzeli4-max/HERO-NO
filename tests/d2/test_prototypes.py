import numpy as np

from hero_no.d2.coupled import is_feasible
from hero_no.d2.prototypes import field_ratio, prototype_specs


def test_prototypes_are_feasible_and_sixteen():
    specs, notes = prototype_specs()
    assert len(specs) == 16 and len(notes) == 16
    assert all(is_feasible(s)[0] for s in specs)


def test_field_ratio():
    within = np.array([0.1, 0.2, 0.3])
    means = np.array([1.0, 2.0, 3.0])
    assert field_ratio(within, means) == np.median(within) / np.std(means, ddof=1)
