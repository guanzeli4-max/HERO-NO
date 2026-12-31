import json

import numpy as np
import pytest

from tests.d2nn.conftest import _prior_cache_in_tmp, synth_h5  # noqa: F401,E402


@pytest.fixture
def pred_root(tmp_path):
    rng = np.random.default_rng(0)
    y = rng.normal(size=(3, 3, 4, 4))
    index = np.array([5, 7, 9])
    for s in range(3):
        d = tmp_path / "heronet" / f"seed_{s}"
        d.mkdir(parents=True)
        np.savez(d / "pred_test.npz", index=index, y=y, pred=y + s * 0.01)
    (tmp_path / "heronet" / "seed_0" / "target_stats.json").write_text(json.dumps({"std": [0.1, 0.05, 0.5]}))
    d = tmp_path / "prior" / "seed_0"
    d.mkdir(parents=True)
    np.savez(d / "pred_test.npz", index=index, y=y, pred=y)
    return tmp_path


@pytest.fixture
def pred_root_full(tmp_path):
    """heronet seeds 0-2 with cal (index 0..5), test (index 6..9), ood_T (index 0..3) and target stats."""
    rng = np.random.default_rng(1)
    sets = {"cal": np.arange(0, 6), "test": np.arange(6, 10), "ood_T": np.arange(0, 4)}
    ys = {k: rng.normal(size=(len(i), 3, 8, 8)) for k, i in sets.items()}
    for s in range(3):
        d = tmp_path / "heronet" / f"seed_{s}"
        d.mkdir(parents=True)
        for k, i in sets.items():
            np.savez(d / f"pred_{k}.npz", index=i, y=ys[k], pred=ys[k] + 0.1 * rng.normal(size=ys[k].shape))
    (tmp_path / "heronet" / "seed_0" / "target_stats.json").write_text(
        json.dumps({"mean": [0.0, 0.0, 0.0], "std": [0.1, 0.05, 0.5]}))
    return tmp_path
