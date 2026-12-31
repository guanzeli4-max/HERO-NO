import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from d2_generate import OFFSET, _ranges, _write_fresh_splits  # noqa: E402

from hero_no.d2.sampling import ID_RANGES, OOD_RANGES  # noqa: E402
from hero_no.d2nn.dataset import load_key  # noqa: E402


def test_offsets_disjoint():
    n_max = {"id": 1760, "id_fresh": 640}
    spans = sorted((o, o + 1000 * n_max.get(s, 200)) for s, o in OFFSET.items())
    assert all(a_end <= b_start for (_, a_end), (b_start, _) in zip(spans, spans[1:]))
    assert OFFSET["id_fresh"] == 40_000_000 and OFFSET["ood_rib_fresh"] == 70_000_000


def test_fresh_ranges():
    assert _ranges("id_fresh") is ID_RANGES and _ranges("ood_T_fresh") is OOD_RANGES["ood_T"]


def test_fresh_split_file(tmp_path):
    _write_fresh_splits(tmp_path / "d2_id_fresh.h5", 640)
    s = json.loads((tmp_path / "splits_id_fresh.json").read_text())
    assert len(s["cal"]) == len(s["test"]) == 320 and not set(s["cal"]) & set(s["test"])
    assert sorted(s["cal"] + s["test"]) == list(range(640))
    assert not (tmp_path / "splits_id.json").exists()


def test_load_key_routes(synth_h5):
    d = synth_h5.parent
    shutil.copy(synth_h5, d / "d2_id_fresh.h5")
    shutil.copy(synth_h5, d / "d2_ood_T_fresh.h5")
    (d / "splits_id_fresh.json").write_text(json.dumps({"cal": [0, 3], "test": [1, 2, 3]}))
    assert load_key("id_fresh_test", 64, d).indices == [1, 2]      # sample 3 is dropped (unconverged)
    assert load_key("id_fresh_cal", 64, d).h5_path.name == "d2_id_fresh.h5"
    assert load_key("ood_T_fresh", 64, d).h5_path.name == "d2_ood_T_fresh.h5"
    assert load_key("test", 64, d).h5_path.name == "d2_id.h5"
