import json

from scripts.r2_compare_outputs import main


def _w(d, name, obj):
    d.mkdir(exist_ok=True)
    (d / name).write_text(json.dumps(obj))


def test_compare_outputs_equal_and_diff(tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    _w(a, "x_a05.json", {"profile": "dev", "runs": {"m": "m"}, "v": [1.0, {"c": 0.1}]})
    _w(b, "x_a05.json", {"profile": "fresh", "runs": {"m": "m__b18k"}, "v": [1.0, {"c": 0.1}]})
    argv = [str(a), str(b), "--files", "x_a*.json,none*.json", "--ignore", "profile,runs"]
    assert main(argv) == 0
    assert main([str(a), str(b), "--files", "x_a*.json"]) == 1          # profile/runs differ when not ignored
    _w(b, "x_a05.json", {"profile": "dev", "runs": {}, "v": [1.0, {"c": 0.1 + 1e-12}]})
    assert main(argv) == 1
    assert "$.v[1].c" in capsys.readouterr().out
    (b / "x_a05.json").unlink()
    assert main(argv) == 1                                              # missing in B
    assert main([str(a), str(b), "--files", "nothing*.json"]) == 1      # no file matches
