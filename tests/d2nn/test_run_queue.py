import json
from pathlib import Path

from scripts.d2_run_queue import expand, pending, run_dir

Q = json.loads(Path("scripts/d2_queue_2b.json").read_text())


def test_expand_counts_and_defaults():
    jobs = expand(Q)
    assert len(jobs) == sum(len(e["seeds"]) for e in Q)
    j = next(j for j in jobs if j["tag"] == "noL2" and j["seed"] == 3)
    assert j["model_kw"] == {"l2": False} and j["n_train"] == 0 and j["epochs"] is None and j["lr"] is None


def test_equal_steps_rule():
    base = {"heronet": 150, "fno": 100, "unet": 100}
    for e in Q:
        if e.get("n_train"):
            assert e["epochs"] * e["n_train"] == base[e["model"]] * 960


def test_pending_skips_finished(tmp_path):
    jobs = expand(Q[:2])
    d = run_dir(jobs[0], tmp_path)
    d.mkdir(parents=True)
    (d / "summary.json").write_text("{}")
    assert jobs[0] not in pending(jobs, tmp_path) and jobs[1] in pending(jobs, tmp_path)


def test_queue_entries_build():
    from hero_no.d2nn.baselines import build

    seen = set()
    for e in Q:
        key = (e["model"], json.dumps(e.get("model_kw", {}), sort_keys=True))
        if key in seen:
            continue
        seen.add(key)
        m = build(e["model"], **e.get("model_kw", {}))
        assert sum(p.numel() for p in m.parameters()) >= 0


QR2 = json.loads(Path("scripts/d2_queue_r2.json").read_text())


def test_null_tag_is_main_run(tmp_path):
    from scripts import d2_run_queue as rq

    job = {"model": "fno_res", "tag": None, "seed": 2, "model_kw": {}, "n_train": 0, "epochs": None, "lr": None}
    assert run_dir(job, tmp_path) == tmp_path / "fno_res" / "seed_2"
    assert "--tag" not in rq._cmd(job, tmp_path)
    tagged = dict(job, model="fno", tag="b18k")
    assert run_dir(tagged, tmp_path) == tmp_path / "fno__b18k" / "seed_2"
    assert "--tag" in rq._cmd(tagged, tmp_path)
    assert [j["tag"] for j in expand([{"model": "fno_res", "seeds": [0]}])] == [None]


def test_log_name():
    from scripts.d2_run_queue import log_name

    assert log_name(Path("scripts/d2_queue_2b.json")) == "queue_2b.log"
    assert log_name(Path("scripts/d2_queue_de_s34.json")) == "queue_de_s34.log"
    assert log_name(Path("scripts/d2_queue_r2.json")) == "queue_r2.log"


def test_r2_queue_budgets():
    for e in QR2:
        if e.get("tag") == "b18k" or e["model"] == "fno_res":
            assert e["epochs"] == 150 and e["lr"] == 1e-3
        if e.get("n_train"):
            assert e["epochs"] * e["n_train"] == 150 * 960
        if e["model"] == "heronet":
            assert "epochs" not in e and "lr" not in e


def test_r2_queue_entries_build():
    from hero_no.d2nn.baselines import build

    seen = set()
    for e in QR2:
        key = (e["model"], json.dumps(e.get("model_kw", {}), sort_keys=True))
        if key in seen:
            continue
        seen.add(key)
        m = build(e["model"], **e.get("model_kw", {}))
        assert sum(p.numel() for p in m.parameters()) >= 0


def test_run_name_matches_d2_train():
    from scripts import d2_run_queue as rq
    from scripts.d2_train import run_name

    for m, t in (("fno", None), ("fno", ""), ("fno", "b18k"), ("heronet", "T1")):
        assert rq.run_name(m, t) == run_name(m, t)
