"""Architecture and training configuration of every D2 model, read from code and from the run summaries.

Architecture: the constructor defaults of the classes that scripts/d2_train.py builds (main runs pass no
model_kw), via inspect.signature. Training: epochs, learning rate, batch size, n_train and the parameter
count from outputs/d2nn/<model>/seed_<s>/summary.json (checked equal over seeds 0-4); optimizer, weight
decay, warm-up and schedule from the train() signature of scripts/d2_train.py. Optimizer steps =
epochs * ceil(n_train / batch). Nothing is trained or evaluated.

--runs r1 (round-1 runs) reproduces the committed file. --runs r2 reads the r2 run directories (label -> run
through hero_no.d2eval.profiles.RUNS; every entry of "models" carries its "run") and asserts the optimizer-update
budget: 18,000 for heronet, unet, deeponet, fno, lno and fno_res, 12,000 for mlp and pinn (STEPS_R2). It also writes
a "budget_12k" block: the training configuration of the round-1 (12k-update) unet, deeponet, fno and lno runs.

Run:  python scripts/d2_model_config.py [--runs {r1,r2}] [--out DIR]
Out:  <out>/model_config.json (default outputs/d2eval/model_config.json)
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from hero_no.d2eval.profiles import get_runs  # noqa: E402
from hero_no.d2nn.baselines import _BASE, HERONOD2  # noqa: E402
from hero_no.d2nn.fno_res import FNOResD2  # noqa: E402
from hero_no.residual.additive import AdditiveResidual  # noqa: E402
from hero_no.residual.multiplicative import MultiplicativeResidual  # noqa: E402
from scripts import d2_train  # noqa: E402

OUT = ROOT / "outputs" / "d2eval" / "model_config.json"
MODELS = ("heronet", "fno", "deeponet", "unet", "lno", "mlp", "pinn")
SEEDS = range(5)
PRED_ROOT = ROOT / "outputs" / "d2nn"
MODELS_R2 = MODELS + ("fno_res",)
STEPS_R2 = {"heronet": 18000, "unet": 18000, "deeponet": 18000, "fno": 18000, "lno": 18000, "fno_res": 18000,
            "mlp": 12000, "pinn": 12000}
BUDGET_12K = ("unet", "deeponet", "fno", "lno")          # r1 runs of the models that got the 18k-update re-runs
STEPS_12K = 12000


def _defaults(fn) -> dict:
    out = {}
    for k, v in inspect.signature(fn).parameters.items():
        if k == "self" or v.default is inspect.Parameter.empty:
            continue
        out[k] = list(v.default) if isinstance(v.default, tuple) else v.default
    return out


def _arch(m: str) -> dict:
    if m == "heronet":
        return {"heronet": _defaults(HERONOD2.__init__),
                "l4_additive": {k: v for k, v in _defaults(AdditiveResidual.__init__).items() if k == "n_layers"},
                "l3_multiplicative": {k: v for k, v in _defaults(MultiplicativeResidual.__init__).items()
                                      if k in ("r_min", "r_max")}}
    if m == "fno_res":
        return _defaults(FNOResD2.__init__)
    return _defaults(_BASE[m].__init__)


def optimizer_steps(epochs: int, n_train: int, batch: int) -> tuple[int, int]:
    """(steps_per_epoch, optimizer_steps) = (ceil(n_train / batch), epochs * steps_per_epoch)."""
    spe = math.ceil(n_train / batch)
    return spe, epochs * spe


def _train(m: str, root=PRED_ROOT) -> dict:
    keys = ("epochs", "lr", "batch", "n_train", "n_parameters")
    rows = []
    for s in SEEDS:
        d = json.loads((Path(root) / f"{m}/seed_{s}/summary.json").read_text(encoding="utf-8"))
        rows.append({k: d[k] for k in keys})
    if any(r != rows[0] for r in rows):
        raise ValueError(f"{m}: training configuration differs between seeds: {rows}")
    t = dict(rows[0])
    t["steps_per_epoch"], t["optimizer_steps"] = optimizer_steps(t["epochs"], t["n_train"], t["batch"])
    return t


def compute(runs_name: str = "r1", root=PRED_ROOT) -> dict:
    tr = _defaults(d2_train.train)
    common = {"optimizer": "AdamW", "weight_decay": tr["weight_decay"], "warmup_epochs": tr["warmup_epochs"],
              "schedule": "linear warm-up, then cosine decay (scripts/d2_train.py _cosine_warmup)",
              "pinn_pde_lambda": d2_train.PDE_LAMBDA,
              "defaults_code": {"DEFAULTS": d2_train.DEFAULTS, "BASE_DEFAULT": d2_train.BASE_DEFAULT}}
    if runs_name == "r1":
        models = {m: {"arch": _arch(m), "train": _train(m, root)} for m in MODELS}
        ratio = models["heronet"]["train"]["optimizer_steps"] / models["fno"]["train"]["optimizer_steps"]
        base_steps = {models[m]["train"]["optimizer_steps"] for m in MODELS if m != "heronet"}
        if len(base_steps) != 1:
            raise ValueError(f"baselines differ in optimizer steps: {base_steps}")
        return {"common": common, "models": models, "steps_ratio_heronet_vs_baselines": ratio}
    runs = get_runs(runs_name)
    models = {m: {"run": runs[m], "arch": _arch(m), "train": _train(runs[m], root)} for m in MODELS_R2}
    for m, want in STEPS_R2.items():
        got = models[m]["train"]["optimizer_steps"]
        if got != want:
            raise ValueError(f"{m} ({runs[m]}): {got} optimizer steps, expected {want}")
    r1 = get_runs("r1")
    budget = {}
    for m in BUDGET_12K:
        t = _train(r1[m], root)
        if t["optimizer_steps"] != STEPS_12K:
            raise ValueError(f"{m} ({r1[m]}): {t['optimizer_steps']} optimizer steps, expected {STEPS_12K}")
        budget[m] = {"run": r1[m], "train": t}
    return {"common": common, "models": models, "budget_12k": budget,
            "steps_ratio_heronet_vs_fno": models["heronet"]["train"]["optimizer_steps"]
            / models["fno"]["train"]["optimizer_steps"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="r2", choices=("r1", "r2"))
    ap.add_argument("--out", default=None, help="output directory (default: outputs/d2eval)")
    a = ap.parse_args(argv)
    d = {"profile": "dev", "runs": get_runs(a.runs), **compute(a.runs)}
    out = Path(a.out) / "model_config.json" if a.out else OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d, indent=1), encoding="utf-8")
    for m, v in d["models"].items():
        print(m, v["train"])
    for k in ("steps_ratio_heronet_vs_baselines", "steps_ratio_heronet_vs_fno"):
        if k in d:
            print(k, d[k])


if __name__ == "__main__":
    main()
