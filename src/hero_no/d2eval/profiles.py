"""Evaluation profiles (dev/fresh data) and run maps (r1/r2).

Rule: dev pred keys are the set labels. JSON keys stay the dev labels;
``profile.key(label)`` is applied only when loading prediction files.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .load import OUT_ROOT, ROOT

_R1 = {n: n for n in ("heronet", "prior", "mlp", "unet", "deeponet", "fno", "lno", "pinn")}
_R2 = {**{n: (f"{n}__b18k" if n in ("unet", "deeponet", "fno", "lno") else n) for n in _R1},
       "fno_res": "fno_res"}
RUNS: dict[str, dict[str, str]] = {"r1": _R1, "r2": _R2}


@dataclass(frozen=True)
class Profile:
    name: str
    keymap: dict[str, str] = field(default_factory=dict)
    out_root: Path = OUT_ROOT

    def key(self, label: str) -> str:
        return self.keymap.get(label, label)


DEV = Profile("dev", {}, OUT_ROOT)
FRESH = Profile(
    "fresh",
    {
        "cal": "id_fresh_cal",
        "test": "id_fresh_test",
        "cal_res128": "id_fresh_cal_res128_cpu",
        "test_res128_cpu": "id_fresh_test_res128_cpu",
        "ood_epstau": "ood_epstau_fresh",
        "ood_T": "ood_T_fresh",
        "ood_rib": "ood_rib_fresh",
    },
    ROOT / "outputs" / "d2eval_fresh",
)
PROFILES = {"dev": DEV, "fresh": FRESH}


def get_profile(name: str) -> Profile:
    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r}; valid: {sorted(PROFILES)}")
    return PROFILES[name]


def get_runs(name: str) -> dict[str, str]:
    if name not in RUNS:
        raise ValueError(f"unknown run map {name!r}; valid: {sorted(RUNS)}")
    return dict(RUNS[name])


def seeds_of(run: str) -> tuple:
    if run == "prior" or run.startswith("prior__"):
        return (0,)
    return (0, 1, 2, 3, 4)
