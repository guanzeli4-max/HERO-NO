"""Measure wall time and peak memory of one generator sample (main stage) and one 512^2 solve,
each in a fresh process, and derive worker counts: workers x peak <= 0.6 x RAM (Amendment B, B3).
Writes outputs/d2/generate_sizing.json."""
import json
import subprocess
import sys
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
CHILD = r"""
import os, time, json
os.environ["OMP_NUM_THREADS"] = "1"
import psutil, sys
sys.path.insert(0, r"{root}")
import scripts.d2_generate as g
t = time.perf_counter()
if "{stage}" == "main":
    g._one("id", 0)
else:
    g._solve_ref(0)
mi = psutil.Process().memory_info()
peak = getattr(mi, "peak_wset", None) or mi.rss
print(json.dumps({{"wall_s": time.perf_counter() - t, "peak_GB": peak / 1e9}}))
"""


def measure(stage: str) -> dict:
    out = subprocess.check_output([sys.executable, "-c", CHILD.format(root=ROOT, stage=stage)], text=True)
    return json.loads(out.strip().splitlines()[-1])


def main() -> None:
    ram = psutil.virtual_memory().total / 1e9
    cpus = psutil.cpu_count(logical=False) or psutil.cpu_count()
    res = {"ram_GB": ram, "physical_cores": cpus, "main": measure("main"), "512": measure("512")}
    res["workers"] = {s: max(1, min(cpus, int(0.6 * ram / res[s]["peak_GB"]))) for s in ("main", "512")}
    (ROOT / "outputs" / "d2").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "d2" / "generate_sizing.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
