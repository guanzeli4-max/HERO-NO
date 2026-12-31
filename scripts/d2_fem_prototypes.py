"""Run the FEniCSx solver on outputs/d2/prototypes/<prefix>_XX.npz (VM, hero-fem; Amendment B, B4).
Usage: python scripts/d2_fem_prototypes.py [proto|test] [index ...]"""
import sys
import time
from pathlib import Path

import numpy as np

from hero_no.fem.d2_fenicsx import solve_coupled_fe

D = Path(__file__).resolve().parents[1] / "outputs" / "d2" / "prototypes"
MAX_OUTER = 60                                     # Anderson converges in ~10-20; beyond 60 it has failed
prefix = sys.argv[1] if len(sys.argv) > 1 else "proto"
only = {int(a) for a in sys.argv[2:]}
for f in sorted(D.glob(f"{prefix}_[0-9][0-9].npz")):
    if only and int(f.stem[-2:]) not in only:
        continue
    out_f = f.with_name(f.stem + "_fem.npz")
    if out_f.exists():
        print(f.name, "already done", flush=True)
        continue
    z = np.load(f)
    t = time.perf_counter()
    args = (z["eps_tau"], z["sigma"], z["istar"], float(z["rib_frac"]), float(z["x_in"]), float(z["J"]),
            float(z["b_h"]), float(z["b_w"]), float(z["la"]), float(z["d_pore"]), float(z["T"]))
    out = None
    for inner in (False, True):                    # retry strongly coupled cases with an inner galvanostatic loop
        try:
            out = solve_coupled_fe(*args, max_outer=MAX_OUTER, verbose=True, inner_galvanostatic=inner)
            out["inner_galvanostatic"] = inner
            break
        except RuntimeError as e:                  # reported, not hidden: the comparison lists it as missing
            print(f.name, f"FAILED (inner_galvanostatic={inner}):", e, flush=True)
    if out is None:
        continue
    out["runtime_s"] = time.perf_counter() - t
    np.savez_compressed(out_f, **out)
    print(f.name, "outer iterations", out["iters"], f"{out['runtime_s']:.0f} s", flush=True)
