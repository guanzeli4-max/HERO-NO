"""Gate 5 (Amendment B, B4): FV (256^2, DGM) vs FEniCSx P2 on the prototypes (pre-registered).
x_s, eta: rel L2 against the in-sample variation, ||a - b|| / ||b - mean b||;
p_s: gauge field p - P_ATM, plain rel L2; eta_el: relative difference. Pass: worst < 1e-2."""
import json
import sys
from pathlib import Path

import numpy as np

P_ATM = 101325.0
D = Path(__file__).resolve().parents[1] / "outputs" / "d2"


def rel_var(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b - b.mean()), 1e-30))


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def main(prefixes):
    rows = []
    for f in sorted(p for pre in prefixes for p in (D / "prototypes").glob(f"{pre}_[0-9][0-9].npz")):
        fe_f = f.with_name(f.stem + "_fem.npz")
        if not fe_f.exists():
            rows.append({"proto": f.stem, "missing": True})
            continue
        fv, fe = np.load(f), np.load(fe_f)
        rows.append({"proto": f.stem, "x_s": rel_var(fe["x_s"], fv["x_s"]), "eta": rel_var(fe["eta"], fv["eta"]),
                     "p_gauge": rel(fe["p_s"] - P_ATM, fv["p_s"] - P_ATM),
                     "eta_el": abs(float(fe["eta_el"]) - float(fv["eta_el"])) / abs(float(fv["eta_el"])),
                     "fe_iters": int(fe["iters"])})
    done = [r for r in rows if not r.get("missing")]
    keys = ("x_s", "eta", "p_gauge", "eta_el")
    worst = max((max(r[k] for k in keys) for r in done), default=float("nan"))
    ok = bool(done) and len(done) == len(rows) and worst < 1e-2
    (D / "fem_compare.json").write_text(json.dumps({"rows": rows, "worst": worst, "pass": ok}, indent=2),
                                        encoding="utf-8")
    L = ["# FV (256^2) vs FEniCSx (P2): gate 5\n", "| case | x_s rel L2/var | eta rel L2/var | p gauge rel L2 | eta_el rel | FE outer it |",
         "|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("missing"):
            L.append(f"| {r['proto']} | missing | | | | |")
        else:
            L.append(f"| {r['proto']} | {r['x_s']:.2e} | {r['eta']:.2e} | {r['p_gauge']:.2e} | {r['eta_el']:.2e} | {r['fe_iters']} |")
    L.append(f"\nWorst {worst:.2e}; gate (< 1e-2, all cases present): {'PASS' if ok else 'FAIL'}")
    (D / "fem_compare.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1:] or ["proto"]) else 1)
