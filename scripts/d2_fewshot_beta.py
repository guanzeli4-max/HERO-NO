"""Conditional coverage of one few-shot split-conformal calibration of size k (exact, no data).

Split-conformal prediction with k calibration scores at miscoverage alpha uses the
r-th smallest score, r = ceil((k + 1)(1 - alpha)) = k + 1 - l with l = floor((k + 1) alpha).
The finite-sample guarantee P(Y in band) >= 1 - alpha is marginal over the calibration draw.
For one fixed calibration set of size k (continuous scores), the coverage of the resulting
band is a random variable with law Beta(k + 1 - l, l) (Vovk 2012; Angelopoulos & Bates 2023,
Sec. 3.2). If l = 0 (r > k), the threshold is +inf and the coverage is one by construction.

For alpha in {0.05, 0.10} and k in {10, 20, 50, 100} this script writes l, r, whether the
threshold is the largest calibration score, the mean coverage, the 5 % quantile of the coverage
and P(coverage < 1 - 2 alpha) (0.90 at alpha = 0.05).

Run:  python scripts/d2_fewshot_beta.py
Out:  outputs/d2eval/fewshot_beta.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "d2eval" / "fewshot_beta.json"
KS = (10, 20, 50, 100)
ALPHAS = (("a05", 0.05), ("a10", 0.10))


def rank_l(k: int, alpha: float) -> int:
    """l = floor((k + 1) alpha), with a guard against float round-off (e.g. 21 * 0.05)."""
    return int(math.floor((k + 1) * alpha + 1e-9))


def row(k: int, alpha: float) -> dict:
    l = rank_l(k, alpha)
    r = k + 1 - l
    level = 1.0 - 2.0 * alpha
    if l == 0:
        return {"k": k, "alpha": alpha, "l": 0, "rank": r, "threshold_infinite": True,
                "threshold_is_max_score": False, "beta_a": None, "beta_b": None, "mean_coverage": 1.0,
                "q05_coverage": 1.0, "below_level": level, "p_below_level": 0.0}
    dist = beta(r, l)
    return {"k": k, "alpha": alpha, "l": l, "rank": r, "threshold_infinite": False,
            "threshold_is_max_score": r == k, "beta_a": r, "beta_b": l, "mean_coverage": r / (k + 1),
            "q05_coverage": float(dist.ppf(0.05)), "below_level": level, "p_below_level": float(dist.cdf(level))}


def compute() -> dict:
    return {"note": "coverage of one calibration of size k ~ Beta(k+1-l, l), l = floor((k+1) alpha); the "
                    "split-conformal guarantee is marginal over calibration draws. p_below_level = "
                    "P(coverage < 1 - 2 alpha).",
            "table": {tag: {str(k): row(k, a) for k in KS} for tag, a in ALPHAS}}


def main():
    d = compute()
    OUT.write_text(json.dumps(d, indent=1), encoding="utf-8")
    for tag, blk in d["table"].items():
        for k, r in blk.items():
            print(tag, k, r["l"], r["rank"], r["mean_coverage"], r["q05_coverage"], r["p_below_level"])


if __name__ == "__main__":
    main()
