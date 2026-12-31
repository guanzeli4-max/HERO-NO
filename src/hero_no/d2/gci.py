"""Grid Convergence Index, three systematically refined grids, constant r
(Celik et al., J. Fluids Eng. 130 (2008) 078001; LC Sec. 4).

Classification by ratio = e32 / e21 (e21 = phi_mid - phi_fine, e32 = phi_coarse - phi_mid):
  ratio < 0        oscillatory (flag), observed order undefined: p = nan.
  0 <= ratio <= 1  diverging / non-monotone (flag), observed order undefined: p = nan.
  In both cases gci_fine = 3 * max(rel21, rel32), the Roache-conservative estimate
  (rel21 = |e21 / phi_fine|, rel32 = |e32 / phi_mid|; absolute value if the reference is 0).
  ratio > 1        converging: observed order p = |ln ratio| / ln r, F_s = 1.25.
"""
from __future__ import annotations

import math


def gci_three(phi_fine: float, phi_mid: float, phi_coarse: float, r: float = 2.0) -> dict:
    e32 = phi_coarse - phi_mid
    e21 = phi_mid - phi_fine
    if e21 == 0.0:
        return {"p": float("nan"), "e21": 0.0, "gci_fine": 0.0,
                "oscillatory": False, "diverging": False}
    rel21 = abs(e21 / phi_fine) if phi_fine != 0 else abs(e21)
    rel32 = abs(e32 / phi_mid) if phi_mid != 0 else abs(e32)
    ratio = e32 / e21
    if ratio <= 1:  # observed order undefined (ratio 1 gives r**0 - 1 = 0 in the denominator)
        return {"p": float("nan"), "e21": rel21, "gci_fine": 3.0 * max(rel21, rel32),
                "oscillatory": ratio < 0, "diverging": ratio >= 0}
    p = math.log(ratio) / math.log(r)
    return {"p": p, "e21": rel21, "gci_fine": 1.25 * rel21 / (r ** p - 1),
            "oscillatory": False, "diverging": False}
