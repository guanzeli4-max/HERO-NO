"""Engineering functionals on layout-a fields (Plan 2b, spec 6.1 Table 3). Same functional on prediction and
label; native full-resolution QoIs are compared separately.

Inputs are (N, n, n) per field, row index = through-thickness. Row 0 of both the support (x_H2) and the AFL
(eta, jt) grid is the cell row adjacent to the support/AFL interface; AFL row n-1 is the cell row adjacent
to the electrolyte (hero_no.d2.grid). The functionals act on cell averages, so they differ from the native
solver QoIs (hero_no.d2.coupled.qoi), which are taken on traces:
  eta_el   mean of the AFL cell row n-1; the native eta_el is the Dirichlet value at the electrolyte face
           (half a cell row deeper in the AFL, the cell average lies below the face value).
  conc_loss  Nernst loss (R T / 2F) ln[(x_in / (1 - x_in)) ((1 - xb) / xb)] of the mean composition xb of
           support cell row 0 relative to the inlet (binary H2/H2O, total pressure cancels) [V].
  x_min    minimum over all support cells; the native x_min is the minimum of the interface trace x_int.
  jt_max   maximum over all AFL cells of j~ = j / (J / l_a); the native jt_max is the maximum of the
           electrolyte-face trace jt_face.
  delta90  depth from the electrolyte face that holds 90 % of the current: the row profile p_k = mean_x jt
           is cumulated from row n-1 towards row 0 and the 0.9 crossing is interpolated linearly within the
           crossing cell row, in cell units times l_a / n, returned in um.
"""
from __future__ import annotations

import numpy as np

R, F = 8.314462618, 96485.33212
XB_CLIP = 1e-9


def eta_el(eta):
    return eta[:, -1, :].mean(1)


def interface_mean(x_s):
    return x_s[:, 0, :].mean(1)


def conc_loss(x_s, T, x_in):
    xb = np.clip(interface_mean(x_s), XB_CLIP, 1 - XB_CLIP)
    return R * T / (2 * F) * np.log((x_in / (1 - x_in)) * ((1 - xb) / xb))


def x_min(x_s):
    return x_s.reshape(len(x_s), -1).min(1)


def jt_max(jt):
    return jt.reshape(len(jt), -1).max(1)


def delta90(jt, la):
    p = jt.mean(2)[:, ::-1]                                   # (N, n), index 0 = electrolyte face row
    n = p.shape[1]
    tot = p.sum(1, keepdims=True)
    if not (np.isfinite(p).all() and (tot > 0).all()):
        raise ValueError("delta90: non-finite profile or non-positive total current")
    C = np.cumsum(p, 1) / tot
    out = np.empty(len(p))
    for i in range(len(p)):
        hit = np.flatnonzero(C[i] >= 0.9)                     # first crossing; robust to a non-monotone C
        # C[i, -1] == 1 up to rounding (cumsum / its own total), so a crossing always exists;
        # the n - 1 fallback only guards a last-ulp shortfall and is unreachable in exact arithmetic
        m = int(hit[0]) if hit.size else n - 1
        c0 = 0.0 if m == 0 else C[i, m - 1]
        out[i] = (m + (0.9 - c0) / max(C[i, m] - c0, 1e-30)) / n
    return out * np.asarray(la, dtype=np.float64) * 1e6


QOI_FUNCS = {
    "eta_el": lambda f, inp: eta_el(f[:, 1]),
    "conc_loss": lambda f, inp: conc_loss(f[:, 0], inp["T"], inp["x_in"]),
    "x_min": lambda f, inp: x_min(f[:, 0]),
    "jt_max": lambda f, inp: jt_max(f[:, 2]),
    "delta90": lambda f, inp: delta90(f[:, 2], inp["la"]),
}
QOI_UNITS = {"eta_el": "V", "conc_loss": "V", "x_min": "-", "jt_max": "- (j / (J/l_a))", "delta90": "um"}
MDAPE_QOIS = ("eta_el", "x_min", "jt_max", "delta90")      # no sign change; conc_loss can approach 0
NATIVE_QOIS = ("eta_el", "x_min", "jt_max")
