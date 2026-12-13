"""Tag `E5b`: is the non-unimodality of g(k) real, or an alpha-grid artifact?

`E5` scanned `g(k)` with an alpha grid of step 0.1 and found `g'' ~ -0.84` on
A4L -- the mode sitting at a local MAXIMUM of `g(k)`, with minima on both sides.
That is a counterexample to unimodality in the kink, on exactly the point the
AJS editor already pressed for `alpha` (concern 3). Before it can be claimed in
print it has to survive a finer grid, because every `g(k)` here is itself a
minimum over the alpha grid and a coarse grid can manufacture roughness.

This rerun uses alpha step 0.02 (49 values, 2401 pairs) against 0.1 (9 values,
81 pairs), 25 kink points instead of 9, and reports the argmin controls at each
kink so a jump between branches is visible rather than hidden inside the
minimum. A4L is the claim under test; A1L is the control, which should stay a
clean quadratic well at the mode.

Independent of `scripts/hl_patp_core.py` by design (invariant `W2`).
"""

from __future__ import annotations

import sys
from pathlib import Path

from mpmath import mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aepd_prior_art_ceiling import AEPD, Law, kappa_and_cond, regular_floor, system  # noqa: E402

mp.dps = 25
COND_GATE = mp.mpf(10) ** 12


def best_over_alpha(law, S, step):
    """min g over the alpha grid at fixed kink; returns (g, alpha_plus, alpha_minus)."""
    floor = regular_floor(S)
    n = int(round(1 / float(step)))
    grid = [mp.mpf(i) * mp.mpf(step) for i in range(1, n)]
    best = None
    for ap in grid:
        if ap <= floor:
            continue
        for am in grid:
            if am <= floor:
                continue
            F, b = system(law, S, ap, am)
            k, cond = kappa_and_cond(F, b)
            if k is None or cond is None or cond > COND_GATE or k <= 0:
                continue
            g = 1 / (law.c2() * k)
            if best is None or g < best[0]:
                best = (g, ap, am)
    return best


def scan(tag, tau, pl, pr, S, step, half=mp.mpf("0.5"), npts=25):
    d = AEPD(tau, pl, pr)
    m1 = d.raw_moment(1)
    sd = mp.sqrt(d.raw_moment(2) - m1**2)
    g_cr = 1 / (sd**2 * d.fisher_information())
    k_mode = -m1 / sd

    print(f"\n=== {tag}  S={S}  alpha step {step}  k_mode={mp.nstr(k_mode,5)}  "
          f"g_CR={mp.nstr(g_cr,6)} ===")
    print(f"{'k - k_mode':>11s} {'g':>12s} {'a+':>6s} {'a-':>6s}")
    rows = []
    for i in range(npts):
        off = -half + 2 * half * i / (npts - 1)
        r = best_over_alpha(Law(d, m1, sd, k_mode + off), S, step)
        if r is None:
            print(f"{mp.nstr(off,4):>11s}  (no admissible pair)")
            continue
        g, ap, am = r
        rows.append((off, g, ap, am))
        print(f"{mp.nstr(off,4):>11s} {mp.nstr(g,9):>12s} "
              f"{mp.nstr(ap,3):>6s} {mp.nstr(am,3):>6s}")
        sys.stdout.flush()

    # verdict: is the value at the mode a local minimum of the sampled curve?
    at_mode = min(rows, key=lambda r: abs(r[0]))
    i = rows.index(at_mode)
    left = rows[i - 1] if i > 0 else None
    right = rows[i + 1] if i + 1 < len(rows) else None
    gmin = min(r[1] for r in rows)
    argmin = [r for r in rows if r[1] == gmin][0]
    print(f"  global min on the scan: g={mp.nstr(gmin,9)} at k-k_mode={mp.nstr(argmin[0],4)}")
    print(f"  value at the mode:      g={mp.nstr(at_mode[1],9)}")
    if left and right:
        second = (left[1] + right[1] - 2 * at_mode[1]) / (left[0] - at_mode[0]) ** 2
        print(f"  second difference at the mode: {mp.nstr(second,5)}")
        verdict = ("MODE IS A LOCAL MAXIMUM -- not unimodal"
                   if left[1] < at_mode[1] and right[1] < at_mode[1]
                   else "mode is a local minimum")
        print(f"  verdict: {verdict}")
    # count interior local minima of the sampled curve
    mins = [j for j in range(1, len(rows) - 1)
            if rows[j][1] < rows[j - 1][1] and rows[j][1] < rows[j + 1][1]]
    print(f"  interior local minima on the scan: {len(mins)} at "
          f"{[mp.nstr(rows[j][0], 3) for j in mins]}")


if __name__ == "__main__":
    fine = "0.02"
    coarse = "0.1"
    # control: should be a clean well at the mode under both grids
    scan("A1L control", 0.30, 2.0, 2.0, 2, coarse)
    scan("A1L control", 0.30, 2.0, 2.0, 2, fine)
    # the claim under test
    scan("A4L", 0.30, 0.8, 3.0, 2, coarse)
    scan("A4L", 0.30, 0.8, 3.0, 2, fine)
    scan("A4L", 0.30, 0.8, 3.0, 3, fine)
