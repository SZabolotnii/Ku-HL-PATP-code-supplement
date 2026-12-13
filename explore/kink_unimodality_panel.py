"""Tag `E5c`: does S=3 restore unimodality in `k` across the panel and the plane?

`E5b` established, on one law (A4L), that `g(k)` has two mirror-paired minima at
`S=2` with the mode sitting at a local maximum, that the pairing is forced by
`T2` rather than by numerics, and that `S=3` restores a single minimum exactly at
the mode. That was one law and two orders, so it was an observation and not a
property. This sweeps the nine-scenario panel and a slice of the
`(p_left, p_right)` plane to find out which it is.

Diagnosis per cell, not precision: the number of interior local minima of the
sampled `g(k)` curve, whether the mode is one of them, and the gap to
Cramer-Rao. The alpha grid is 0.05 (19 values); `E5b` showed the qualitative
answer already survives step 0.1, and 0.05 sits between that and the 0.02 rerun
that confirmed it quantitatively.

Independent of `scripts/hl_patp_core.py` by design (invariant `W2`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from mpmath import mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aepd_prior_art_ceiling import AEPD, Law, kappa_and_cond, regular_floor, system  # noqa: E402

mp.dps = 20
ROOT = Path(__file__).resolve().parent.parent
COND_GATE = mp.mpf(10) ** 12
ALPHA_STEP = mp.mpf("0.05")
NK, HALF = 15, mp.mpf("0.4")


def best_over_alpha(law, S):
    floor = regular_floor(S)
    n = int(round(1 / float(ALPHA_STEP)))
    grid = [mp.mpf(i) * ALPHA_STEP for i in range(1, n)]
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


def diagnose(tau, pl, pr, S):
    d = AEPD(tau, pl, pr)
    m1 = d.raw_moment(1)
    sd = mp.sqrt(d.raw_moment(2) - m1**2)
    g_cr = 1 / (sd**2 * d.fisher_information())
    k_mode = -m1 / sd

    rows = []
    for i in range(NK):
        off = -HALF + 2 * HALF * i / (NK - 1)
        r = best_over_alpha(Law(d, m1, sd, k_mode + off), S)
        if r:
            rows.append((off, r[0], r[1], r[2]))
    if len(rows) < 3:
        return None

    mins = [j for j in range(1, len(rows) - 1)
            if rows[j][1] < rows[j - 1][1] and rows[j][1] < rows[j + 1][1]]
    i_mode = min(range(len(rows)), key=lambda j: abs(rows[j][0]))
    mode_is_min = i_mode in mins
    j_best = min(range(len(rows)), key=lambda j: rows[j][1])
    gbest = rows[j_best][1]
    # mirror pairing: do the two extreme minima swap the controls?
    mirror = ""
    if len(mins) == 2:
        a1p, a1m = rows[mins[0]][2], rows[mins[0]][3]
        a2p, a2m = rows[mins[1]][2], rows[mins[1]][3]
        if (a1p < a1m) != (a2p < a2m):
            mirror = " mirror-paired"
    return dict(nmin=len(mins), mode_is_min=mode_is_min, off=rows[j_best][0],
                g=gbest, gap=float((gbest - g_cr) / g_cr * 100), mirror=mirror,
                ctrl=(rows[j_best][2], rows[j_best][3]))


def line(label, S, r):
    if r is None:
        print(f"{label:14s} {S:2d}   (no admissible pair)")
        return
    verdict = "unimodal @mode" if (r["nmin"] == 1 and r["mode_is_min"]) else (
        "unimodal, OFF mode" if r["nmin"] == 1 else f"{r['nmin']} minima{r['mirror']}")
    print(f"{label:14s} {S:2d} {r['nmin']:6d} {str(r['mode_is_min']):>9s} "
          f"{mp.nstr(r['off'],3):>8s} {mp.nstr(r['g'],7):>10s} {r['gap']:8.2f}  {verdict}")
    sys.stdout.flush()


def main():
    hdr = (f"{'cell':14s} {'S':>2s} {'#min':>6s} {'mode=min':>9s} {'argmin':>8s} "
           f"{'g':>10s} {'CRgap%':>8s}  verdict")
    cfg = json.loads((ROOT / "configs/aepd_patp_s2.json").read_text())
    print("=" * 104)
    print("E5c  unimodality of g(k) across the frozen panel")
    print("=" * 104)
    print(hdr)
    for sc in cfg["scenarios"]:
        for S in (2, 3):
            line(sc["id"], S, diagnose(sc["tau"], sc["p_left"], sc["p_right"], S))
        print()

    print("=" * 104)
    print("E5c  plane slice: tau=0.5, one heavy side (where PA1a says the map cannot reach)")
    print("=" * 104)
    print(hdr)
    for pl, pr in (("0.7", "3.0"), ("0.9", "3.0"), ("1.2", "3.0"),
                   ("0.7", "1.6"), ("0.9", "1.6"), ("0.8", "2.0")):
        for S in (2, 3):
            line(f"p={pl}/{pr}", S, diagnose(mp.mpf("0.5"), mp.mpf(pl), mp.mpf(pr), S))
        print()


if __name__ == "__main__":
    main()
