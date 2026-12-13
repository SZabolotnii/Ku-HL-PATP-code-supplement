"""Tag `E5`: the median as a cheap kink, against the free kink and the mode.

`E4` established that letting the kink location move is worth more than the
ladder on the strongly asymmetric cells, but paid for it with a third control in
a selector that already drifts to its boundary (`C11`). This asks whether a
plug-in statistic buys the same thing without the control.

Four kink choices, all in units of the standardized residual:

    k = 0            the mean; what the paper does now
    k = k_median     the sample median, a root-N plug-in with no tuning
    k = k_mode       the density's own kink; oracle, not available in practice
    k = k_free       optimized over a grid; the `E4` competitor, costs a control

Two things are reported that oracle `g` alone cannot see:

  * how much of the free-kink gain the median captures;
  * the MASS SPLIT each choice induces. The one-sided fractional moments
    nu^+_q, nu^-_q are estimated from the observations on their own side, so a
    kink that leaves one half-line with a small share of the sample estimates
    that block's moments badly, and that feeds the feasible penalty (`T11`).
    The median splits 50/50 by construction; the mean and the mode do not.

Structural anchor: in the Zhu & Zinde-Walsh parameterization `tau` IS the mass
to the left of the mode, so at `tau = 0.5` the median and the mode coincide
exactly and the cheap choice should be worth the full oracle. The tau=0.3/0.7
rows are where the two separate.

Independent of `scripts/hl_patp_core.py` by design (invariant `W2`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from mpmath import mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aepd_prior_art_ceiling import AEPD, Law, kappa_and_cond, regular_floor, system  # noqa: E402

mp.dps = 25
ROOT = Path(__file__).resolve().parent.parent
ALPHA_GRID = [mp.mpf(k) / 10 for k in range(1, 10)]
COND_GATE = mp.mpf(10) ** 12


def best_over_alpha(law, S):
    floor = regular_floor(S)
    best = None
    for ap in ALPHA_GRID:
        if ap <= floor:
            continue
        for am in ALPHA_GRID:
            if am <= floor:
                continue
            F, b = system(law, S, ap, am)
            k, cond = kappa_and_cond(F, b)
            if k is None or cond is None or cond > COND_GATE or k <= 0:
                continue
            g = 1 / (law.c2() * k)
            if best is None or g < best[0]:
                best = (g, ap, am)
    return best[0] if best else None


def median_of(d):
    """Solve F(x) = 1/2 by bisection on the exact density."""
    cdf = lambda x: mp.quad(d.pdf, [-mp.inf, x])
    lo, hi = mp.mpf(-50), mp.mpf(50)
    for _ in range(120):
        mid = (lo + hi) / 2
        if cdf(mid) < mp.mpf("0.5"):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def mass_right(d, x_split):
    return mp.quad(d.pdf, [x_split, mp.inf])


def main():
    cfg = json.loads((ROOT / "configs/aepd_patp_s2.json").read_text())
    print("=" * 112)
    print("E5  the median as a cheap kink")
    print("=" * 112)
    print(f"{'id':5s} {'tau':>5s} {'g_CR':>9s} | {'k=0':>9s} {'k=med':>9s} "
          f"{'k=mode':>9s} {'k=free':>9s} | {'med/free':>9s} | "
          f"{'mass R @0':>10s} {'@med':>7s} {'@mode':>7s}")

    for sc in cfg["scenarios"]:
        d = AEPD(sc["tau"], sc["p_left"], sc["p_right"])
        m1 = d.raw_moment(1)
        sd = mp.sqrt(d.raw_moment(2) - m1**2)
        g_cr = 1 / (sd**2 * d.fisher_information())

        med = median_of(d)
        k_mean = mp.mpf(0)
        k_med = (med - m1) / sd
        k_mode = (mp.mpf(0) - m1) / sd

        grid = [k_mode + mp.mpf(i - 6) * mp.mpf("0.15") for i in range(13)] + [mp.mpf(0), k_med]
        g0 = best_over_alpha(Law(d, m1, sd, k_mean), 2)
        gm = best_over_alpha(Law(d, m1, sd, k_med), 2)
        gd = best_over_alpha(Law(d, m1, sd, k_mode), 2)
        gf = min(x for x in (best_over_alpha(Law(d, m1, sd, k), 2) for k in grid) if x)

        capture = float((g0 - gm) / (g0 - gf) * 100) if g0 > gf else float("nan")
        print(f"{sc['id']:5s} {sc['tau']:5.2f} {mp.nstr(g_cr,5):>9s} | "
              f"{mp.nstr(g0,5):>9s} {mp.nstr(gm,5):>9s} {mp.nstr(gd,5):>9s} "
              f"{mp.nstr(gf,5):>9s} | {capture:8.1f}% | "
              f"{float(mass_right(d, m1)):10.3f} {float(mass_right(d, med)):7.3f} "
              f"{float(mass_right(d, 0)):7.3f}")
        sys.stdout.flush()

    print()
    print("mass R = P(residual falls on the positive half-line) under each kink.")
    print("It is the share of the sample available to estimate the nu^+ block.")


if __name__ == "__main__":
    main()
