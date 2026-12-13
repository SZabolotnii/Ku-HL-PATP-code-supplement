"""E4: does the ladder buy anything a single shift parameter cannot?

Tag `E4a` / `E4b`. Direct consequence of `PA1` (`aepd_prior_art_ceiling.py`):
most of what the ladder appeared to buy at the paper's own split point was
compensation for the mean-vs-mode kink misalignment. `PA1` measured that with
an ORACLE alignment (kink placed exactly on the mode). This script replaces the
oracle with an honest competitor and puts the two upgrades head to head from the
same baseline.

Baseline    S = 2, kink k = 0            2 controls, 3 dictionary columns
Ladder step S = 3 (or 4), kink k = 0     2 controls, 5 (7) columns
Shift step  S = 2, kink k free           3 controls, 3 columns
Both        S = 3, kink k free           3 controls, 5 columns

The counts are reported because they are not equal and the comparison is not
free: the ladder step costs dictionary dimension (more moments to estimate,
worse conditioning, a larger feasible penalty via T11) and no control, while the
shift step costs one control and no dimension. Neither is obviously cheaper;
the point is to see which one moves `g` and by how much.

`E4b` then leaves the nine-scenario panel and scans the (p_left, p_right) plane
to answer the question the paper must answer in print: name the region where the
ladder wins.

Independent of `scripts/hl_patp_core.py` by design (invariant `W2`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from mpmath import mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aepd_prior_art_ceiling import (  # noqa: E402
    AEPD, Law, kappa_and_cond, regular_floor, system,
)

mp.dps = 25
ROOT = Path(__file__).resolve().parent.parent

ALPHA_GRID = [mp.mpf(k) / 10 for k in range(1, 10)]
COND_GATE = mp.mpf(10) ** 12


def best_over_alpha(law, S):
    """min g over the admissible (alpha_plus, alpha_minus) grid at fixed kink."""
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
    return best


def best_over_alpha_and_kink(d, mean, sd, S, kinks):
    best = None
    for k in kinks:
        r = best_over_alpha(Law(d, mean, sd, k), S)
        if r and (best is None or r[0] < best[0]):
            best = (r[0], r[1], r[2], k)
    return best


def law_setup(tau, pl, pr):
    d = AEPD(tau, pl, pr)
    m1 = d.raw_moment(1)
    sd = mp.sqrt(d.raw_moment(2) - m1**2)
    g_cr = 1 / (sd**2 * d.fisher_information())
    k_mode = -m1 / sd
    return d, m1, sd, g_cr, k_mode


def kink_grid(k_mode, n=9, half_width=mp.mpf("0.8")):
    lo, hi = k_mode - half_width, k_mode + half_width
    pts = [lo + (hi - lo) * i / (n - 1) for i in range(n)]
    return sorted(set(pts + [mp.mpf(0)]))


def pct(a, b):
    """improvement of b over a, in percent of a."""
    return float((a - b) / a * 100)


def e4a():
    cfg = json.loads((ROOT / "configs/aepd_patp_s2.json").read_text())
    print("=" * 108)
    print("E4a  ladder step against shift step, from the same S=2 baseline")
    print("=" * 108)
    print(f"{'id':5s} {'g_CR':>9s} {'base S2':>9s} {'S3 k=0':>9s} {'S4 k=0':>9s} "
          f"{'S2 k free':>10s} {'S3 k free':>10s} | {'ladder%':>8s} {'shift%':>8s} "
          f"{'both%':>8s} {'winner':>8s}")
    rows = []
    for sc in cfg["scenarios"]:
        d, m1, sd, g_cr, k_mode = law_setup(sc["tau"], sc["p_left"], sc["p_right"])
        ks = kink_grid(k_mode)
        base = best_over_alpha(Law(d, m1, sd, mp.mpf(0)), 2)[0]
        lad3 = best_over_alpha(Law(d, m1, sd, mp.mpf(0)), 3)[0]
        lad4 = best_over_alpha(Law(d, m1, sd, mp.mpf(0)), 4)[0]
        sh2 = best_over_alpha_and_kink(d, m1, sd, 2, ks)[0]
        both = best_over_alpha_and_kink(d, m1, sd, 3, ks)[0]
        L, Sh, B = pct(base, min(lad3, lad4)), pct(base, sh2), pct(base, both)
        win = "ladder" if L > Sh + 1e-9 else ("shift" if Sh > L + 1e-9 else "tie")
        print(f"{sc['id']:5s} {mp.nstr(g_cr,5):>9s} {mp.nstr(base,5):>9s} "
              f"{mp.nstr(lad3,5):>9s} {mp.nstr(lad4,5):>9s} {mp.nstr(sh2,5):>10s} "
              f"{mp.nstr(both,5):>10s} | {L:8.3f} {Sh:8.3f} {B:8.3f} {win:>8s}")
        sys.stdout.flush()
        rows.append((sc["id"], L, Sh))
    print()
    nl = sum(1 for _, L, S in rows if L > S + 1e-9)
    print(f"ladder wins on {nl}/{len(rows)} scenarios of the frozen panel")


def e4b():
    print()
    print("=" * 108)
    print("E4b  where does the ladder win? scan of the (p_left, p_right) plane at tau=0.5")
    print("=" * 108)
    ps = [mp.mpf(x) for x in ("0.7", "0.9", "1.2", "1.6", "2.0", "3.0")]
    print(f"{'p_left':>7s} {'p_right':>8s} {'g_CR':>9s} {'base S2':>9s} "
          f"{'ladder%':>9s} {'shift%':>9s} {'winner':>8s}")
    wins = []
    for pl in ps:
        for pr in ps:
            try:
                d, m1, sd, g_cr, k_mode = law_setup(mp.mpf("0.5"), pl, pr)
                ks = kink_grid(k_mode, n=7)
                base = best_over_alpha(Law(d, m1, sd, mp.mpf(0)), 2)[0]
                lad = best_over_alpha(Law(d, m1, sd, mp.mpf(0)), 3)[0]
                sh = best_over_alpha_and_kink(d, m1, sd, 2, ks)[0]
            except Exception as exc:  # keep the scan going, report the hole
                print(f"{float(pl):7.1f} {float(pr):8.1f}   FAILED: {type(exc).__name__}")
                continue
            L, Sh = pct(base, lad), pct(base, sh)
            win = "ladder" if L > Sh + 1e-9 else ("shift" if Sh > L + 1e-9 else "tie")
            if win == "ladder":
                wins.append((float(pl), float(pr), L, Sh))
            print(f"{float(pl):7.1f} {float(pr):8.1f} {mp.nstr(g_cr,5):>9s} "
                  f"{mp.nstr(base,5):>9s} {L:9.3f} {Sh:9.3f} {win:>8s}")
            sys.stdout.flush()
    print()
    if wins:
        print("ladder strictly wins at:")
        for pl, pr, L, Sh in wins:
            print(f"   p_left={pl:.1f} p_right={pr:.1f}  ladder {L:.3f}% vs shift {Sh:.3f}%")
    else:
        print("ladder never strictly wins on this grid")


if __name__ == "__main__":
    e4a()
    e4b()
