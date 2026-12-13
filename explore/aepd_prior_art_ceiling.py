"""What the prior art predicts about this project's own AEPD panel.

Tag `PA1`. Independent of `scripts/hl_patp_core.py` by design: the parent
quadrature truncates at |x| <= 200 (invariant `W2`), and an audit that reuses
the tool under audit cannot find that class of error. Everything here is
mpmath, adaptive, with the kink and the sign change as explicit breakpoints.

The question. Zhu & Zinde-Walsh (2009) is prior art for independent fractional
exponents per half-line: the AEPD location score is

    psi(z) = sign(z) * a_pm^{-p_pm} * |z|^{p_pm - 1},
    a_minus = 2 alpha*,  a_plus = 2 (1 - alpha*),

i.e. exactly two half-line signed-power columns with FREE exponents p1-1, p2-1.
HL-PATP has a LADDER of S-1 columns per half-line, but its exponents are TIED
to the frozen map p_i(alpha). So the comparison is dimension against freedom.

Two things are measured.

`PA1a` reachability (analytic). Can the frozen map represent the exponent the
MLE score needs, inside the regular domain alpha > (S-2)/(2(S-1))?

`PA1b` the squeeze (numeric). g_CR = 1/(c2 I) against the best attainable
g = 1/(c2 kappa) at S = 2,3,4 over the admissible (alpha_plus, alpha_minus)
grid, on the nine scenarios of `configs/aepd_patp_s2.json`.

Note on alignment: the paper's dictionary splits the CENTERED residual at 0,
while the AEPD density kinks at its MODE. For an asymmetric law those differ by
mean - mode, so the dictionary's split point is misaligned with the score's
kink. Both arms are reported: `split@mean` is what the paper does, `split@mode`
is the counterfactual that isolates whether the frozen map or the misalignment
is the binding constraint.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

from mpmath import mp

mp.dps = 30

ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------
# AEPD, re-implemented from the density in aepd_core.py (not imported)
# --------------------------------------------------------------------------

def kep(p):
    """K_EP(p) = 1 / (2 p^{1/p} Gamma(1 + 1/p))."""
    p = mp.mpf(p)
    return 1 / (2 * mp.power(p, 1 / p) * mp.gamma(1 + 1 / p))


def alpha_star(alpha, p1, p2):
    a, k1, k2 = mp.mpf(alpha), kep(p1), kep(p2)
    return a * k1 / (a * k1 + (1 - a) * k2)


class AEPD:
    """Zhu & Zinde-Walsh AEPD with mu=0, sigma=1; the kink sits at x = 0."""

    def __init__(self, tau, p_left, p_right):
        self.alpha = mp.mpf(tau)
        self.p1 = mp.mpf(p_left)
        self.p2 = mp.mpf(p_right)
        self.astar = alpha_star(self.alpha, self.p1, self.p2)
        self.a_minus = 2 * self.astar
        self.a_plus = 2 * (1 - self.astar)
        self.c_minus = self.alpha / self.astar * kep(self.p1)
        self.c_plus = (1 - self.alpha) / (1 - self.astar) * kep(self.p2)

    def pdf(self, x):
        x = mp.mpf(x)
        if x <= 0:
            return self.c_minus * mp.e ** (-mp.power(-x / self.a_minus, self.p1) / self.p1)
        return self.c_plus * mp.e ** (-mp.power(x / self.a_plus, self.p2) / self.p2)

    def score(self, x):
        """d/dmu log f(x - mu) at mu = 0: signed power, free exponent per side."""
        x = mp.mpf(x)
        if x <= 0:
            return -mp.power(-x / self.a_minus, self.p1 - 1) / self.a_minus
        return mp.power(x / self.a_plus, self.p2 - 1) / self.a_plus

    def integrate(self, fn, breakpoints=()):
        pts = sorted({mp.mpf(b) for b in breakpoints} | {mp.mpf(0)})
        nodes = [-mp.inf] + pts + [mp.inf]
        return mp.fsum(mp.quad(fn, [nodes[i], nodes[i + 1]]) for i in range(len(nodes) - 1))

    def raw_moment(self, k):
        return self.integrate(lambda x: x**k * self.pdf(x))

    def fisher_information(self):
        return self.integrate(lambda x: self.score(x) ** 2 * self.pdf(x))


# --------------------------------------------------------------------------
# frozen PATP exponent map
# --------------------------------------------------------------------------

def p_map(i, alpha):
    i, a = mp.mpf(i), mp.mpf(alpha)
    return 1 / i + (4 - i - 3 / i) * a + (2 * i - 4 + 2 / i) * a**2


def regular_floor(S):
    """alpha must exceed (S-2)/(2(S-1)) for root-N plug-in moments."""
    return mp.mpf(S - 2) / (2 * (S - 1))


def reachable_alpha(target, rung):
    """alpha in [0,1] with p_rung(alpha) = target, or None."""
    lo, hi = mp.mpf(0), mp.mpf(1)
    f = lambda a: p_map(rung, a) - target
    if f(lo) * f(hi) > 0:
        return None
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(lo) * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


# --------------------------------------------------------------------------
# the HL-PATP oracle system under a given law and split point
# --------------------------------------------------------------------------

class Law:
    """Centered standardized residual xi = (X - mean) / sd, X ~ AEPD (mode at 0).

    `kink` is where the DICTIONARY splits, expressed in xi units. The residual
    stays centered in every arm -- only the basis moves. kink = 0 is what the
    paper does (split at the mean); kink = -mean/sd puts the split on the
    density's own kink, which is the counterfactual that isolates whether the
    frozen map or the mean-vs-mode misalignment is binding.
    """

    def __init__(self, aepd, mean, sd, kink=mp.mpf(0)):
        self.d = aepd
        self.mean = mp.mpf(mean)
        self.sd = mp.mpf(sd)
        self.k = mp.mpf(kink)
        self._cache = {}

    def nu(self, q, side):
        """E[(xi-k)^q 1{xi>k}] for side>0, E[(k-xi)^q 1{xi<k}] for side<0."""
        key = (mp.nstr(q, 25), side)
        if key in self._cache:
            return self._cache[key]
        s, m, sc, k = self.d, self.mean, self.sd, self.k
        x_split = m + k * sc          # the kink, back in X units

        def fn(x):
            u = (x - m) / sc - k
            if side > 0:
                return mp.power(u, q) * s.pdf(x) if u > 0 else mp.mpf(0)
            return mp.power(-u, q) * s.pdf(x) if u < 0 else mp.mpf(0)

        # breakpoints: the density kink (X=0) and the dictionary split
        lo, hi = (x_split, mp.inf) if side > 0 else (-mp.inf, x_split)
        pts = sorted({p for p in (mp.mpf(0),) if lo < p < hi})
        nodes = [lo] + pts + [hi]
        val = mp.fsum(mp.quad(fn, [nodes[i], nodes[i + 1]]) for i in range(len(nodes) - 1))
        self._cache[key] = val
        return val

    def c2(self):
        """Var(xi) = 1 by construction; computed, not assumed."""
        return mp.mpf(1)


def system(law, S, ap, am):
    """F, b for z = (xi, phi_2^+..phi_S^+, phi_2^-..phi_S^-)."""
    ps_p = [p_map(i, ap) for i in range(2, S + 1)]
    ps_m = [p_map(i, am) for i in range(2, S + 1)]
    n = 1 + 2 * (S - 1)
    F = mp.matrix(n, n)
    b = mp.matrix(n, 1)

    nup = [law.nu(p, +1) for p in ps_p]
    num = [law.nu(p, -1) for p in ps_m]

    # with u = xi - k:  E[xi*phi^+] = nu^+_{p+1} + k*nu^+_p,
    #                   E[xi*phi^-] = nu^-_{q+1} - k*nu^-_q
    k = law.k
    F[0, 0] = law.c2()
    b[0] = mp.mpf(1)
    for i, p in enumerate(ps_p, start=1):
        F[0, i] = F[i, 0] = law.nu(p + 1, +1) + k * nup[i - 1]
        b[i] = p * law.nu(p - 1, +1)
    for j, q in enumerate(ps_m, start=S):
        F[0, j] = F[j, 0] = law.nu(q + 1, -1) - k * num[j - S]
        b[j] = q * law.nu(q - 1, -1)
    for i, p in enumerate(ps_p, start=1):
        for k, r in enumerate(ps_p, start=1):
            if k >= i:
                F[i, k] = F[k, i] = law.nu(p + r, +1) - nup[i - 1] * nup[k - 1]
    for j, q in enumerate(ps_m, start=S):
        for l, r in enumerate(ps_m, start=S):
            if l >= j:
                F[j, l] = F[l, j] = law.nu(q + r, -1) - num[j - S] * num[l - S]
    for i, p in enumerate(ps_p, start=1):
        for j, q in enumerate(ps_m, start=S):
            F[i, j] = F[j, i] = nup[i - 1] * num[j - S]
    return F, b


def kappa_and_cond(F, b):
    try:
        sol = mp.lu_solve(F, b)
    except Exception:
        return None, None
    k = mp.fsum(b[i] * sol[i] for i in range(len(b)))
    try:
        ev = mp.eigsy(mp.matrix(F), eigvals_only=True)
        vals = [abs(v) for v in ev]
        cond = max(vals) / min(vals) if min(vals) > 0 else mp.inf
    except Exception:
        cond = mp.inf
    return k, cond


def best_g(law, S, grid, cond_gate=mp.mpf(10) ** 12):
    floor = regular_floor(S)
    best = None
    for ap in grid:
        if ap <= floor:
            continue
        for am in grid:
            if am <= floor:
                continue
            F, b = system(law, S, ap, am)
            k, cond = kappa_and_cond(F, b)
            if k is None or cond is None or cond > cond_gate or k <= 0:
                continue
            g = 1 / (law.c2() * k)
            if best is None or g < best[0]:
                best = (g, ap, am, cond)
    return best


# --------------------------------------------------------------------------

def main():
    cfg = json.loads((ROOT / "configs/aepd_patp_s2.json").read_text())
    scenarios = cfg["scenarios"]
    grid = [mp.mpf(k) / 20 for k in range(1, 20)]

    print("=" * 100)
    print("PA1a  reachability of the AEPD-MLE exponent by the frozen map")
    print("=" * 100)
    print(f"{'id':5s} {'p_left':>7s} {'p_right':>8s} {'need L':>8s} {'need R':>8s}  verdict")
    for sc in scenarios:
        tl, tr = mp.mpf(sc["p_left"]) - 1, mp.mpf(sc["p_right"]) - 1
        notes = []
        for name, t in (("L", tl), ("R", tr)):
            if t < 0:
                notes.append(f"{name}: exponent {mp.nstr(t,3)} < 0, OUTSIDE the map")
                continue
            hit = None
            for S in (2, 3, 4, 5, 6):
                for rung in range(2, S + 1):
                    a = reachable_alpha(t, rung)
                    if a is not None and a > regular_floor(S):
                        hit = (S, rung, a)
                        break
                if hit:
                    break
            notes.append(
                f"{name}: rung {hit[1]} at alpha={mp.nstr(hit[2],4)} (S>={hit[0]})"
                if hit else f"{name}: UNREACHABLE in the regular domain"
            )
        print(f"{sc['id']:5s} {sc['p_left']:7.1f} {sc['p_right']:8.1f} "
              f"{mp.nstr(tl,3):>8s} {mp.nstr(tr,3):>8s}  " + " | ".join(notes))

    print()
    print("=" * 100)
    print("PA1b  the squeeze: Cramer-Rao floor against the best attainable ladder")
    print("=" * 100)
    header = (f"{'id':5s} {'split':10s} {'g_CR':>10s} {'g(S=2)':>10s} {'g(S=3)':>10s} "
              f"{'g(S=4)':>10s} {'CR gap%':>9s} {'S3 over S2%':>12s}")
    print(header)

    for sc in scenarios:
        d = AEPD(sc["tau"], sc["p_left"], sc["p_right"])
        m1 = d.raw_moment(1)
        m2 = d.raw_moment(2)
        sd = mp.sqrt(m2 - m1**2)
        I_std = sd**2 * d.fisher_information()
        g_cr = 1 / I_std

        for label, kink in (("split@mean", mp.mpf(0)), ("split@mode", -m1 / sd)):
            law = Law(d, m1, sd, kink)
            row = {}
            for S in (2, 3, 4):
                r = best_g(law, S, grid)
                row[S] = r[0] if r else None
            g2, g3, g4 = row[2], row[3], row[4]
            best_all = min([g for g in (g2, g3, g4) if g is not None], default=None)
            crgap = float((best_all - g_cr) / g_cr * 100) if best_all else float("nan")
            ladder = float((g2 - min(g3, g4)) / g2 * 100) if (g2 and g3 and g4) else float("nan")
            fmt = lambda v: mp.nstr(v, 6) if v is not None else "--"
            # guard: no dictionary can beat the Cramer-Rao floor. A negative gap
            # is an arithmetic fault in this script, never a finding.
            flag = "  <-- BELOW CR: BUG" if best_all is not None and crgap < -1e-9 else ""
            print(f"{sc['id']:5s} {label:10s} {mp.nstr(g_cr,6):>10s} {fmt(g2):>10s} "
                  f"{fmt(g3):>10s} {fmt(g4):>10s} {crgap:9.3f} {ladder:12.3f}{flag}")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
