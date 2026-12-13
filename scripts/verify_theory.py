#!/usr/bin/env python3
"""Symbolic and numerical verification of the HL-PATP theorem programme.

Every check here corresponds to a verification tag printed next to a
statement of the manuscript (Sections 3-6; the tag map is in its Appendix B).
A statement is listed as proved in the manuscript only once its check here
passes.

Levels are kept apart deliberately.  Symbolic checks (sympy) establish exact
identities in the frozen exponent map.  Numerical checks (quadrature) establish
population identities for concrete laws.  Neither is an asymptotic-statistical
proof; the Monte Carlo check at the end is evidence, not a theorem.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from hl_patp_core import (  # noqa: E402
    Component,
    NoiseLaw,
    OneSidedMoments,
    build_system,
    classical_pmm_system,
    condition_number,
    evaluate_components,
    exponent,
    full_line_system,
    patp_system,
    reference_laws,
    regular_alpha_floor,
    standardized_aepd,
    two_sided_components,
    two_sided_system,
    variance_factor,
)

TOL = 1e-7


@dataclass(frozen=True)
class Check:
    name: str
    tag: str
    passed: bool
    detail: str


# --------------------------------------------------------------------------
# Shared linear algebra
# --------------------------------------------------------------------------

def kappa(system) -> float:
    """``b' F^{-1} b`` with no regularisation."""
    return float(system.b @ np.linalg.solve(system.F, system.b))


def schur_increment(F: np.ndarray, b: np.ndarray, keep: int) -> tuple[float, float]:
    """Split ``(F, b)`` after ``keep`` columns and return ``(kappa_old, delta)``."""
    F11, F12 = F[:keep, :keep], F[:keep, keep:]
    F22 = F[keep:, keep:]
    b1, b2 = b[:keep], b[keep:]
    solved = np.linalg.solve(F11, F12)
    schur = F22 - F12.T @ solved
    tilde = b2 - solved.T @ b1
    kappa_old = float(b1 @ np.linalg.solve(F11, b1))
    delta = float(tilde @ np.linalg.solve(schur, tilde))
    return kappa_old, delta


def laws_for_testing() -> dict[str, NoiseLaw]:
    laws = dict(reference_laws())
    laws["aepd_A2L"] = standardized_aepd(0.50, 1.2, 3.0, name="aepd_A2L")
    laws["aepd_A3L"] = standardized_aepd(0.30, 1.2, 3.0, name="aepd_A3L")
    laws["aepd_A1L"] = standardized_aepd(0.30, 2.0, 2.0, name="aepd_A1L")
    return laws


def reflect(law: NoiseLaw) -> NoiseLaw:
    return NoiseLaw(
        name=f"{law.name}_reflected",
        pdf=lambda x: law.pdf(-np.asarray(x, dtype=float)),
        support_low=-law.support_high,
        support_high=-law.support_low,
        symmetric=law.symmetric,
    )


def rescale(law: NoiseLaw, s: float) -> NoiseLaw:
    """Law of ``s * xi``; note this leaves the unit-variance normalisation."""
    return NoiseLaw(
        name=f"{law.name}_scaled{s:g}",
        pdf=lambda x: law.pdf(np.asarray(x, dtype=float) / s) / s,
        support_low=law.support_low * s,
        support_high=law.support_high * s,
        symmetric=law.symmetric,
    )


# --------------------------------------------------------------------------
# Symbolic layer: the frozen exponent map
# --------------------------------------------------------------------------

def symbolic_checks() -> list[Check]:
    checks: list[Check] = []
    a, i, j = sp.symbols("alpha i j", positive=True)

    def p(idx):
        return sp.Rational(1, 1) / idx + (4 - idx - 3 / idx) * a + (2 * idx - 4 + 2 / idx) * a**2

    # --- P1: anchors -----------------------------------------------------
    anchors_ok = all(
        sp.simplify(p(i).subs(a, value) - target) == 0
        for value, target in ((0, 1 / i), (sp.Rational(1, 2), 1), (1, i))
    )
    checks.append(
        Check("exponent anchors p_i(0)=1/i, p_i(1/2)=1, p_i(1)=i", "P1", anchors_ok, "symbolic in i")
    )

    # --- P2: regular-domain threshold ------------------------------------
    roots = sp.solve(sp.Eq(p(i), sp.Rational(1, 2)), a)
    expected = {sp.simplify((i - 2) / (2 * (i - 1))), sp.simplify(-1 / (2 * (i - 1)))}
    got = {sp.simplify(r) for r in roots}
    threshold_ok = got == expected
    checks.append(
        Check(
            "p_i(alpha)=1/2 has roots (i-2)/(2(i-1)) and -1/(2(i-1))",
            "P2",
            threshold_ok,
            f"roots={[sp.simplify(r) for r in roots]}",
        )
    )

    # leading coefficient positive => p_i > 1/2 exactly above the larger root
    lead = sp.simplify(sp.expand(p(i)).coeff(a, 2))
    lead_ok = sp.simplify(lead - 2 * (i - 1) ** 2 / i) == 0
    checks.append(
        Check("leading coefficient of p_i equals 2(i-1)^2/i > 0 for i>=2", "P2b", lead_ok, str(lead))
    )

    # threshold strictly increasing in i
    t = (i - 2) / (2 * (i - 1))
    increasing = sp.simplify(sp.diff(t, i)) == sp.simplify(1 / (2 * (i - 1) ** 2))
    checks.append(
        Check("threshold (i-2)/(2(i-1)) strictly increases in i", "P3", bool(increasing), "d/di = 1/(2(i-1)^2)")
    )

    # --- P4: p_i(alpha) = 1 only at alpha = 1/2 on [0,1] ------------------
    unit_roots = sp.solve(sp.Eq(p(i), 1), a)
    unit_expected = {sp.Rational(1, 2), sp.simplify(-1 / (i - 1))}
    unit_ok = {sp.simplify(r) for r in unit_roots} == unit_expected
    checks.append(
        Check(
            "p_i(alpha)=1 only at alpha=1/2 on [0,1] (other root -1/(i-1) < 0)",
            "P4",
            unit_ok,
            f"roots={[sp.simplify(r) for r in unit_roots]}",
        )
    )

    # --- P5: exponent separation -----------------------------------------
    diff = sp.simplify(p(i) - p(j))
    collision = sp.solve(sp.Eq(diff, 0), a)
    collision_simplified = {sp.simplify(sp.factor(r)) for r in collision}
    sep_expected = {sp.Rational(1, 2), sp.simplify(-1 / (i * j - 1))}
    sep_ok = collision_simplified == sep_expected
    checks.append(
        Check(
            "p_i=p_j (i!=j) only at alpha=1/2 on [0,1] (other root -1/(ij-1) < 0)",
            "P5",
            sep_ok,
            f"roots={sorted(map(str, collision_simplified))}",
        )
    )

    # --- P6: closed-form floor agrees with the numerical root finder ------
    gaps = {
        order: abs(regular_alpha_floor(order) - (order - 2) / (2.0 * (order - 1)))
        for order in range(2, 13)
    }
    checks.append(
        Check(
            "regular_alpha_floor(S) equals (S-2)/(2(S-1))",
            "P6",
            max(gaps.values()) < 1e-12,
            f"max_gap={max(gaps.values()):.3e}",
        )
    )
    return checks


# --------------------------------------------------------------------------
# T1  exact nesting of PATP inside HL-PATP on the diagonal
# --------------------------------------------------------------------------

def nesting_matrix(order: int) -> np.ndarray:
    """``L`` with ``z_PATP = L z_HL`` on the diagonal."""
    rows = order
    cols = 2 * order - 1
    L = np.zeros((rows, cols))
    L[0, 0] = 1.0
    for r in range(1, order):
        L[r, r] = 1.0
        L[r, order - 1 + r] = 1.0
    return L


def check_t1() -> list[Check]:
    checks: list[Check] = []
    laws = laws_for_testing()
    worst_F = worst_b = 0.0
    worst_gap = np.inf
    for law in laws.values():
        moments = OneSidedMoments(law)
        for order in (2, 3, 4):
            for alpha in (0.05, 0.3, 0.7, 1.0):
                if alpha <= (order - 2) / (2.0 * (order - 1)):
                    continue
                hl = two_sided_system(moments, alpha, alpha, order=order)
                patp = patp_system(moments, alpha, order=order)
                L = nesting_matrix(order)
                worst_F = max(worst_F, float(np.max(np.abs(L @ hl.F @ L.T - patp.F))))
                worst_b = max(worst_b, float(np.max(np.abs(L @ hl.b - patp.b))))
                worst_gap = min(worst_gap, kappa(hl) - kappa(patp))
    checks.append(
        Check("L F_HL L' = F_PATP and L b_HL = b_PATP on the diagonal", "T1a",
              max(worst_F, worst_b) < TOL, f"max_gap={max(worst_F, worst_b):.3e}")
    )
    checks.append(
        Check("kappa_HL(a,a) >= kappa_PATP(a) (information nesting)", "T1b",
              worst_gap > -TOL, f"min_increment={worst_gap:.3e}")
    )

    # pointwise basis identity phi_i^+ + phi_i^- = sign(xi)|xi|^p - sigma_p
    moments = OneSidedMoments(laws["aepd_A2L"])
    xi = np.linspace(-4.0, 4.0, 401)
    alpha, order = 0.7, 3
    comps = two_sided_components(alpha, alpha, order)
    from hl_patp_core import component_mean, evaluate_components

    means = [component_mean(moments, c) for c in comps]
    Z = evaluate_components(xi, comps, means)
    worst = 0.0
    for idx in range(1, order):
        p = exponent(idx + 1, alpha)
        target = np.sign(xi) * np.abs(xi) ** p - moments.sigma(p)
        worst = max(worst, float(np.max(np.abs(Z[idx] + Z[order - 1 + idx] - target))))
    checks.append(
        Check("phi_i^+ + phi_i^- = sign(xi)|xi|^{p_i} - sigma_{p_i} pointwise", "T1c",
              worst < TOL, f"max_gap={worst:.3e}")
    )
    return checks


# --------------------------------------------------------------------------
# T2  reflection equivariance
# --------------------------------------------------------------------------

def swap_matrix(order: int) -> np.ndarray:
    n = 2 * order - 1
    P = np.zeros((n, n))
    P[0, 0] = 1.0
    half = order - 1
    for k in range(half):
        P[1 + k, 1 + half + k] = 1.0
        P[1 + half + k, 1 + k] = 1.0
    return P


def check_t2() -> list[Check]:
    laws = laws_for_testing()
    worst_F = worst_b = worst_g = 0.0
    for name in ("aepd_A2L", "aepd_A3L", "aepd_A1L", "laplace"):
        law = laws[name]
        moments = OneSidedMoments(law)
        moments_star = OneSidedMoments(reflect(law))
        for order in (2, 3):
            floor = (order - 2) / (2.0 * (order - 1))
            for ap, am in ((0.3, 0.8), (0.9, 0.35), (0.6, 0.6)):
                if min(ap, am) <= floor:
                    continue
                P = swap_matrix(order)
                star = two_sided_system(moments_star, ap, am, order=order)
                base = two_sided_system(moments, am, ap, order=order)
                worst_F = max(worst_F, float(np.max(np.abs(star.F - P @ base.F @ P.T))))
                worst_b = max(worst_b, float(np.max(np.abs(star.b - P @ base.b))))
                worst_g = max(
                    worst_g,
                    abs(variance_factor(star) - variance_factor(base)),
                )
    return [
        Check("F_{-xi}(a+,a-) = P F_xi(a-,a+) P' and b_{-xi} = P b_xi", "T2a",
              max(worst_F, worst_b) < TOL, f"max_gap={max(worst_F, worst_b):.3e}"),
        Check("g_{-xi}(a+,a-) = g_xi(a-,a+)", "T2b", worst_g < TOL, f"max_gap={worst_g:.3e}"),
    ]


# --------------------------------------------------------------------------
# T3  Schur decomposition of the information
# --------------------------------------------------------------------------

def check_t3() -> list[Check]:
    laws = laws_for_testing()
    worst = 0.0
    worst_negative = np.inf
    for law in laws.values():
        moments = OneSidedMoments(law)
        for order in (2, 3):
            floor = (order - 2) / (2.0 * (order - 1))
            for ap, am in ((0.3, 0.8), (0.7, 0.7), (0.95, 0.4)):
                if min(ap, am) <= floor:
                    continue
                system = two_sided_system(moments, ap, am, order=order)
                total = kappa(system)
                for keep in range(1, system.dimension):
                    old, delta = schur_increment(system.F, system.b, keep)
                    worst = max(worst, abs(total - old - delta))
                    worst_negative = min(worst_negative, delta)
    return [
        Check("kappa_full = kappa_old + b~' S^{-1} b~ for every split", "T3a",
              worst < 1e-6, f"max_gap={worst:.3e}"),
        Check("Schur increment is nonnegative", "T3b",
              worst_negative > -1e-10, f"min_increment={worst_negative:.3e}"),
    ]


# --------------------------------------------------------------------------
# T4  symmetric neutrality, general S
# --------------------------------------------------------------------------

def check_t4() -> list[Check]:
    laws = laws_for_testing()
    worst_g = 0.0
    worst_bd = 0.0
    worst_fds = 0.0
    for name in ("normal", "laplace", "student_t6"):
        moments = OneSidedMoments(laws[name])
        for order in (2, 3, 4, 5):
            floor = (order - 2) / (2.0 * (order - 1))
            for alpha in (0.45, 0.62, 0.8, 1.0):
                if alpha <= floor:
                    continue
                hl = two_sided_system(moments, alpha, alpha, order=order)
                patp = patp_system(moments, alpha, order=order)
                worst_g = max(worst_g, abs(kappa(hl) - kappa(patp)))
                # sum/difference reparametrisation
                T = np.zeros((hl.dimension, hl.dimension))
                T[0, 0] = 1.0
                half = order - 1
                for k in range(half):
                    T[1 + k, 1 + k] = 1.0
                    T[1 + k, 1 + half + k] = 1.0
                    T[1 + half + k, 1 + k] = 1.0
                    T[1 + half + k, 1 + half + k] = -1.0
                Fd = T @ hl.F @ T.T
                bd = T @ hl.b
                worst_bd = max(worst_bd, float(np.max(np.abs(bd[order:]))))
                worst_fds = max(worst_fds, float(np.max(np.abs(Fd[order:, :order]))))
    return [
        Check("symmetric law + diagonal controls: kappa_HL = kappa_PATP for S=2..5", "T4a",
              worst_g < 1e-6, f"max_gap={worst_g:.3e}"),
        Check("difference block has zero sensitivity (b_d = 0)", "T4b",
              worst_bd < TOL, f"max|b_d|={worst_bd:.3e}"),
        Check("difference block is F-orthogonal to the sum block (F_ds = 0)", "T4c",
              worst_fds < TOL, f"max|F_ds|={worst_fds:.3e}"),
    ]


# --------------------------------------------------------------------------
# T5/T6  midpoint degeneracy
# --------------------------------------------------------------------------

def check_t5_t6() -> list[Check]:
    checks: list[Check] = []
    moments = OneSidedMoments(laws_for_testing()["aepd_A2L"])
    ranks = {}
    for order in range(2, 8):
        raw = two_sided_system(moments, 0.5, 0.5, order=order, band=0.0)
        ranks[order] = int(np.linalg.matrix_rank(raw.F, tol=1e-9))
    checks.append(
        Check("double midpoint: rank F = 2 for every S=2..7 (not 2S-2)", "T5a",
              set(ranks.values()) == {2}, f"ranks={ranks}")
    )

    # xi = phi^+ + phi^- at the midpoint
    from hl_patp_core import component_mean, evaluate_components

    xi = np.linspace(-4.0, 4.0, 401)
    comps = two_sided_components(0.5, 0.5, 4)
    means = [component_mean(moments, c) for c in comps]
    Z = evaluate_components(xi, comps, means)
    gap = float(np.max(np.abs(Z[0] - (Z[1] + Z[4]))))
    checks.append(
        Check("midpoint identity xi = phi^+ + phi^- (uses E xi = 0)", "T5b", gap < TOL, f"max_gap={gap:.3e}")
    )

    # one-sided midpoint: generic rank S+1
    one_sided = {}
    for order in range(2, 7):
        floor = (order - 2) / (2.0 * (order - 1))
        alpha_minus = max(0.75, floor + 0.1)
        raw = two_sided_system(moments, 0.5, alpha_minus, order=order, band=0.0)
        one_sided[order] = int(np.linalg.matrix_rank(raw.F, tol=1e-9))
    checks.append(
        Check("one-sided midpoint (a+=1/2): rank F = S+1", "T6",
              all(rank == order + 1 for order, rank in one_sided.items()),
              f"ranks={one_sided}")
    )

    # canonical reduced midpoint system has b = (P(xi>0), P(xi<0))
    reduced = two_sided_system(moments, 0.5, 0.5, order=5)
    mass_plus = moments.positive_mass()
    gap_b = max(abs(reduced.b[0] - mass_plus), abs(reduced.b[1] - (1.0 - mass_plus)))
    checks.append(
        Check("midpoint sensitivity vector equals the half-line probabilities", "T6b",
              gap_b < 1e-6 and reduced.dimension == 2, f"b={reduced.b}, P(xi>0)={mass_plus:.6f}")
    )
    return checks


# --------------------------------------------------------------------------
# T7  Gaussian neutrality via Stein
# --------------------------------------------------------------------------

def covariance_with_xi(moments, system) -> np.ndarray:
    """``E[xi z_j]`` for every column; basis-free, so it also covers the
    canonical midpoint reduction where ``xi`` is not itself a column."""
    from hl_patp_core import _raw_cross_moment

    anchor = Component("linear", 1.0, 0, "xi")
    return np.array(
        [_raw_cross_moment(moments, anchor, component) for component in system.components]
    )


def check_t7() -> list[Check]:
    moments = OneSidedMoments(laws_for_testing()["normal"])
    worst_stein = 0.0
    worst_score = 0.0
    worst_g = 0.0
    for order in (2, 3, 4):
        floor = (order - 2) / (2.0 * (order - 1))
        for ap, am in ((0.3, 0.9), (0.55, 0.55), (1.0, 0.42), (0.5, 0.5)):
            if min(ap, am) <= floor:
                continue
            system = two_sided_system(moments, ap, am, order=order)
            stein = covariance_with_xi(moments, system) / system.c2
            worst_stein = max(worst_stein, float(np.max(np.abs(system.b - stein))))
            # optimal weights reproduce the linear score: h = v / c2 with v'z = xi
            h = np.linalg.solve(system.F, system.b)
            v = np.linalg.solve(system.F, covariance_with_xi(moments, system))
            worst_score = max(worst_score, float(np.max(np.abs(h - v / system.c2))))
            worst_g = max(worst_g, abs(variance_factor(system) - 1.0))
    return [
        Check("Gaussian: b = E[xi z]/c_2 (Stein identity, any controls, any basis)", "T7a",
              worst_stein < 1e-6, f"max_gap={worst_stein:.3e}"),
        Check("Gaussian: optimal score collapses to the linear score h = v/c_2", "T7b",
              worst_score < 1e-6, f"max_gap={worst_score:.3e}"),
        Check("Gaussian: g = 1 at every admissible control pair", "T7c",
              worst_g < 1e-6, f"max_gap={worst_g:.3e}"),
    ]


# --------------------------------------------------------------------------
# T8  scale invariance
# --------------------------------------------------------------------------

def check_t8() -> list[Check]:
    laws = laws_for_testing()
    worst = 0.0
    for name in ("aepd_A2L", "laplace"):
        base = OneSidedMoments(laws[name])
        for s in (0.5, 2.0, 7.0):
            scaled = OneSidedMoments(rescale(laws[name], s))
            for order in (2, 3):
                floor = (order - 2) / (2.0 * (order - 1))
                for ap, am in ((0.4, 0.85), (0.7, 0.7)):
                    if min(ap, am) <= floor:
                        continue
                    g_base = variance_factor(two_sided_system(base, ap, am, order=order))
                    g_scaled = variance_factor(two_sided_system(scaled, ap, am, order=order))
                    worst = max(worst, abs(g_base - g_scaled))
    return [Check("g is invariant under xi -> s xi, s > 0", "T8", worst < 1e-6, f"max_gap={worst:.3e}")]


# --------------------------------------------------------------------------
# CF-1  closed form for the minimal system
# --------------------------------------------------------------------------

def kappa_two_closed_form(moments, alpha_plus: float, alpha_minus: float) -> dict:
    """Closed-form ``kappa_2`` through one-sided moments (manuscript Theorem CF-1)."""
    p_plus = exponent(2, alpha_plus)
    p_minus = exponent(2, alpha_minus)
    c2 = moments.c2()

    u = moments.nu(1.0 + p_plus, +1)          # Cov(xi, phi^+)
    w = moments.nu(1.0 + p_minus, -1)         # Cov(xi, phi^-)
    m_plus = moments.nu(p_plus, +1)
    m_minus = moments.nu(p_minus, -1)
    var_plus = moments.nu(2.0 * p_plus, +1) - m_plus**2
    var_minus = moments.nu(2.0 * p_minus, -1) - m_minus**2
    beta_plus = p_plus * moments.nu(p_plus - 1.0, +1)
    beta_minus = p_minus * moments.nu(p_minus - 1.0, -1)

    s11 = var_plus - u * u / c2
    s22 = var_minus - w * w / c2
    s12 = m_plus * m_minus - u * w / c2
    det = s11 * s22 - s12 * s12
    t_plus = beta_plus - u / c2
    t_minus = beta_minus - w / c2
    increment = (s22 * t_plus**2 - 2.0 * s12 * t_plus * t_minus + s11 * t_minus**2) / det
    return {
        "kappa": 1.0 / c2 + increment,
        "increment": increment,
        "g": 1.0 / (1.0 + c2 * increment),
        "schur_det": det,
        "s11": s11,
        "s22": s22,
        "b_tilde": (t_plus, t_minus),
    }


def check_cf1() -> list[Check]:
    checks: list[Check] = []
    laws = laws_for_testing()
    worst_kappa = 0.0
    worst_g = 0.0
    for law in laws.values():
        moments = OneSidedMoments(law)
        for ap, am in ((0.2, 0.9), (0.45, 0.75), (0.65, 0.65), (1.0, 0.3), (0.5, 0.5)):
            if ap == am == 0.5:
                continue  # canonical reduction, handled by T5/T6
            system = two_sided_system(moments, ap, am, order=2)
            closed = kappa_two_closed_form(moments, ap, am)
            worst_kappa = max(worst_kappa, abs(closed["kappa"] - kappa(system)))
            worst_g = max(worst_g, abs(closed["g"] - variance_factor(system)))
    checks.append(
        Check("closed-form kappa_2 equals direct inversion", "CF1a", worst_kappa < 1e-6,
              f"max_gap={worst_kappa:.3e}")
    )
    checks.append(
        Check("closed-form g_2 equals variance_factor", "CF1b", worst_g < 1e-6, f"max_gap={worst_g:.3e}")
    )

    # reduction to the PATP closed form on the symmetric diagonal
    worst_reduction = 0.0
    for name in ("normal", "laplace", "student_t6"):
        moments = OneSidedMoments(laws[name])
        for alpha in (0.15, 0.4, 0.73, 1.0):
            closed = kappa_two_closed_form(moments, alpha, alpha)
            p = exponent(2, alpha)
            c2 = moments.c2()
            nu_2p = moments.nu_total(2.0 * p)
            nu_1p = moments.nu_total(1.0 + p)
            nu_pm1 = moments.nu_total(p - 1.0)
            patp_kappa = 1.0 / c2 + (p * nu_pm1 - nu_1p / c2) ** 2 / (nu_2p - nu_1p**2 / c2)
            worst_reduction = max(worst_reduction, abs(closed["kappa"] - patp_kappa))
    checks.append(
        Check("symmetric diagonal: closed form reduces to the PATP g_2(alpha) form", "CF1c",
              worst_reduction < 1e-6, f"max_gap={worst_reduction:.3e}")
    )

    # classical PMM2 anchor: g = 1 - c3^2/(2 + c4)
    worst_pmm2 = 0.0
    for law in laws.values():
        moments = OneSidedMoments(law)
        c2 = moments.c2()
        m3 = moments.raw_moment(3) / c2**1.5
        m4 = moments.raw_moment(4) / c2**2
        predicted = 1.0 - m3**2 / (m4 - 1.0)
        worst_pmm2 = max(worst_pmm2, abs(variance_factor(classical_pmm_system(moments, 2)) - predicted))
    checks.append(
        Check("classical PMM2 special case reproduces g = 1 - c3^2/(2+c4)", "CF1d",
              worst_pmm2 < 1e-6, f"max_gap={worst_pmm2:.3e}")
    )

    # Gaussian gives a zero Schur residual, hence g = 1
    gauss = OneSidedMoments(laws["normal"])
    closed = kappa_two_closed_form(gauss, 0.35, 0.9)
    checks.append(
        Check("Gaussian: b~ = 0 in the closed form, so the increment vanishes", "CF1e",
              max(abs(v) for v in closed["b_tilde"]) < 1e-7 and abs(closed["g"] - 1.0) < 1e-7,
              f"b_tilde={closed['b_tilde']}, g={closed['g']:.9f}")
    )
    return checks


# --------------------------------------------------------------------------
# T9'  identification radius
# --------------------------------------------------------------------------

def check_identification(scan_max: float = 12.0) -> list[Check]:
    """T9': how far identification actually reaches.

    ``psi = h'z`` is generally *not* monotone, so pointwise monotonicity (SC1)
    is unavailable.  Identification instead rests on the smoothed condition

        u * lambda(u) < 0   for every u != 0,    lambda(u) = E[psi(xi - u)]

    which implies uniqueness of ``theta_0`` on any full-rank fixed design **with
    a linear regression function** (the step needs ``d_t`` free of ``theta``).

    Both conditions fail on the frozen panel, so what this check certifies is
    the *identification radius* ``u*`` — the smallest displacement at which the
    sign condition breaks.  Radii are reported at the controls actually used,
    which are recorded alongside them: ``u*`` is control-dependent, so a bare
    per-DGP number would not trace to a protocol.
    """
    import json

    from hl_patp_experiment import feasible_alpha_grid, select_mirror_grid

    config = json.loads((ROOT / "configs/linear_regression.json").read_text())
    order = int(config["order"])
    limit = float(config["condition_limit"])
    manifest = json.loads((ROOT / "configs/aepd_patp_s2.json").read_text())
    panel = {s["id"]: s for s in manifest["scenarios"]}

    grid = feasible_alpha_grid(
        float(config["alpha_step"]),
        max(regular_alpha_floor(order), float(config["feasible_alpha_floor"])),
    )
    x = np.linspace(-25.0, 25.0, 40001)
    shifts = np.linspace(0.05, scan_max, 240)

    radii: dict[str, float] = {}
    controls: dict[str, tuple[float, float]] = {}
    weight_floor = np.inf
    degenerate: list[str] = []

    for name, scenario in panel.items():
        law = standardized_aepd(
            float(scenario["tau"]), float(scenario["p_left"]), float(scenario["p_right"])
        )
        moments = OneSidedMoments(law)
        alpha_plus, alpha_minus, _ = select_mirror_grid(moments, grid, order, limit)
        if not (np.isfinite(alpha_plus) and np.isfinite(alpha_minus)):
            degenerate.append(f"{name}:no_admissible_controls")
            continue
        controls[name] = (float(alpha_plus), float(alpha_minus))
        system = two_sided_system(moments, alpha_plus, alpha_minus, order=order)
        try:
            weights = np.linalg.solve(system.F, system.b)
        except np.linalg.LinAlgError:
            degenerate.append(f"{name}:singular_F")
            continue
        if not np.all(np.isfinite(weights)):
            degenerate.append(f"{name}:nonfinite_weights")
            continue
        weight_floor = min(weight_floor, float(weights.min()))

        # Use the system's own columns: at the exact double midpoint
        # two_sided_system applies the canonical rank-2 reduction, so rebuilding
        # the components independently would disagree in length.
        components = system.components
        means = system.means
        density = law.pdf(x)

        def lam(u: float) -> float:
            values = weights @ evaluate_components(x - u, components, means)
            return float(np.trapezoid(values * density, x))

        radius = float("inf")
        for u in shifts:
            plus, minus = lam(u), lam(-u)
            if not (np.isfinite(plus) and np.isfinite(minus)):
                degenerate.append(f"{name}:nonfinite_lambda")
                radius = float("nan")
                break
            if plus >= 0.0 or minus <= 0.0:
                radius = float(u)
                break
        radii[name] = radius

    complete = len(radii) == len(panel) and not degenerate
    finite = {k: v for k, v in radii.items() if np.isfinite(v)}
    usable = [v for v in radii.values() if not np.isnan(v)]
    minimum = min(usable) if usable and complete else float("nan")

    def render(value: float) -> str:
        if np.isnan(value):
            return "nan"
        return f">{scan_max:g}" if np.isinf(value) else f"{value:.2f}"

    detail = ", ".join(
        f"{k}={render(v)}@({controls[k][0]:.2f},{controls[k][1]:.2f})" for k, v in radii.items()
    )
    return [
        Check(
            f"identification radius exceeds 5 standardized units on all "
            f"{len(panel)} frozen cells",
            "T9a",
            bool(complete and minimum > 5.0),
            f"min={render(minimum)}; {detail}"
            + (f"; DEGENERATE={degenerate}" if degenerate else ""),
        ),
        Check(
            "global uniqueness genuinely fails: SC2 breaks at finite displacement",
            "T9b",
            len(finite) < len(radii),
            f"finite radii={ {k: round(v, 2) for k, v in finite.items()} }; "
            f"the rest showed no violation within the scanned range u<={scan_max:g} "
            f"(a bounded scan, not an analytic infinity)",
        ),
        Check(
            "SC1 (nonnegative weights, monotone psi) fails, so SC2 is the operative route",
            "T9c",
            bool(np.isfinite(weight_floor) and weight_floor < 0.0),
            f"min weight over panel = {weight_floor:.4f}",
        ),
    ]


# --------------------------------------------------------------------------
# T10/T11  finite-sample check of the asymptotic prediction
# --------------------------------------------------------------------------

def check_design_constant() -> list[Check]:
    """Lemma 10.2: q = dbar' Q^{-1} dbar lies in [0,1], and equals 1 exactly
    when the design carries an intercept column."""
    from run_mc_linear_regression import fixed_design

    def design_q(W: np.ndarray) -> float:
        Q = W.T @ W / W.shape[0]
        dbar = W.mean(axis=0)
        return float(dbar @ np.linalg.solve(Q, dbar))

    intercept_gaps = []
    for size in (50, 200, 1000, 4000):
        intercept_gaps.append(abs(design_q(fixed_design(size)) - 1.0))
    for shift in (0.7, 3.0, -2.5):
        x = np.linspace(-1.0, 1.0, 2000)
        x = x - x.mean() + shift
        intercept_gaps.append(abs(design_q(np.column_stack((np.ones(2000), x))) - 1.0))

    others = {}
    x = np.linspace(-1.0, 1.0, 4000)
    others["no_intercept_x_x2"] = design_q(np.column_stack((x, x**2)))
    try:
        from patp_experiment_core import TRUE_THETA, signal_design, signal_gradient

        t, envelope = signal_design(2000)
        gradient = signal_gradient(TRUE_THETA, t, envelope)
        if gradient.shape[0] != 2000:
            gradient = gradient.T
        others["harmonic"] = design_q(gradient)
    except Exception as exc:  # pragma: no cover - diagnostic only
        others["harmonic"] = float("nan")
        others["harmonic_error"] = str(exc)

    numeric = [value for key, value in others.items() if isinstance(value, float)]
    return [
        Check(
            "q = 1 for every design containing an intercept column",
            "L10.2a",
            max(intercept_gaps) < 1e-9,
            f"max|q-1|={max(intercept_gaps):.3e} over {len(intercept_gaps)} designs",
        ),
        Check(
            "q <= 1 for designs without an intercept (Cauchy-Schwarz bound)",
            "L10.2b",
            all(value <= 1.0 + 1e-9 for value in numeric if np.isfinite(value)),
            ", ".join(f"{key}={value:.6f}" for key, value in others.items() if isinstance(value, float)),
        ),
    ]


# --------------------------------------------------------------------------
# R1-R4  reciprocal-closed (Hoelder-conjugate) extension -- a separate family
# --------------------------------------------------------------------------

def reciprocal_ceiling(order: int) -> float:
    """Closed-form alpha at which ``p_order(alpha) = 2`` (Proposition R2)."""
    k = float(order) - 1.0
    return ((k - 2.0) + np.sqrt(k * k + 12.0 * k + 12.0)) / (4.0 * k)


def reciprocal_closed_system(moments, alpha: float, order: int = 2):
    """``xi``; ``sign|xi|^{p_i(a)}``; ``sign|xi|^{1/p_i(a)}`` -- the RC dictionary."""
    powers = [exponent(i, alpha) for i in range(2, order + 1)]
    columns = [Component("linear", 1.0, 0, "xi")]
    columns += [Component("signed", p, 0, f"p_{i}") for i, p in zip(range(2, order + 1), powers)]
    columns += [Component("signed", 1.0 / p, 0, f"inv_{i}") for i, p in zip(range(2, order + 1), powers)]
    return build_system(moments, columns)


def _safe_variance_factor(system) -> float:
    try:
        value = variance_factor(system)
    except Exception:
        return float("nan")
    return value if np.isfinite(value) and 0.0 < value <= 1.0 + 1e-9 else float("nan")


def check_reciprocal_closure() -> list[Check]:
    """The ``p`` together with ``1/p`` construction: is it new, where is it legal,
    and does the reciprocal constraint pay for itself?

    R1 answers "is it merely another control?" symbolically; R2 fixes the exact
    regular window; R3 records the involution symmetry of the criterion; R4 is
    the Hoelder reading; N1 is the equal-budget comparison, and its outcome is
    negative -- which is exactly why it is tagged rather than narrated.
    """
    checks: list[Check] = []

    # --- R1a: the reciprocal set is a ladder only at the three anchors ----
    # Parametrise the ladder by s = sqrt(16 p_2 - 7) in [1, 5]; then
    # p_3 = ((s-1)^2 + 2)/6.  Requiring both 1/p_2 and 1/p_3 to be attained at a
    # common control gives the two elimination polynomials below.
    s, t = sp.symbols("s t", positive=True)
    link_p2 = sp.expand((s**2 + 7) * (t**2 + 7) - 256)
    link_p3 = sp.expand((s**2 - 2 * s + 3) * (t**2 - 2 * t + 3) - 36)
    resultant = sp.factor(sp.resultant(link_p2, link_p3, t))
    factors = {sp.expand(factor): multiplicity for factor, multiplicity in sp.factor_list(resultant)[1]}
    linear_roots: set = set()
    residual_roots: list[str] = []
    for factor in factors:
        for root in sp.solve(sp.Eq(factor, 0), s):
            if not (root.is_real and 1 <= root <= 5):
                continue
            if sp.degree(factor, s) == 1:
                linear_roots.add(sp.nsimplify(root))
            else:
                residual_roots.append(sp.sstr(root))
    anchors_only = linear_roots == {sp.Integer(1), sp.Integer(3), sp.Integer(5)} and not residual_roots
    checks.append(
        Check(
            "{1/p_i(a)} is itself a ladder only at a in {0, 1/2, 1}",
            "R1a",
            bool(anchors_only),
            f"resultant={sp.sstr(resultant)}; s-roots in [1,5]={sorted(map(str, linear_roots))}",
        )
    )

    # --- R1b: those three controls are exactly the ones the RC dictionary
    #          may not use (floor, ceiling, degeneracy) -------------------
    excluded = {}
    for order in range(2, 7):
        floor, ceiling = regular_alpha_floor(order), reciprocal_ceiling(order)
        excluded[order] = (
            not (floor < 0.0 < ceiling),           # a = 0 outside the open window
            not (floor < 1.0 < ceiling),           # a = 1 outside the open window
            bool(floor < 0.5 < ceiling),           # a = 1/2 inside, but it is the degeneracy
        )
    checks.append(
        Check(
            "the three exceptional controls are unusable (0,1 outside the window; 1/2 degenerate)",
            "R1b",
            all(a and b and c for a, b, c in excluded.values()),
            f"S=2..6 -> {excluded[2]}..{excluded[6]}",
        )
    )

    # An elementary route via the interior vertex of p_i (present for i >= 4)
    # is deliberately *not* used: that vertex always sits below the regular
    # floor t_i, so it only describes controls the dictionary may not use.
    # R1a is the operative proof, and it covers S = 2, 3 -- the orders where
    # the reciprocal-closed window is wide enough to matter (R2b).

    # --- R2a: closed-form ceiling ----------------------------------------
    alpha_sym, index = sp.symbols("alpha i", positive=True)
    p_sym = 1 / index + (4 - index - 3 / index) * alpha_sym + (2 * index - 4 + 2 / index) * alpha_sym**2
    ceiling_roots = sp.solve(sp.Eq(p_sym, 2), alpha_sym)
    k = index - 1
    expected_ceiling = sp.simplify(((k - 2) + sp.sqrt(k**2 + 12 * k + 12)) / (4 * k))
    symbolic_ok = any(sp.simplify(root - expected_ceiling) == 0 for root in ceiling_roots)
    numeric_gap = 0.0
    for order in range(2, 31):
        closed = reciprocal_ceiling(order)
        numeric_gap = max(numeric_gap, abs(exponent(order, closed) - 2.0))
    checks.append(
        Check(
            "p_S(alpha)=2 at T_S = [(S-3)+sqrt((S-1)^2+12(S-1)+12)]/(4(S-1))",
            "R2a",
            bool(symbolic_ok) and numeric_gap < 1e-12,
            f"symbolic={bool(symbolic_ok)}, max|p_S(T_S)-2|={numeric_gap:.3e} for S=2..30",
        )
    )

    # --- R2b/R2c: the window brackets the degeneracy and collapses onto it
    floors = [regular_alpha_floor(order) for order in range(2, 61)]
    ceilings = [reciprocal_ceiling(order) for order in range(2, 61)]
    widths = [c - f for f, c in zip(floors, ceilings)]
    brackets = all(f < 0.5 < c for f, c in zip(floors, ceilings))
    monotone = all(b > a for a, b in zip(floors[:-1], floors[1:])) and all(
        b < a for a, b in zip(ceilings[:-1], ceilings[1:])
    )
    checks.append(
        Check(
            "reciprocal-closed window (t_S, T_S) always brackets the degeneracy 1/2 and shrinks",
            "R2b",
            brackets and monotone and widths[-1] < widths[0],
            f"S=2 width={widths[0]:.4f}, S=10 width={widths[8]:.4f}, S=60 width={widths[-1]:.5f}",
        )
    )
    # Leading term 3/(2(S-1)) with a slowly decaying second-order correction:
    # T_S = 1/2 + 1/k - 3/k^2 + O(k^-3) and t_S = 1/2 - 1/(2k), k = S-1, so
    # width * 2k/3 = 1 - 2/k + O(k^-2).  Checking the ratio alone at moderate S
    # would fail on the 2/k term, which is why the correction is checked too.
    def width_ratio(order: int) -> float:
        return (reciprocal_ceiling(order) - regular_alpha_floor(order)) * 2.0 * (order - 1) / 3.0

    far = width_ratio(20001)
    orders = (101, 1001, 20001)
    corrections = {order: (1.0 - width_ratio(order)) * (order - 1) for order in orders}
    series = [corrections[order] for order in orders]
    approaches_two = all(b > a for a, b in zip(series[:-1], series[1:])) and abs(series[-1] - 2.0) < 0.01
    checks.append(
        Check(
            "window width = 3/(2(S-1)) * (1 - 2/(S-1) + O(S^-2))",
            "R2c",
            abs(far - 1.0) < 1e-3 and approaches_two,
            f"ratio(S=20001)={far:.6f}; (1-ratio)*(S-1) = "
            + ", ".join(f"S={order}:{value:.3f}" for order, value in corrections.items())
            + " (target 2)",
        )
    )

    # --- R3: the criterion is invariant under the involution p -> 1/p ----
    involution_gaps = []
    for law in (reference_laws()["laplace"], standardized_aepd(0.30, 1.2, 3.0, name="A2L")):
        moments = OneSidedMoments(law)
        for p_value in (0.55, 0.75, 1.25, 1.75):
            direct = build_system(
                moments,
                [Component("linear", 1.0, 0, "xi"),
                 Component("signed", p_value, 0, "p"),
                 Component("signed", 1.0 / p_value, 0, "inv")],
            )
            swapped = build_system(
                moments,
                [Component("linear", 1.0, 0, "xi"),
                 Component("signed", 1.0 / p_value, 0, "p"),
                 Component("signed", p_value, 0, "inv")],
            )
            involution_gaps.append(abs(variance_factor(direct) - variance_factor(swapped)))
    checks.append(
        Check(
            "g_RC(p) = g_RC(1/p) identically; the only fixed point is p=1 (the degeneracy)",
            "R3",
            max(involution_gaps) < 1e-10,
            f"max gap={max(involution_gaps):.3e}; fixed point p=1 <-> alpha=1/2",
        )
    )

    # --- R4: Hoelder reading of the involution ---------------------------
    beta = sp.symbols("beta", positive=True)
    # the ideal exponent for shape beta is p = beta - 1; inverting p maps the
    # shape to 1 + 1/(beta-1), which is exactly the Hoelder conjugate.
    conjugate = sp.simplify(1 + 1 / (beta - 1))
    holder_ok = sp.simplify(1 / beta + 1 / conjugate - 1) == 0
    band_ok = (
        abs(float(conjugate.subs(beta, sp.Rational(3, 2))) - 3.0) < 1e-12
        and abs(float(conjugate.subs(beta, 3)) - 1.5) < 1e-12
        and abs(float(conjugate.subs(beta, 2)) - 2.0) < 1e-12
    )
    checks.append(
        Check(
            "p -> 1/p is Hoelder conjugation of the EPD shape; band p in (1/2,2) <-> beta in (3/2,3)",
            "R4",
            bool(holder_ok) and band_ok,
            "beta* = beta/(beta-1); self-conjugate fixed point beta=2 (Gaussian, p=1)",
        )
    )

    # --- N1: equal-budget comparison.  The outcome is negative. ----------
    grid = np.array([a for a in np.linspace(0.02, 0.98, 49) if abs(a - 0.5) > 8e-3])

    def best_over_grid(builder, alphas=grid) -> tuple[float, float]:
        values = np.array([_safe_variance_factor(builder(a)) for a in alphas])
        if np.all(np.isnan(values)):
            return float("nan"), float("nan")
        best = int(np.nanargmin(values))
        return float(values[best]), float(alphas[best])

    laplace = OneSidedMoments(reference_laws()["laplace"])
    g_patp2, _ = best_over_grid(lambda a: patp_system(laplace, a, order=2))
    g_rc, alpha_rc = best_over_grid(lambda a: reciprocal_closed_system(laplace, a, order=2))
    g_patp3, _ = best_over_grid(
        lambda a: patp_system(laplace, a, order=3),
        grid[grid > regular_alpha_floor(3) + 1e-3],
    )
    checks.append(
        Check(
            "RC strictly improves on PATP S=2 for a symmetric law, where HL-PATP is exactly neutral",
            "N1a",
            np.isfinite(g_rc) and g_rc < g_patp2 - 1e-4,
            f"laplace: g_RC={g_rc:.5f} < g_PATP2={g_patp2:.5f} (alpha*={alpha_rc:.3f})",
        )
    )
    # The free two-exponent family is the envelope containing RC as a
    # one-parameter slice; a shared q-grid keeps the moment cache warm.
    q_grid = np.round(np.linspace(0.52, 1.98, 25), 6)
    best_free, best_pair = float("inf"), (float("nan"), float("nan"))
    for index, q_low in enumerate(q_grid):
        for q_high in q_grid[index + 1:]:
            value = _safe_variance_factor(full_line_system(laplace, [q_low, q_high]))
            if np.isfinite(value) and value < best_free:
                best_free, best_pair = value, (float(q_low), float(q_high))
    checks.append(
        Check(
            "NEGATIVE: at equal column count the reciprocal constraint loses to one more rung",
            "N1b",
            np.isfinite(g_patp3) and g_patp3 < g_rc - 1e-4 and best_free < g_rc - 1e-4,
            f"laplace, 3 columns: g_PATP3={g_patp3:.5f} and free pair {best_pair} -> "
            f"{best_free:.5f}, both below g_RC={g_rc:.5f}; the free optimum wants two "
            f"low exponents, which the involution forbids",
        )
    )

    a4l = OneSidedMoments(standardized_aepd(0.35, 0.8, 4.0, name="A4L"))
    g_patp_a4l, _ = best_over_grid(lambda a: patp_system(a4l, a, order=2))
    g_rc_a4l, _ = best_over_grid(lambda a: reciprocal_closed_system(a4l, a, order=2))
    hl_values = [
        _safe_variance_factor(two_sided_system(a4l, ap, am, order=2))
        for ap in grid[::3]
        for am in grid[::3]
    ]
    g_hl_a4l = float(np.nanmin(hl_values))
    checks.append(
        Check(
            "the two mechanisms are disjoint: RC is ~inert under asymmetry, HL-PATP is not",
            "N1c",
            abs(g_rc_a4l - g_patp_a4l) < 1e-3 and g_hl_a4l < g_patp_a4l - 0.1,
            f"A4L: g_PATP={g_patp_a4l:.5f}, g_RC={g_rc_a4l:.5f}, g_HL={g_hl_a4l:.5f}",
        )
    )

    # --- N1d: the one remaining "gain" is a degenerate-limit artifact ----
    t6 = OneSidedMoments(reference_laws()["student_t6"])
    g_patp_t6, _ = best_over_grid(lambda a: patp_system(t6, a, order=2))
    near, well = None, None
    for p_value, slot in ((1.05, "near"), (1.60, "well")):
        system = build_system(
            t6,
            [Component("linear", 1.0, 0, "xi"),
             Component("signed", p_value, 0, "p"),
             Component("signed", 1.0 / p_value, 0, "inv")],
        )
        record = (variance_factor(system), float(np.linalg.cond(system.F)))
        near, well = (record, well) if slot == "near" else (near, record)
    checks.append(
        Check(
            "NEGATIVE: the residual t6 'gain' lives only in the degenerate limit",
            "N1d",
            near[0] < g_patp_t6 and near[1] > 1e6 and well[0] > g_patp_t6,
            f"student_t6: g_PATP={g_patp_t6:.5f}; RC at p=1.05 gives {near[0]:.5f} but "
            f"cond(F)={near[1]:.1e}; at well-conditioned p=1.60 RC gives {well[0]:.5f} "
            f"(worse than PATP), cond(F)={well[1]:.1e}",
        )
    )
    return checks


# --------------------------------------------------------------------------
# W1  formal regularity is not usability: the conditioning ceiling on S
# --------------------------------------------------------------------------

def check_conditioning_ceiling(limit: float = 1e6) -> list[Check]:
    """Proposition 2 says the regular domain always contains ``(1/2, 1]``, so
    it never empties.  The *usable* set does.  All rungs collide at ``alpha =
    1/2`` (Proposition 1(3)), so just above the floor the ladder is nearly
    collinear; and at the far end ``alpha = 1`` the dictionary is the classical
    integer-power basis, whose Gram matrix is Hilbert-like.  Squeezed from both
    sides, the well-conditioned window shrinks with the order and empties.

    This bounds every "for every ``S >= 2``" theorem in practice, which is why
    it is a gate and not a footnote.
    """
    moments = OneSidedMoments(reference_laws()["laplace"])

    def usable_left_edge(order: int) -> float:
        """Smallest control whose PATP Gram matrix clears ``limit``; nan if none."""
        if condition_number(patp_system(moments, 1.0, order=order)) >= limit:
            return float("nan")
        low, high = regular_alpha_floor(order) + 1e-6, 1.0
        for _ in range(12):
            middle = 0.5 * (low + high)
            if condition_number(patp_system(moments, middle, order=order)) < limit:
                high = middle
            else:
                low = middle
        return high

    widths = {order: 1.0 - usable_left_edge(order) for order in (2, 4, 6)}
    best_conditioning = {order: condition_number(patp_system(moments, 1.0, order=order))
                         for order in (2, 4, 6, 7)}
    shrinking = widths[2] > widths[4] > widths[6] > 0.0
    empty_at_seven = best_conditioning[7] >= limit

    return [
        Check(
            "the well-conditioned control window shrinks with the ladder order",
            "W1a",
            shrinking,
            "laplace, cond<1e6: usable width "
            + ", ".join(f"S={order}:{width:.4f}" for order, width in widths.items()),
        ),
        Check(
            "and it empties: no control makes an S=7 ladder usable in double precision",
            "W1b",
            empty_at_seven,
            "cond(F) at the best-conditioned control alpha=1: "
            + ", ".join(f"S={order}:{value:.2e}" for order, value in best_conditioning.items())
            + f"; limit={limit:.0e}",
        ),
    ]


# --------------------------------------------------------------------------
# S1  where the selector's standing HOLD actually comes from
# --------------------------------------------------------------------------

def check_selector_stationarity() -> list[Check]:
    """A control chosen by maximising ``kappa`` is first-order free only at an
    *interior* optimum.  Both halves matter, so both are checked: an interior
    case where the first-order condition holds and the deficit is quadratic,
    and the frozen panel's sharpest cell, where the optimum sits in the corner
    of the admissible box and no such shelter exists."""
    checks: list[Check] = []

    def kappa_of(system) -> float:
        return kappa(system)

    # --- S1a: interior optimum -> vanishing derivative, quadratic deficit -
    moments = OneSidedMoments(reference_laws()["student_t6"])
    coarse = np.linspace(0.55, 0.80, 26)
    values = np.array([kappa_of(patp_system(moments, a, order=2)) for a in coarse])
    alpha_star = float(coarse[int(np.argmax(values))])
    step = 1e-3
    derivative = (
        kappa_of(patp_system(moments, alpha_star + step, order=2))
        - kappa_of(patp_system(moments, alpha_star - step, order=2))
    ) / (2.0 * step)
    peak = kappa_of(patp_system(moments, alpha_star, order=2))
    deficits = [
        peak - 0.5 * (
            kappa_of(patp_system(moments, alpha_star + d, order=2))
            + kappa_of(patp_system(moments, alpha_star - d, order=2))
        )
        for d in (0.02, 0.04)
    ]
    quadratic = abs(deficits[1] / deficits[0] - 4.0) < 0.25 if deficits[0] > 0 else False
    checks.append(
        Check(
            "interior kappa-optimum: first-order condition holds, deficit is quadratic",
            "S1a",
            abs(derivative) < 2e-3 and quadratic,
            f"student_t6 alpha*={alpha_star:.3f}, dkappa/dalpha={derivative:.2e}, "
            f"deficit ratio={deficits[1] / deficits[0]:.2f} (target 4)",
        )
    )

    # --- S1b: the panel's sharpest cell optimises in the corner ----------
    a4l = OneSidedMoments(standardized_aepd(0.35, 0.8, 4.0, name="A4L"))
    box = np.array([a for a in np.linspace(0.02, 0.98, 33) if abs(a - 0.5) > 8e-3])
    best, argbest = -np.inf, (np.nan, np.nan)
    for plus in box:
        for minus in box:
            try:
                value = kappa_of(two_sided_system(a4l, plus, minus, order=2))
            except Exception:
                continue
            if np.isfinite(value) and value > best:
                best, argbest = value, (float(plus), float(minus))
    edge = min(argbest) <= box[1] + 1e-9 and max(argbest) >= box[-2] - 1e-9
    inward = kappa_of(two_sided_system(a4l, argbest[0] - 0.05, argbest[1] + 0.05, order=2))
    checks.append(
        Check(
            "frozen panel: the two-sided kappa-optimum sits in the corner, so no second-order shelter",
            "S1b",
            edge and (best - inward) > 1e-3,
            f"A4L argmax={argbest}, kappa={best:.5f}, kappa 0.05 inward={inward:.5f} "
            f"(strictly worse => constrained optimum, dkappa/dalpha != 0)",
        )
    )
    return checks


def check_asymptotics(reps: int = 3000, sample_size: int = 2000) -> list[Check]:
    """Monte Carlo evidence (not a proof) for Avar(sqrt(N) beta1) = 1/kappa.

    Runs the oracle-weight and the feasible-weight one-step side by side under
    common random numbers, so T10 and Corollary T11' are separated.
    """
    from hl_patp_core import SampleOneSidedMoments
    from hl_patp_experiment import build_score_spec, draw_noise
    from run_mc_linear_regression import fixed_design, fit_ols, linear_one_step

    # A2L at its oracle-selected controls: g ~ 0.66, far enough from 1 for the
    # test to discriminate.  These controls reproduce the frozen oracle value
    # g_HL = 0.6642 for the A2L/A2R group (manuscript Table 4, g = 0.664).
    alpha_plus, alpha_minus, limit = 1.00, 0.70, 1e8
    scenario = {"id": "A2L", "tau": 0.50, "p_left": 1.2, "p_right": 3.0}
    law = standardized_aepd(scenario["tau"], scenario["p_left"], scenario["p_right"], name="A2L")
    moments = OneSidedMoments(law)
    components = two_sided_components(alpha_plus, alpha_minus, 2)
    oracle_spec = build_score_spec(moments, components, limit, alpha_plus, alpha_minus)
    g_theory = variance_factor(two_sided_system(moments, alpha_plus, alpha_minus, order=2))

    design = fixed_design(sample_size)
    beta_true = np.array([1.0, 1.0])
    clean = design @ beta_true
    err_ols = np.empty(reps)
    err_oracle = np.empty(reps)
    err_feasible = np.empty(reps)
    intercept_ols = np.empty(reps)
    intercept_feasible = np.empty(reps)
    rng = np.random.default_rng(20260809)

    for rep in range(reps):
        observations = clean + draw_noise(scenario, sample_size, rng.random(sample_size))
        beta_ols = fit_ols(observations, design)
        residuals = observations - design @ beta_ols
        feasible_spec = build_score_spec(
            SampleOneSidedMoments(residuals), components, limit, alpha_plus, alpha_minus
        )
        beta_oracle, _, _ = linear_one_step(observations, design, beta_ols, oracle_spec)
        beta_feasible, _, _ = linear_one_step(observations, design, beta_ols, feasible_spec)
        err_ols[rep] = beta_ols[1] - beta_true[1]
        err_oracle[rep] = beta_oracle[1] - beta_true[1]
        err_feasible[rep] = beta_feasible[1] - beta_true[1]
        intercept_ols[rep] = beta_ols[0]
        intercept_feasible[rep] = beta_feasible[0]

    def ratio_ci(errors: np.ndarray) -> tuple[float, float, float]:
        point = float(np.var(errors, ddof=1) / np.var(err_ols, ddof=1))
        boot = np.empty(600)
        idx_rng = np.random.default_rng(7)
        for k in range(boot.size):
            idx = idx_rng.integers(0, reps, reps)
            boot[k] = np.var(errors[idx], ddof=1) / np.var(err_ols[idx], ddof=1)
        lo, hi = np.quantile(boot, [0.005, 0.995])
        return point, float(lo), float(hi)

    oracle_point, oracle_lo, oracle_hi = ratio_ci(err_oracle)
    feas_point, feas_lo, feas_hi = ratio_ci(err_feasible)
    intercept_gap = float(np.max(np.abs(intercept_feasible - intercept_ols)))
    tail = f"N={sample_size}, M={reps}, controls=({alpha_plus}, {alpha_minus})"
    return [
        Check(
            "oracle-weight slope variance ratio matches theoretical g",
            "T10",
            bool(oracle_lo <= g_theory <= oracle_hi),
            f"g={g_theory:.4f}, empirical={oracle_point:.4f}, 99% CI=[{oracle_lo:.4f}, {oracle_hi:.4f}], {tail}",
        ),
        Check(
            "feasible-weight slope is oracle-equivalent (Corollary T11')",
            "T11a",
            bool(feas_lo <= g_theory <= feas_hi),
            f"g={g_theory:.4f}, empirical={feas_point:.4f}, 99% CI=[{feas_lo:.4f}, {feas_hi:.4f}], {tail}",
        ),
        Check(
            "same-sample intercept correction is identically zero (Lemma 10.1)",
            "T11b",
            intercept_gap < 1e-12,
            f"max|beta0_feasible - beta0_ols|={intercept_gap:.3e}",
        ),
    ]


# --------------------------------------------------------------------------

def main() -> int:
    groups = [
        ("symbolic exponent map", symbolic_checks()),
        ("T1 nesting", check_t1()),
        ("T2 reflection", check_t2()),
        ("T3 Schur monotonicity", check_t3()),
        ("T4 symmetric neutrality", check_t4()),
        ("T5/T6 midpoint degeneracy", check_t5_t6()),
        ("T7 Gaussian neutrality", check_t7()),
        ("T8 scale invariance", check_t8()),
        ("CF-1 closed form", check_cf1()),
        ("T9' identification", check_identification()),
        ("Lemma 10.2 design constant", check_design_constant()),
        ("W1 conditioning ceiling", check_conditioning_ceiling()),
        ("R1-R4/N1 reciprocal closure", check_reciprocal_closure()),
        ("S1 selector stationarity", check_selector_stationarity()),
    ]
    if "--with-monte-carlo" in sys.argv:
        groups.append(("T10/T11 asymptotics", check_asymptotics()))

    failed = 0
    for title, checks in groups:
        print(f"\n== {title} ==")
        for check in checks:
            status = "PASS" if check.passed else "FAIL"
            failed += 0 if check.passed else 1
            print(f"  [{status}] {check.tag:8s} {check.name}: {check.detail}")
    total = sum(len(checks) for _, checks in groups)
    print(f"\nSummary: {total - failed}/{total} theory checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
