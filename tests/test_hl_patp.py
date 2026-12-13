"""Algebra gates for the HL-PATP (two-sided PATP) core.

These tests are the executable form of the verification gates in
``Spec_HLPATP.md`` section 15.1.  They check the construction against the
frozen PATP conventions and against independent numerical integration, so that
no structural claim in the specification rests on hand algebra.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import integrate, stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from scripts.hl_patp_core import (  # noqa: E402
    DEGENERACY_BAND,
    NoiseLaw,
    OneSidedMoments,
    classical_pmm_system,
    exponent,
    full_line_system,
    patp_system,
    reference_laws,
    regular_alpha_floor,
    standardized_aepd,
    two_sided_regularity,
    two_sided_system,
    variance_factor,
)


def _skewed_law() -> NoiseLaw:
    """Standardized skew-normal(5): unbounded support, clear asymmetry."""
    mean, var = stats.skewnorm.stats(5.0, moments="mv")
    sd = float(np.sqrt(var))
    return NoiseLaw(
        name="skewnorm5",
        pdf=lambda x: sd * stats.skewnorm.pdf(np.asarray(x) * sd + float(mean), 5.0),
        symmetric=False,
    )


class TestExponentMap(unittest.TestCase):
    def test_frozen_anchors(self):
        for i in (2, 3, 4, 5):
            self.assertAlmostEqual(exponent(i, 0.0), 1.0 / i, places=12)
            self.assertAlmostEqual(exponent(i, 0.5), 1.0, places=12)
            self.assertAlmostEqual(exponent(i, 1.0), float(i), places=12)

    def test_regularity_floor_matches_exponent_condition(self):
        for order in (2, 3, 4, 5):
            floor = regular_alpha_floor(order)
            below = max(floor - 1e-6, 0.0)
            if floor > 1e-9:
                worst_below = min(exponent(i, below) for i in range(2, order + 1))
                self.assertLessEqual(worst_below, 0.5 + 1e-9)
            worst_above = min(exponent(i, floor + 1e-6) for i in range(2, order + 1))
            self.assertGreater(worst_above, 0.5)

    def test_order_three_floor_is_one_quarter(self):
        # p_3(a) = 1/3 + (8/3) a^2 ;  p_3 > 1/2  <=>  a > 1/4
        self.assertAlmostEqual(regular_alpha_floor(3), 0.25, places=9)
        self.assertAlmostEqual(regular_alpha_floor(2), 0.0, places=9)


class TestMomentAtoms(unittest.TestCase):
    def test_one_sided_atoms_reproduce_parent_moments(self):
        moments = OneSidedMoments(_skewed_law())
        for q in (0.7, 1.0, 1.5, 2.0, 2.5):
            self.assertAlmostEqual(
                moments.nu_total(q), moments.nu(q, +1) + moments.nu(q, -1), places=12
            )
            self.assertAlmostEqual(
                moments.sigma(q), moments.nu(q, +1) - moments.nu(q, -1), places=12
            )

    def test_standardization(self):
        for law in list(reference_laws().values()) + [_skewed_law()]:
            moments = OneSidedMoments(law)
            # quadrature over heavy tails limits the attainable precision here
            self.assertAlmostEqual(moments.raw_moment(1), 0.0, places=6)
            self.assertAlmostEqual(moments.c2(), 1.0, places=6)

    def test_symmetric_laws_have_vanishing_signed_moments(self):
        for law in reference_laws().values():
            moments = OneSidedMoments(law)
            for q in (0.6, 1.3, 2.2):
                self.assertAlmostEqual(moments.sigma(q), 0.0, places=9)


class TestTwoSidedStructure(unittest.TestCase):
    def setUp(self):
        self.moments = OneSidedMoments(_skewed_law())

    def test_matrix_is_symmetric(self):
        system = two_sided_system(self.moments, 0.35, 0.80, order=2)
        self.assertLess(np.max(np.abs(system.F - system.F.T)), 1e-14)

    def test_diagonal_is_nonnegative(self):
        for ap, am in [(0.2, 0.9), (0.45, 1.0), (0.7, 0.15)]:
            system = two_sided_system(self.moments, ap, am, order=2)
            self.assertTrue(np.all(np.diag(system.F) >= -1e-14))

    def test_cross_block_is_outer_product_of_one_sided_means(self):
        """Disjoint half-line supports force Cov(phi+, phi-) = E[phi+] E[phi-]."""
        ap, am = 0.4, 0.8
        system = two_sided_system(self.moments, ap, am, order=2)
        mean_plus = self.moments.nu(exponent(2, ap), +1)
        mean_minus = self.moments.nu(exponent(2, am), -1)
        self.assertAlmostEqual(system.F[1, 2], mean_plus * mean_minus, places=12)

    def test_closed_form_matches_direct_integration(self):
        """Independent check of F against quadrature on the basis itself."""
        law = _skewed_law()
        moments = OneSidedMoments(law)
        for ap, am in [(0.30, 0.75), (0.85, 0.20)]:
            system = two_sided_system(moments, ap, am, order=2)
            p_plus, p_minus = exponent(2, ap), exponent(2, am)

            def basis(x):
                xp = max(x, 0.0)
                xm = max(-x, 0.0)
                return np.array(
                    [
                        x,
                        xp**p_plus if xp > 0 else 0.0,
                        -(xm**p_minus) if xm > 0 else 0.0,
                    ]
                )

            def expectation(fun):
                knots = [-40.0, -5.0, -1.0, -0.05, 0.0, 0.05, 1.0, 5.0, 40.0]
                return sum(
                    integrate.quad(fun, a, b, limit=400, epsabs=1e-13, epsrel=1e-11)[0]
                    for a, b in zip(knots[:-1], knots[1:])
                )

            mu = np.array(
                [expectation(lambda x, k=k: basis(x)[k] * law.pdf(x)) for k in range(3)]
            )
            for j in range(3):
                for k in range(3):
                    direct = (
                        expectation(lambda x, j=j, k=k: basis(x)[j] * basis(x)[k] * law.pdf(x))
                        - mu[j] * mu[k]
                    )
                    self.assertAlmostEqual(system.F[j, k], direct, places=9)

    def test_sensitivity_vector_entries(self):
        ap, am = 0.35, 0.9
        system = two_sided_system(self.moments, ap, am, order=2)
        p_plus, p_minus = exponent(2, ap), exponent(2, am)
        self.assertAlmostEqual(system.b[0], 1.0, places=12)
        self.assertAlmostEqual(
            system.b[1], p_plus * self.moments.nu(p_plus - 1.0, +1), places=12
        )
        self.assertAlmostEqual(
            system.b[2], p_minus * self.moments.nu(p_minus - 1.0, -1), places=12
        )


class TestNestingAndNeutrality(unittest.TestCase):
    def test_two_sided_never_worse_than_one_parameter_patp(self):
        """The diagonal with free weights spans the Form-B ladder."""
        for law in list(reference_laws().values()) + [_skewed_law()]:
            moments = OneSidedMoments(law)
            for alpha in (0.2, 0.35, 0.7, 0.9):
                g_patp = variance_factor(patp_system(moments, alpha, order=2))
                g_two = variance_factor(two_sided_system(moments, alpha, alpha, order=2))
                self.assertLessEqual(g_two, g_patp + 1e-9, msg=f"{law.name} alpha={alpha}")

    def test_exact_neutrality_on_symmetric_laws(self):
        """Symmetric law: the extra half-line direction carries zero information."""
        for law in reference_laws().values():
            moments = OneSidedMoments(law)
            for alpha in (0.1, 0.3, 0.7, 0.9, 1.0):
                g_patp = variance_factor(patp_system(moments, alpha, order=2))
                g_two = variance_factor(two_sided_system(moments, alpha, alpha, order=2))
                self.assertAlmostEqual(g_two, g_patp, places=9, msg=f"{law.name} alpha={alpha}")

    def test_gaussian_gives_no_reduction(self):
        moments = OneSidedMoments(reference_laws()["normal"])
        for ap in (0.2, 0.6, 1.0):
            for am in (0.2, 0.6, 1.0):
                g = variance_factor(two_sided_system(moments, ap, am, order=2))
                self.assertAlmostEqual(g, 1.0, places=7)

    def test_strict_gain_on_asymmetric_law(self):
        moments = OneSidedMoments(_skewed_law())
        g_patp = min(
            variance_factor(patp_system(moments, a, order=2))
            for a in np.arange(0.05, 1.001, 0.05)
        )
        g_two = min(
            variance_factor(two_sided_system(moments, ap, am, order=2))
            for ap in np.arange(0.05, 1.001, 0.05)
            for am in np.arange(0.05, 1.001, 0.05)
        )
        self.assertLess(g_two, g_patp - 0.05)


class TestDegeneracy(unittest.TestCase):
    def test_raw_midpoint_rank_is_two_for_every_order(self):
        """All rungs collapse to two half-line directions, not ``2S-2``."""
        moments = OneSidedMoments(_skewed_law())
        for order in (2, 3, 4, 5):
            raw = two_sided_system(moments, 0.5, 0.5, order=order, band=0.0)
            self.assertEqual(raw.dimension, 2 * order - 1)
            self.assertEqual(np.linalg.matrix_rank(raw.F, tol=1e-9), 2)

    def test_exact_midpoint_keeps_canonical_two_dimensions(self):
        moments = OneSidedMoments(_skewed_law())
        for order in (2, 3, 4, 5):
            system = two_sided_system(moments, 0.5, 0.5, order=order)
            self.assertTrue(system.dropped_anchor)
            self.assertEqual(system.dimension, 2)
            self.assertEqual(system.labels, ("plus_midpoint", "minus_midpoint"))
            self.assertGreater(np.linalg.eigvalsh(system.F).min(), 1e-10)

    def test_near_midpoint_does_not_change_the_dictionary(self):
        moments = OneSidedMoments(_skewed_law())
        system = two_sided_system(moments, 0.49, 0.51, order=3)
        self.assertFalse(system.dropped_anchor)
        self.assertEqual(system.dimension, 5)

    def test_degenerate_point_is_not_ols_on_asymmetric_law(self):
        """Contrast with one-parameter PATP, whose alpha=1/2 collapses to OLS.

        At ``alpha=1/2`` every rung of the one-parameter ladder equals ``xi``, so
        its system is rank one and the condition gate refuses it (``nan``); the
        estimator falls back to OLS with ``g = 1`` and no reduction.  The
        two-sided system at the same point keeps the two half-line columns and
        still extracts information from an asymmetric law.
        """
        moments = OneSidedMoments(_skewed_law())
        g = variance_factor(two_sided_system(moments, 0.5, 0.5, order=2))
        self.assertLess(g, 0.95)
        g_patp = variance_factor(patp_system(moments, 0.5, order=2))
        self.assertTrue(np.isnan(g_patp), msg="rank-one ladder must trip the gate")

    def test_degenerate_point_is_ols_on_symmetric_law(self):
        moments = OneSidedMoments(reference_laws()["laplace"])
        g = variance_factor(two_sided_system(moments, 0.5, 0.5, order=2))
        self.assertAlmostEqual(g, 1.0, places=7)

    def test_band_constant_is_positive(self):
        self.assertGreater(DEGENERACY_BAND, 0.0)


class TestSubsystemRecovery(unittest.TestCase):
    def test_dropping_minus_block_recovers_one_sided_system(self):
        moments = OneSidedMoments(_skewed_law())
        system = two_sided_system(moments, 0.4, 0.8, order=2)
        keep = [i for i, label in enumerate(system.labels) if not label.startswith("minus")]
        self.assertEqual(len(keep), 2)
        sub = system.F[np.ix_(keep, keep)]
        self.assertLess(abs(sub[0, 0] - moments.c2()), 1e-12)

    def test_classical_pmm2_matches_known_closed_form(self):
        """g_PMM2 = 1 - gamma_3^2 / (2 + gamma_4) for a standardized law."""
        moments = OneSidedMoments(_skewed_law())
        g = variance_factor(classical_pmm_system(moments, 2))
        skew = moments.raw_moment(3)
        ex_kurt = moments.raw_moment(4) - 3.0
        expected = 1.0 - skew**2 / (2.0 + ex_kurt)
        self.assertAlmostEqual(g, expected, places=9)

    def test_full_line_system_recovers_patp_ladder(self):
        moments = OneSidedMoments(_skewed_law())
        alpha = 0.65
        direct = variance_factor(full_line_system(moments, [exponent(2, alpha)]))
        ladder = variance_factor(patp_system(moments, alpha, order=2))
        self.assertAlmostEqual(direct, ladder, places=12)


class TestRegularityLabels(unittest.TestCase):
    def test_regularity_flag_tracks_the_half_boundary(self):
        info = two_sided_regularity(0.45, 1.0, order=2)
        self.assertTrue(info["root_n_regular"])
        self.assertGreater(info["regularity_margin"], 0.0)

    def test_fractal_endpoint_is_flagged_nonregular(self):
        info = two_sided_regularity(0.0, 0.5, order=2)
        self.assertFalse(info["root_n_regular"])

    def test_order_three_fractal_region_is_flagged(self):
        self.assertFalse(two_sided_regularity(0.2, 0.9, order=3)["root_n_regular"])
        self.assertTrue(two_sided_regularity(0.3, 0.9, order=3)["root_n_regular"])


class TestAEPDIntegration(unittest.TestCase):
    def test_symmetric_aepd_is_neutral(self):
        law = standardized_aepd(0.5, 2.0, 2.0, name="AEPD-gauss")
        moments = OneSidedMoments(law)
        self.assertAlmostEqual(moments.c2(), 1.0, places=7)
        g = variance_factor(two_sided_system(moments, 0.4, 0.4, order=2))
        self.assertAlmostEqual(g, 1.0, places=5)

    def test_asymmetric_aepd_admits_a_gain(self):
        law = standardized_aepd(0.3, 1.2, 3.0, name="AEPD-A3L")
        moments = OneSidedMoments(law)
        best = min(
            variance_factor(two_sided_system(moments, ap, am, order=2))
            for ap in (0.2, 0.45, 0.7, 1.0)
            for am in (0.2, 0.45, 0.7, 1.0)
        )
        self.assertLess(best, 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
