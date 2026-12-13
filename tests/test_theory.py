"""E0 algebra regression: every proved statement of the theorem programme.

Each test mirrors one group of ``scripts/verify_theory.py`` and, through it, one
statement of the manuscript.  Keeping the checks in the script and asserting
them here means the manuscript and the test suite cannot drift apart.

The Monte Carlo group is deliberately excluded: it is evidence for T10/T11, not
an algebraic regression, and it belongs to the E1 harness.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from hl_patp_core import (  # noqa: E402
    Component,
    OneSidedMoments,
    build_system,
    exponent,
    regular_alpha_floor,
    standardized_aepd,
    two_sided_system,
    variance_factor,
)
from verify_theory import (  # noqa: E402
    check_cf1,
    check_conditioning_ceiling,
    check_design_constant,
    check_identification,
    check_reciprocal_closure,
    check_selector_stationarity,
    check_t1,
    check_t2,
    check_t3,
    check_t4,
    check_t5_t6,
    check_t7,
    check_t8,
    kappa,
    kappa_two_closed_form,
    reciprocal_ceiling,
    reciprocal_closed_system,
    symbolic_checks,
)


class TheoryCheckMixin:
    def assert_all_pass(self, checks):
        for check in checks:
            with self.subTest(tag=check.tag, name=check.name):
                self.assertTrue(check.passed, f"{check.tag}: {check.detail}")


class TestExponentMap(TheoryCheckMixin, unittest.TestCase):
    def test_symbolic_properties(self):
        self.assert_all_pass(symbolic_checks())

    def test_regular_domain_closed_form(self):
        """Proposition 2: A_S^reg = ((S-2)/(2(S-1)), 1]."""
        for order in range(2, 20):
            threshold = (order - 2) / (2.0 * (order - 1))
            self.assertAlmostEqual(regular_alpha_floor(order), threshold, places=12)
            self.assertGreater(exponent(order, threshold + 1e-6), 0.5)
            if threshold > 0.0:
                self.assertLess(exponent(order, threshold - 1e-6), 0.5)

    def test_thresholds_increase_and_stay_below_one_half(self):
        thresholds = [(i - 2) / (2.0 * (i - 1)) for i in range(2, 60)]
        self.assertTrue(all(b > a for a, b in zip(thresholds[:-1], thresholds[1:])))
        self.assertTrue(all(t < 0.5 for t in thresholds))

    def test_configured_feasible_floor_is_admissible_only_for_low_orders(self):
        """The frozen config floor of 0.15 is legal for S=2,3 and illegal for S>=4."""
        configured = 0.15
        self.assertGreater(configured, (2 - 2) / (2.0 * (2 - 1)))
        self.assertLess(configured, (4 - 2) / (2.0 * (4 - 1)))


class TestNesting(TheoryCheckMixin, unittest.TestCase):
    def test_t1(self):
        self.assert_all_pass(check_t1())


class TestReflection(TheoryCheckMixin, unittest.TestCase):
    def test_t2(self):
        self.assert_all_pass(check_t2())


class TestSchur(TheoryCheckMixin, unittest.TestCase):
    def test_t3(self):
        self.assert_all_pass(check_t3())

    def test_strict_gain_requires_nonzero_residual_sensitivity(self):
        """T3 (3.2): asymmetry alone is not the criterion; b~ != 0 is."""
        moments = OneSidedMoments(standardized_aepd(0.30, 1.2, 3.0))
        system = two_sided_system(moments, 0.9, 0.4, order=2)
        anchor = float(system.b[0] ** 2 / system.F[0, 0])
        self.assertGreater(kappa(system), anchor)


class TestSymmetricNeutrality(TheoryCheckMixin, unittest.TestCase):
    def test_t4(self):
        self.assert_all_pass(check_t4())


class TestMidpointDegeneracy(TheoryCheckMixin, unittest.TestCase):
    def test_t5_t6(self):
        self.assert_all_pass(check_t5_t6())

    def test_historical_rank_formula_is_wrong_for_S_above_two(self):
        """The retired 2S-2 claim coincides with the truth only at S=2."""
        moments = OneSidedMoments(standardized_aepd(0.30, 1.2, 3.0))
        for order in (2, 3, 4, 5):
            raw = two_sided_system(moments, 0.5, 0.5, order=order, band=0.0)
            rank = int(np.linalg.matrix_rank(raw.F, tol=1e-9))
            self.assertEqual(rank, 2)
            if order > 2:
                self.assertNotEqual(rank, 2 * order - 2)


class TestGaussianNeutrality(TheoryCheckMixin, unittest.TestCase):
    def test_t7(self):
        self.assert_all_pass(check_t7())


class TestScaleInvariance(TheoryCheckMixin, unittest.TestCase):
    def test_t8(self):
        self.assert_all_pass(check_t8())


class TestIdentification(TheoryCheckMixin, unittest.TestCase):
    def test_t9_identification_radius(self):
        self.assert_all_pass(check_identification())


class TestDesignConstant(TheoryCheckMixin, unittest.TestCase):
    def test_lemma_10_2(self):
        self.assert_all_pass(check_design_constant())


class TestConditioningCeiling(TheoryCheckMixin, unittest.TestCase):
    """W1: the regular domain never empties, but the usable one does."""

    def test_w1(self):
        self.assert_all_pass(check_conditioning_ceiling())

    def test_regular_domain_never_empties(self):
        """The contrast W1 is about: formal regularity always survives."""
        for order in (2, 7, 20, 200):
            self.assertLess(regular_alpha_floor(order), 0.5)


class TestReciprocalClosure(TheoryCheckMixin, unittest.TestCase):
    """R1-R4/N1: the ``p`` and ``1/p`` extension is a *separate* family."""

    def test_r1_to_n1(self):
        self.assert_all_pass(check_reciprocal_closure())

    def test_ceiling_is_the_root_of_p_equals_two(self):
        for order in range(2, 25):
            self.assertAlmostEqual(exponent(order, reciprocal_ceiling(order)), 2.0, places=12)

    def test_window_collapses_onto_the_degeneracy(self):
        """The band where both p and 1/p are regular shrinks onto alpha = 1/2."""
        previous = None
        for order in (2, 3, 5, 10, 40, 200):
            floor, ceiling = regular_alpha_floor(order), reciprocal_ceiling(order)
            self.assertLess(floor, 0.5)
            self.assertGreater(ceiling, 0.5)
            width = ceiling - floor
            if previous is not None:
                self.assertLess(width, previous)
            previous = width
        self.assertLess(previous, 0.02)

    def test_criterion_is_invariant_under_the_involution(self):
        """R3: {p, 1/p} is an unordered set, so the control is 2-to-1."""
        moments = OneSidedMoments(standardized_aepd(0.30, 1.2, 3.0))
        for alpha in (0.10, 0.30, 0.70, 0.90):
            partner = 1.0 / exponent(2, alpha)
            direct = reciprocal_closed_system(moments, alpha, order=2)
            mirrored = build_system(
                moments,
                [
                    Component("linear", 1.0, 0, "xi"),
                    Component("signed", partner, 0, "p"),
                    Component("signed", 1.0 / partner, 0, "inv"),
                ],
            )
            self.assertAlmostEqual(
                variance_factor(direct), variance_factor(mirrored), places=10
            )


class TestSelectorStationarity(TheoryCheckMixin, unittest.TestCase):
    def test_s1(self):
        self.assert_all_pass(check_selector_stationarity())


class TestClosedForm(TheoryCheckMixin, unittest.TestCase):
    def test_cf1(self):
        self.assert_all_pass(check_cf1())

    def test_closed_form_g_is_bounded_by_one(self):
        """CF-1: g = 1/(1 + c2 * nonnegative increment) lies in (0, 1]."""
        moments = OneSidedMoments(standardized_aepd(0.30, 0.8, 3.0))
        for alpha_plus, alpha_minus in ((0.2, 0.95), (0.6, 0.6), (1.0, 0.25)):
            closed = kappa_two_closed_form(moments, alpha_plus, alpha_minus)
            self.assertGreater(closed["g"], 0.0)
            self.assertLessEqual(closed["g"], 1.0 + 1e-12)
            self.assertGreaterEqual(closed["increment"], -1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
