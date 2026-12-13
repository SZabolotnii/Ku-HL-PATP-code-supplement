"""Gates for the feasible HL-PATP layer (stages B and C).

The central check is :class:`TestPlugInSelfConsistency`: the analytic covariance
formulas driven by sample moments must reproduce the empirical covariance of the
evaluated basis columns *exactly*, for every pair of component kinds.  That ties
the population algebra and the residual evaluation together, so the two cannot
drift apart silently.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from scripts.hl_patp_core import (  # noqa: E402
    Component,
    OneSidedMoments,
    SampleOneSidedMoments,
    build_system,
    classical_pmm_components,
    evaluate_components,
    exponent,
    full_line_components,
    two_sided_components,
)
from scripts.hl_patp_experiment import (  # noqa: E402
    METHOD_ORDER,
    build_method_specs,
    build_oracle_specs,
    build_score_spec,
    feasible_alpha_grid,
    one_step_estimate,
    reflected_half,
    run_cell,
    score_values,
    select_mirror_entropy,
    select_mirror_grid,
    select_patp_grid,
)
from scripts.patp_experiment_core import (  # noqa: E402
    LOWER_BOUNDS,
    TRUE_THETA,
    UPPER_BOUNDS,
    signal,
    signal_design,
)

CONFIG = {
    "condition_limit": 1e8,
    "alpha_step": 0.05,
    "feasible_alpha_floor": 0.15,
    "fixed_alpha_plus": 0.45,
    "fixed_alpha_minus": 0.75,
    "free_exponent_min": 0.6,
    "free_exponent_max": 2.6,
    "free_exponent_step": 0.2,
}


def _skewed_residuals(size: int = 4000, seed: int = 11) -> np.ndarray:
    from scipy import stats

    rng = np.random.default_rng(seed)
    values = stats.skewnorm.rvs(5.0, size=size, random_state=rng)
    return values - values.mean()


ALL_KINDS = [
    Component("linear", 1.0, 0, "xi"),
    Component("half", 0.9275, +1, "plus"),
    Component("half", 1.4, -1, "minus"),
    Component("half", 0.7, +1, "plus2"),
    Component("signed", 1.3, 0, "signed"),
    Component("signed", 0.8, 0, "signed2"),
    Component("power", 2.0, 0, "power2"),
    Component("power", 3.0, 0, "power3"),
]


class TestPlugInSelfConsistency(unittest.TestCase):
    """Analytic F on sample moments == empirical covariance of the columns."""

    def setUp(self):
        self.residuals = _skewed_residuals()
        self.sample = SampleOneSidedMoments(self.residuals)

    def test_every_component_pair_agrees(self):
        system = build_system(self.sample, ALL_KINDS)
        columns = evaluate_components(self.sample.residuals, ALL_KINDS, system.means)
        n = self.sample.sample_size
        empirical = (columns @ columns.T) / n
        self.assertLess(
            np.max(np.abs(system.F - empirical)) / np.max(np.abs(system.F)),
            1e-10,
            msg="analytic covariance disagrees with the evaluated columns",
        )

    def test_columns_are_centred(self):
        system = build_system(self.sample, ALL_KINDS)
        columns = evaluate_components(self.sample.residuals, ALL_KINDS, system.means)
        self.assertLess(np.max(np.abs(columns.mean(axis=1))), 1e-10)

    def test_two_sided_basis_specifically(self):
        components = two_sided_components(0.4, 0.8, order=2)
        system = build_system(self.sample, components)
        columns = evaluate_components(self.sample.residuals, components, system.means)
        empirical = (columns @ columns.T) / self.sample.sample_size
        self.assertLess(np.max(np.abs(system.F - empirical)), 1e-11)

    def test_half_line_columns_have_disjoint_support(self):
        components = two_sided_components(0.4, 0.8, order=2)
        system = build_system(self.sample, components)
        raw = evaluate_components(self.sample.residuals, components, [0.0, 0.0, 0.0])
        self.assertAlmostEqual(float(raw[1] @ raw[2]), 0.0, places=12)


class TestSampleMomentConvergence(unittest.TestCase):
    def test_sample_moments_approach_population(self):
        from scipy import stats

        mean, var = stats.skewnorm.stats(5.0, moments="mv")
        sd = float(np.sqrt(var))
        law_pdf = lambda x: sd * stats.skewnorm.pdf(np.asarray(x) * sd + float(mean), 5.0)
        from scripts.hl_patp_core import NoiseLaw

        population = OneSidedMoments(NoiseLaw("sn5", law_pdf))
        rng = np.random.default_rng(3)
        draws = (stats.skewnorm.rvs(5.0, size=400_000, random_state=rng) - float(mean)) / sd
        sample = SampleOneSidedMoments(draws, center=False)
        for q in (0.7, 1.0, 1.9):
            for side in (+1, -1):
                self.assertAlmostEqual(
                    sample.nu(q, side), population.nu(q, side), places=2,
                    msg=f"q={q} side={side}",
                )

    def test_negative_order_regularity_flag(self):
        self.assertTrue(SampleOneSidedMoments.order_is_regular(-0.4))
        self.assertFalse(SampleOneSidedMoments.order_is_regular(-0.6))
        self.assertFalse(SampleOneSidedMoments.order_is_regular(-1.0))


class TestScoreSpec(unittest.TestCase):
    def setUp(self):
        self.sample = SampleOneSidedMoments(_skewed_residuals())

    def test_weights_solve_the_normal_system(self):
        components = two_sided_components(0.4, 0.8, order=2)
        spec = build_score_spec(self.sample, components, 1e8, 0.4, 0.8)
        self.assertFalse(spec.fallback)
        system = build_system(self.sample, components)
        self.assertLess(np.max(np.abs(system.F @ spec.weights - system.b)), 1e-8)

    def test_sensitivity_matches_weighted_b(self):
        components = two_sided_components(0.35, 0.9, order=2)
        spec = build_score_spec(self.sample, components, 1e8)
        system = build_system(self.sample, components)
        self.assertAlmostEqual(spec.sensitivity, float(spec.weights @ system.b), places=10)

    def test_score_has_zero_sample_mean(self):
        """Centred columns force the estimating function to be centred too."""
        components = two_sided_components(0.4, 0.8, order=2)
        spec = build_score_spec(self.sample, components, 1e8)
        psi = score_values(self.sample.residuals, spec)
        self.assertLess(abs(float(psi.mean())), 1e-9)

    def test_ill_conditioned_system_becomes_fallback(self):
        spec = build_score_spec(self.sample, two_sided_components(0.4, 0.8, order=2), 1.0)
        self.assertTrue(spec.fallback)
        self.assertEqual(spec.reason, "ill_conditioned")

    def test_fallback_spec_leaves_theta_untouched(self):
        t, envelope = signal_design(200)
        observations = signal(TRUE_THETA, t, envelope)
        spec = build_score_spec(self.sample, two_sided_components(0.4, 0.8, order=2), 1.0)
        theta, fallback, damping = one_step_estimate(
            observations, TRUE_THETA.copy(), t, envelope, spec
        )
        self.assertTrue(fallback)
        self.assertEqual(damping, 0.0)
        np.testing.assert_allclose(theta, TRUE_THETA)


class TestSelectionRules(unittest.TestCase):
    def setUp(self):
        self.sample = SampleOneSidedMoments(_skewed_residuals())
        self.grid = feasible_alpha_grid(0.05, 0.15)

    def test_feasible_grid_excludes_the_fractal_endpoint(self):
        self.assertGreaterEqual(float(self.grid.min()), 0.15 - 1e-12)
        for alpha in self.grid:
            self.assertGreater(exponent(2, alpha), 0.5)

    def test_grid_selection_returns_admissible_pair(self):
        ap, am, g = select_mirror_grid(self.sample, self.grid, 2, 1e8)
        self.assertIn(round(ap, 6), {round(float(a), 6) for a in self.grid})
        self.assertIn(round(am, 6), {round(float(a), 6) for a in self.grid})
        self.assertTrue(0.0 < g <= 1.0 + 1e-9)

    def test_grid_selection_is_no_worse_than_patp(self):
        _, g_hl = select_mirror_grid(self.sample, self.grid, 2, 1e8)[1:]
        _, g_patp = select_patp_grid(self.sample, self.grid, 2, 1e8)
        self.assertLessEqual(g_hl, g_patp + 1e-9)

    def test_reflected_half_is_symmetric(self):
        for side in (+1, -1):
            reflected = reflected_half(self.sample, side)
            for q in (0.7, 1.5, 2.0):
                self.assertAlmostEqual(reflected.sigma(q), 0.0, places=10)

    def test_entropy_rule_returns_grid_values(self):
        ap, am = select_mirror_entropy(self.sample, self.grid, 2, 1e8)
        allowed = {round(float(a), 6) for a in self.grid}
        self.assertIn(round(ap, 6), allowed)
        self.assertIn(round(am, 6), allowed)

    def test_entropy_rule_separates_halves_with_different_tail_exponents(self):
        """Separation is the point of the rule; it needs genuinely unequal tails.

        Exercised on an AEPD law whose tail exponents differ (1.2 against 3.0).
        The sample is deliberately large: on the light-tailed side the variance
        factor varies by under one per cent across the whole grid, so the
        argmin there is weakly identified and a moderate sample can collapse it
        onto a grid endpoint.  That flatness is a property of the rule worth
        reporting, not a defect of this assertion.
        """
        from aepd_core import standardized_aepd_rvs

        residuals = standardized_aepd_rvs(
            20_000, 0.5, 1.2, 3.0, rng=np.random.default_rng(17)
        )
        sample = SampleOneSidedMoments(residuals)
        ap, am = select_mirror_entropy(sample, self.grid, 2, 1e8)
        self.assertNotAlmostEqual(ap, am, places=6)
        self.assertGreater(ap, am, msg="light tail should sit above the heavy tail")


class TestMethodRegistry(unittest.TestCase):
    def setUp(self):
        from scripts.hl_patp_core import standardized_aepd

        self.law = standardized_aepd(0.3, 1.2, 3.0, name="AEPD-A3L")
        self.oracle_specs = build_oracle_specs(OneSidedMoments(self.law), CONFIG, 2)
        self.sample = SampleOneSidedMoments(_skewed_residuals())

    def test_all_methods_present(self):
        specs = build_method_specs(self.sample, self.oracle_specs, CONFIG, 2)
        for method in METHOD_ORDER:
            if method == "nls":
                continue
            self.assertIn(method, specs, msg=method)

    def test_oracle_specs_do_not_depend_on_the_sample(self):
        other = SampleOneSidedMoments(_skewed_residuals(seed=99))
        a = build_method_specs(self.sample, self.oracle_specs, CONFIG, 2)["mirror_oracle"]
        b = build_method_specs(other, self.oracle_specs, CONFIG, 2)["mirror_oracle"]
        np.testing.assert_allclose(a.weights, b.weights)

    def test_expectile_anchor_drops_the_linear_column(self):
        specs = build_method_specs(self.sample, self.oracle_specs, CONFIG, 2)
        spec = specs["mirror_expectile"]
        self.assertEqual(len(spec.components), 2)
        self.assertTrue(all(c.kind == "half" for c in spec.components))

    def test_fixed_controls_match_the_configuration(self):
        specs = build_method_specs(self.sample, self.oracle_specs, CONFIG, 2)
        self.assertAlmostEqual(specs["mirror_fixed"].alpha_plus, CONFIG["fixed_alpha_plus"])
        self.assertAlmostEqual(specs["mirror_fixed"].alpha_minus, CONFIG["fixed_alpha_minus"])


class TestCellRun(unittest.TestCase):
    def test_cell_produces_every_method_and_respects_bounds(self):
        task = {
            "sample_size": 200,
            "scenario": {"id": "A2L", "tau": 0.5, "p_left": 1.2, "p_right": 3.0},
            "config": CONFIG,
            "order": 2,
            "reps": 3,
            "seed": 5,
        }
        rows = run_cell(task)
        methods = {r["method"] for r in rows}
        self.assertEqual(methods, set(METHOD_ORDER))
        self.assertEqual(len(rows), 3 * len(METHOD_ORDER))
        for row in rows:
            self.assertTrue(np.isfinite(row["squared_error_trace"]))

    def test_uniforms_depend_only_on_size_and_replication(self):
        """CRN must not depend on the scenario, so cells stay paired across processes."""
        first = np.random.default_rng([5, 200, 0]).random(200)
        second = np.random.default_rng([5, 200, 0]).random(200)
        np.testing.assert_allclose(first, second)
        other = np.random.default_rng([5, 200, 1]).random(200)
        self.assertGreater(float(np.max(np.abs(first - other))), 1e-3)

    def test_mirror_pair_reflection_needs_complemented_uniforms(self):
        """The mirrored AEPD law is reached by ``u -> 1-u``, not by the same ``u``.

        Documents the exact reflection identity.  The study deliberately shares
        one uniform draw across all scenarios, which keeps comparisons paired but
        does *not* make mirrored scenarios exact reflections of one another.
        """
        from aepd_core import standardized_aepd_rvs

        uniforms = np.random.default_rng([5, 200, 0]).random(200)
        left = standardized_aepd_rvs(200, 0.3, 1.2, 3.0, probabilities=uniforms)
        reflected = standardized_aepd_rvs(200, 0.7, 3.0, 1.2, probabilities=1.0 - uniforms)
        self.assertLess(float(np.max(np.abs(left + reflected))), 1e-6)

        same_uniforms = standardized_aepd_rvs(200, 0.7, 3.0, 1.2, probabilities=uniforms)
        self.assertGreater(float(np.max(np.abs(left + same_uniforms))), 1e-3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
