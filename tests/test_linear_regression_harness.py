"""Regression gates for the primary simple-linear-regression harness."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from hl_patp_core import SampleOneSidedMoments, classical_pmm_components  # noqa: E402
from hl_patp_experiment import ScoreSpec, build_score_spec  # noqa: E402
from run_mc_linear_regression import (  # noqa: E402
    LINEAR_METHOD_ORDER,
    fit_ols,
    fixed_design,
    linear_one_step,
)


class TestFixedDesign(unittest.TestCase):
    def test_q_is_identity(self):
        for sample_size in (20, 51, 200, 1000):
            design = fixed_design(sample_size)
            q = design.T @ design / sample_size
            np.testing.assert_allclose(q, np.eye(2), atol=2e-15, rtol=0.0)

    def test_noiseless_ols_recovers_both_coefficients(self):
        design = fixed_design(101)
        beta = np.array([1.0, -0.75])
        np.testing.assert_allclose(fit_ols(design @ beta, design), beta, atol=1e-14)

    def test_registry_replaces_nls_by_ols(self):
        self.assertEqual(LINEAR_METHOD_ORDER[0], "ols")
        self.assertNotIn("nls", LINEAR_METHOD_ORDER)


class TestLinearOneStep(unittest.TestCase):
    def setUp(self):
        self.design = fixed_design(12)
        beta = np.array([1.0, 0.5])
        errors = np.array([-1.4, -0.9, -0.5, -0.3, -0.2, -0.1,
                           0.0, 0.1, 0.2, 0.5, 1.0, 2.0])
        self.observations = self.design @ beta + errors
        self.start = fit_ols(self.observations, self.design)
        residuals = self.observations - self.design @ self.start
        sample = SampleOneSidedMoments(residuals)
        self.spec = build_score_spec(sample, classical_pmm_components(2), 1e8)

    def test_feasible_same_sample_score_leaves_intercept_at_start(self):
        estimate, fallback, _ = linear_one_step(
            self.observations, self.design, self.start, self.spec
        )
        self.assertFalse(fallback)
        self.assertAlmostEqual(estimate[0], self.start[0], places=12)

    def test_explicit_fallback_returns_ols(self):
        invalid = ScoreSpec(
            components=(),
            means=(),
            weights=np.zeros(0),
            sensitivity=0.0,
            variance_factor=float("nan"),
            condition=float("inf"),
            fallback=True,
            reason="test",
        )
        estimate, fallback, correction_norm = linear_one_step(
            self.observations, self.design, self.start, invalid
        )
        self.assertTrue(fallback)
        self.assertEqual(correction_norm, 0.0)
        np.testing.assert_array_equal(estimate, self.start)


if __name__ == "__main__":
    unittest.main(verbosity=2)
