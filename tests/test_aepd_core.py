from __future__ import annotations

import unittest

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

from aepd_core import (
    aepd_cdf,
    aepd_moments,
    aepd_pdf,
    aepd_ppf,
    aepd_rvs,
    alpha_star,
    compute_risk_metrics,
    fit_aepd_mle,
)


class AEPDCoreTests(unittest.TestCase):
    def test_pdf_normalizes_for_multiple_parameter_sets(self) -> None:
        parameter_sets = [
            (0.0, 1.0, 0.5, 2.0, 2.0),
            (1.2, 0.7, 0.3, 1.1, 2.7),
            (-0.4, 1.8, 0.8, 0.6, 3.5),
        ]
        for parameters in parameter_sets:
            value = quad(lambda x: aepd_pdf(x, *parameters), -np.inf, np.inf, limit=400)[0]
            self.assertAlmostEqual(value, 1.0, places=9)

    def test_split_probability_and_continuity(self) -> None:
        mu, sigma, alpha, p1, p2 = 0.3, 1.7, 0.27, 0.8, 3.2
        self.assertAlmostEqual(aepd_cdf(mu, mu, sigma, alpha, p1, p2), alpha, places=14)
        a_star = alpha_star(alpha, p1, p2)
        left = aepd_pdf(mu - 1e-12, mu, sigma, alpha, p1, p2)
        right = aepd_pdf(mu + 1e-12, mu, sigma, alpha, p1, p2)
        self.assertAlmostEqual(left / right, 1.0, places=8)
        self.assertGreater(a_star, 0.0)
        self.assertLess(a_star, 1.0)

    def test_normal_special_case(self) -> None:
        x = np.linspace(-5.0, 5.0, 101)
        np.testing.assert_allclose(aepd_pdf(x), norm.pdf(x), rtol=2e-13, atol=2e-15)
        np.testing.assert_allclose(aepd_cdf(x), norm.cdf(x), rtol=2e-13, atol=2e-15)
        q = np.linspace(0.001, 0.999, 101)
        np.testing.assert_allclose(aepd_ppf(q), norm.ppf(q), rtol=2e-12, atol=2e-12)
        moments = aepd_moments()
        self.assertAlmostEqual(moments.mean, 0.0, places=14)
        self.assertAlmostEqual(moments.variance, 1.0, places=14)

    def test_cdf_ppf_round_trip_and_sequence_inputs(self) -> None:
        parameters = (0.4, 1.3, 0.32, 0.7, 2.4)
        probabilities = [1e-5, 0.01, 0.1, 0.32, 0.7, 0.99, 1.0 - 1e-5]
        quantiles = aepd_ppf(probabilities, *parameters)
        recovered = aepd_cdf(quantiles, *parameters)
        np.testing.assert_allclose(recovered, probabilities, rtol=2e-10, atol=2e-12)
        self.assertIsInstance(aepd_ppf(0.25, *parameters), float)
        self.assertIsInstance(aepd_cdf(0.0, *parameters), float)

    def test_normal_var_and_es(self) -> None:
        eta = 0.05
        value_at_risk, expected_shortfall = compute_risk_metrics(
            eta, 0.0, 1.0, 0.5, 2.0, 2.0
        )
        expected_var = norm.ppf(eta)
        expected_es = -norm.pdf(expected_var) / eta
        self.assertAlmostEqual(value_at_risk, expected_var, places=12)
        self.assertAlmostEqual(expected_shortfall, expected_es, places=11)

    def test_moments_match_monte_carlo(self) -> None:
        parameters = (0.2, 0.8, 0.35, 1.2, 2.3)
        exact = aepd_moments(*parameters)
        draws = aepd_rvs(300_000, *parameters, rng=np.random.default_rng(20260808))
        self.assertLess(abs(np.mean(draws) - exact.mean), 0.01)
        self.assertLess(abs(np.var(draws) - exact.variance), 0.02)

    def test_multistart_mle_returns_success(self) -> None:
        draws = aepd_rvs(600, rng=np.random.default_rng(20260809))
        result = fit_aepd_mle(draws)
        self.assertTrue(result.success)
        self.assertTrue(np.isfinite(result.fun))
        self.assertGreaterEqual(result.n_successful_starts, 1)


if __name__ == "__main__":
    unittest.main()
