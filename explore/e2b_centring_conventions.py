#!/usr/bin/env python3
"""E2b: which nuisance constant holds off intercept designs (q < 1).

Background.  On a design with an intercept (q = 1) the OLS residuals have
sample mean zero exactly, so it does not matter whether the centring moments
are computed from the residuals as they are or after recentring them.  Off
q = 1 the two conventions differ at first order, and two formulas compete:

* T11''' assembled with Var(psi) = kappa, Cov(psi, xi) = 1 gives
  Sigma_feas - Sigma_or = c2 [g + q (1 - 2g)] M,   M = Q^-1 dbar dbar' Q^-1.
  Its derivation evaluates scores and centring moments on the SAME residuals.
* Theorem 1 of the K1 preprint (arXiv:2610.05511) gives
  Sigma_feas - Sigma_or = c2 (1 - g) M.
  Its Lemma on the centring moments recentres the residuals for the moments,
  while the score is applied to the raw residuals.

The production code (``SampleOneSidedMoments`` with ``center=True`` plus
``score_values(residuals, spec)``) is the second, "mixed" convention.  This
script runs the HL-PATP dictionary itself, no-intercept design d = (x, x^2)
on a uniform grid (q = 5/9), under three conventions:

  mixed       moments from recentred residuals, score at raw residuals
  raw         moments and score both from raw residuals -- NOT a clean
              convention: ``component_mean`` pins the linear anchor's mean to
              0, so the anchor stays uncentred while the half-line columns are
              centred on raw-residual means.  Reported, not used.
  recentred   moments and score both from recentred residuals

and prints the empirical Var of sqrt(N)(beta_hat - beta) against both
predictions (manuscript Remark on centring conventions, Section 6.3).

Output: results/e2b_centring_conventions.txt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from hl_patp_core import (  # noqa: E402
    OneSidedMoments,
    SampleOneSidedMoments,
    standardized_aepd,
    two_sided_components,
)
from hl_patp_experiment import build_score_spec, draw_noise, score_values  # noqa: E402
from run_e2_coverage import frozen_controls  # noqa: E402
from run_mc_hl_patp import load_scenarios  # noqa: E402

CONVENTIONS = ("mixed", "raw", "recentred")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="A2L")
    ap.add_argument("--size", type=int, default=3000)
    ap.add_argument("--reps", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20261031)
    ap.add_argument("--out", default=str(ROOT / "results/e2b_centring_conventions.txt"))
    args = ap.parse_args()

    config = json.loads((ROOT / "configs/linear_regression.json").read_text())
    order = int(config["order"])
    limit = float(config["condition_limit"])
    scenario = next(s for s in load_scenarios(config) if s["id"] == args.scenario)
    alpha_plus, alpha_minus, _ = frozen_controls(scenario, config, order)
    components = two_sided_components(alpha_plus, alpha_minus, order)

    law = standardized_aepd(
        float(scenario["tau"]), float(scenario["p_left"]), float(scenario["p_right"])
    )
    oracle = build_score_spec(OneSidedMoments(law), components, limit)
    g = float(oracle.variance_factor)
    kappa = float(oracle.sensitivity)
    c2 = 1.0 / (g * kappa)

    n = args.size
    x = np.linspace(-np.sqrt(3.0), np.sqrt(3.0), n)
    design = np.column_stack([x, x**2])  # no intercept column
    q_mat = design.T @ design / n
    q_inv = np.linalg.inv(q_mat)
    dbar = design.mean(0)
    q = float(dbar @ q_inv @ dbar)
    m_mat = np.outer(q_inv @ dbar, q_inv @ dbar)
    sigma_or = q_inv / kappa
    pred_t11 = sigma_or + c2 * (g + q * (1.0 - 2.0 * g)) * m_mat
    pred_k1 = sigma_or + c2 * (1.0 - g) * m_mat

    beta = np.array([1.0, 1.0])
    clean = design @ beta
    projector = np.linalg.solve(design.T @ design, design.T)
    rng = np.random.default_rng(args.seed)
    errors = {c: [] for c in CONVENTIONS}
    fallbacks = {c: 0 for c in CONVENTIONS}
    for _ in range(args.reps):
        y = clean + draw_noise(scenario, n, rng.random(n))
        start = projector @ y
        resid = y - design @ start
        centred = resid - resid.mean()
        plans = {
            "mixed": (SampleOneSidedMoments(resid, center=True), resid),
            "raw": (SampleOneSidedMoments(resid, center=False), resid),
            "recentred": (SampleOneSidedMoments(centred, center=False), centred),
        }
        for conv, (moments, at) in plans.items():
            spec = build_score_spec(moments, components, limit)
            if spec.fallback or abs(spec.sensitivity) < 1e-12:
                fallbacks[conv] += 1
                continue
            psi = score_values(at, spec)
            est = start + q_inv @ (design.T @ psi / n) / spec.sensitivity
            errors[conv].append(np.sqrt(n) * (est - beta))

    lines = [
        f"E2b centring conventions -- scenario {args.scenario}, controls "
        f"({alpha_plus:.2f}, {alpha_minus:.2f}), S={order}",
        f"design (x, x^2), x uniform grid on (-sqrt3, sqrt3), N={n}, reps={args.reps}, "
        f"seed={args.seed}",
        f"g={g:.4f} kappa={kappa:.4f} c2={c2:.4f} q={q:.4f} M22={m_mat[1, 1]:.4f}",
        f"oracle Sigma22={sigma_or[1, 1]:.4f}  T11''' pred={pred_t11[1, 1]:.4f}  "
        f"K1 pred={pred_k1[1, 1]:.4f}",
        "",
        "convention   n_ok   Sigma11 (oracle)      Sigma22   SE22    z vs T11'''  z vs K1",
    ]
    for conv in CONVENTIONS:
        arr = np.asarray(errors[conv])
        cov = np.cov(arr, rowvar=False)
        se22 = cov[1, 1] * np.sqrt(2.0 / (len(arr) - 1))
        lines.append(
            f"{conv:<11} {len(arr):5d}   {cov[0, 0]:.4f} ({sigma_or[0, 0]:.4f})   "
            f"{cov[1, 1]:.4f}  {se22:.4f}   {(cov[1, 1] - pred_t11[1, 1]) / se22:+6.2f}"
            f"      {(cov[1, 1] - pred_k1[1, 1]) / se22:+6.2f}"
        )
    lines.append(f"fallbacks: {fallbacks}")
    text = "\n".join(lines)
    print(text)
    Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
