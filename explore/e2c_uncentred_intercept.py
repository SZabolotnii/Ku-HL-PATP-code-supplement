#!/usr/bin/env python3
"""E2c: the intercept lemma and the intercept price on an UNCENTRED design.

Background.  /proof-audit (2026-11-01) refuted two statements of the paper as
then written:

* Lemma "exact sample degeneracy of the intercept" claimed beta0_hat ==
  beta0_tilde in every design with an intercept.  Same-sample centring only
  gives sum_t psi_hat_t = 0; with an uncentred regressor (X'X)^-1 mixes the
  slope score into the intercept, so what stays frozen is the fitted value at
  the design mean, beta0 + xbar' beta_W.
* Corollary T11'' derived N Var(beta0_hat) -> c2 from that lemma.  For an
  intercept design Q^-1 dbar = e1, and T11''' gives
  Sigma_feas - Sigma_or = c2 (1 - g) e1 e1'  with  Sigma_or = Q^-1 / kappa,
  so the rank-one formula holds in general, but N Var(beta0_hat) = c2 only
  when Q = I.

Design d_t = (1, x_t + shift), x an equispaced grid on (-sqrt3, sqrt3), cell
A2L, production one-step (same-sample plug-ins).  Prints (a) the largest
|beta0_hat - beta0_tilde| and the largest change of the fitted value at the
design mean; (b) the empirical covariance of sqrt(N)(beta_hat - beta) against
Sigma_or + c2 (1 - g) e1 e1' (manuscript Lemma on the intercept and
Corollary T11'').

Usage:  python explore/e2c_uncentred_intercept.py --shift 1.5 --n 2000 --reps 4000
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
from hl_patp_core import OneSidedMoments, SampleOneSidedMoments, standardized_aepd, two_sided_components  # noqa: E402
from hl_patp_experiment import build_score_spec, draw_noise, score_values  # noqa: E402
from run_e2_coverage import frozen_controls  # noqa: E402
from run_mc_hl_patp import load_scenarios  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shift", type=float, default=1.5)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--reps", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20261101)
    a = ap.parse_args()

    config = json.loads((ROOT / "configs/linear_regression.json").read_text())
    order, limit = int(config["order"]), float(config["condition_limit"])
    sc = next(s for s in load_scenarios(config) if s["id"] == "A2L")
    alpha_p, alpha_m, _ = frozen_controls(sc, config, order)
    comps = two_sided_components(alpha_p, alpha_m, order)
    law = standardized_aepd(float(sc["tau"]), float(sc["p_left"]), float(sc["p_right"]))
    oracle = build_score_spec(OneSidedMoments(law), comps, limit)
    g, kappa = float(oracle.variance_factor), float(oracle.sensitivity)
    c2 = 1.0 / (g * kappa)

    x = np.linspace(-np.sqrt(3.0), np.sqrt(3.0), a.n) + a.shift
    X = np.column_stack([np.ones(a.n), x])
    Qi = np.linalg.inv(X.T @ X / a.n)
    sig_or = Qi / kappa
    pred = sig_or + c2 * (1 - g) * np.outer([1, 0], [1, 0])
    beta = np.array([1.0, 1.0])
    P = np.linalg.solve(X.T @ X, X.T)
    rng = np.random.default_rng(a.seed)
    err, d0, dmean = [], [], []
    for _ in range(a.reps):
        y = X @ beta + draw_noise(sc, a.n, rng.random(a.n))
        bt = P @ y
        r = y - X @ bt
        spec = build_score_spec(SampleOneSidedMoments(r), comps, limit)
        psi = score_values(r, spec)
        bh = bt + Qi @ (X.T @ psi / a.n) / spec.sensitivity
        err.append(np.sqrt(a.n) * (bh - beta))
        d0.append(bh[0] - bt[0])
        dmean.append((bh[0] + x.mean() * bh[1]) - (bt[0] + x.mean() * bt[1]))
    E = np.cov(np.asarray(err), rowvar=False)
    print(f"shift={a.shift} N={a.n} reps={a.reps} seed={a.seed} cell=A2L")
    print(f"g={g:.4f} c2={c2:.4f} (Q^-1)_11={Qi[0, 0]:.4f}")
    print(f"max |beta0_hat - beta0_tilde|               = {np.max(np.abs(d0)):.3e}")
    print(f"max |fitted value at design mean, change|   = {np.max(np.abs(dmean)):.3e}")
    print("empirical Cov sqrt(N)(beta_hat - beta):")
    print(np.round(E, 4))
    print("predicted Sigma_or + c2(1-g) e1 e1':")
    print(np.round(pred, 4))
    print("Sigma_or:")
    print(np.round(sig_or, 4))
    print(f"Monte Carlo SE of a variance entry ~ {np.sqrt(2 / a.reps):.3f} x entry")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
