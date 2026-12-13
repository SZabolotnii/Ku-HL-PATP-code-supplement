#!/usr/bin/env python3
"""E2: fixed-control feasible coverage under three nuisance regimes.

Tests two falsifiable predictions of the manuscript, Section 6.4:

* **P-COV** — the empirical sandwich is consistent for the slope but
  inconsistent for the intercept whenever the design carries an intercept
  column, because the same-sample score is centred on the same sample and the
  one-step intercept correction is identically zero (Lemma 10.1).  Nominal
  ``1-a`` intercept intervals should therefore cover only
  ``2*Phi(z_{1-a/2} * sqrt(g)) - 1``.
* **Cross-fitting Remark** — K-fold cross-fitting of the *centring moments*
  gives the same first-order correction as same-sample plug-in, so regime 3
  should behave like regime 1 and not like regime 2.

Controls are **frozen before the run** at the population-selected pair for each
scenario: this is the feasible-fixed claim level, not the adaptive one.  Only the nuisance moments are estimated.

This writes a new study id and never touches the frozen inherited artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from hl_patp_core import (  # noqa: E402
    OneSidedMoments,
    SampleOneSidedMoments,
    regular_alpha_floor,
    standardized_aepd,
    two_sided_components,
    two_sided_system,
    variance_factor,
)
from hl_patp_experiment import (  # noqa: E402
    build_score_spec,
    draw_noise,
    feasible_alpha_grid,
    score_values,
    select_mirror_grid,
)
from run_mc_linear_regression import fit_ols, fixed_design  # noqa: E402
from run_mc_hl_patp import load_scenarios  # noqa: E402

REGIMES = ("same_sample", "external_pilot", "cross_fit")
LEVELS = (0.90, 0.95)
K_FOLDS = 5


def frozen_controls(scenario: dict, config: dict, order: int) -> tuple[float, float, float]:
    """Population-selected controls, frozen before the Monte Carlo starts."""
    law = standardized_aepd(
        float(scenario["tau"]), float(scenario["p_left"]), float(scenario["p_right"])
    )
    moments = OneSidedMoments(law)
    floor = max(regular_alpha_floor(order), float(config["feasible_alpha_floor"]))
    grid = feasible_alpha_grid(float(config["alpha_step"]), floor)
    alpha_plus, alpha_minus, _ = select_mirror_grid(
        moments, grid, order, float(config["condition_limit"])
    )
    g = variance_factor(
        two_sided_system(moments, alpha_plus, alpha_minus, order=order),
        float(config["condition_limit"]),
    )
    return float(alpha_plus), float(alpha_minus), float(g)


def one_step_with_sandwich(
    observations: np.ndarray,
    design: np.ndarray,
    start: np.ndarray,
    psi: np.ndarray,
    sensitivity: float,
) -> tuple[np.ndarray, np.ndarray]:
    """One-step update plus the empirical sandwich ``A^-1 B A^-1 / N``."""
    n = design.shape[0]
    gram = design.T @ design
    correction = np.linalg.solve(gram, design.T @ psi) / sensitivity
    estimate = start + correction
    q_n = gram / n
    a_matrix = sensitivity * q_n
    b_matrix = (design * (psi**2)[:, None]).T @ design / n
    a_inv = np.linalg.inv(a_matrix)
    covariance = a_inv @ b_matrix @ a_inv / n
    return estimate, covariance


def run_replication(
    observations: np.ndarray,
    design: np.ndarray,
    components,
    limit: float,
    pilot_observations: np.ndarray,
    pilot_design: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, tuple[np.ndarray, np.ndarray] | None]:
    n = design.shape[0]
    start = fit_ols(observations, design)
    residuals = observations - design @ start
    out: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}

    # --- regime 1: same-sample residual plug-in ---------------------------
    spec = build_score_spec(SampleOneSidedMoments(residuals), components, limit)
    if spec.fallback or abs(spec.sensitivity) < 1e-12:
        out["same_sample"] = None
    else:
        psi = score_values(residuals, spec)
        out["same_sample"] = one_step_with_sandwich(
            observations, design, start, psi, spec.sensitivity
        )

    # --- regime 2: external pilot moments ---------------------------------
    pilot_start = fit_ols(pilot_observations, pilot_design)
    pilot_residuals = pilot_observations - pilot_design @ pilot_start
    pilot_spec = build_score_spec(SampleOneSidedMoments(pilot_residuals), components, limit)
    if pilot_spec.fallback or abs(pilot_spec.sensitivity) < 1e-12:
        out["external_pilot"] = None
    else:
        psi = score_values(residuals, pilot_spec)
        out["external_pilot"] = one_step_with_sandwich(
            observations, design, start, psi, pilot_spec.sensitivity
        )

    # --- regime 3: K-fold cross-fitted moments ----------------------------
    folds = np.array_split(rng.permutation(n), K_FOLDS)
    psi = np.empty(n)
    sensitivities = []
    failed = False
    for fold in folds:
        mask = np.ones(n, dtype=bool)
        mask[fold] = False
        fold_spec = build_score_spec(
            SampleOneSidedMoments(residuals[mask]), components, limit
        )
        if fold_spec.fallback or abs(fold_spec.sensitivity) < 1e-12:
            failed = True
            break
        psi[fold] = score_values(residuals[fold], fold_spec)
        sensitivities.append(fold_spec.sensitivity)
    if failed:
        out["cross_fit"] = None
    else:
        out["cross_fit"] = one_step_with_sandwich(
            observations, design, start, psi, float(np.mean(sensitivities))
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=1200)
    parser.add_argument("--sample-sizes", type=str, default="200,1000,4000")
    parser.add_argument(
        "--scenario",
        action="append",
        default=None,
        help="repeatable; replaces the default panel A0/A2L/A3L when given",
    )
    parser.add_argument("--pilot-ratio", type=float, default=1.0)
    parser.add_argument("--tag", default="e2_pilot")
    parser.add_argument("--seed", type=int, default=20260810)
    args = parser.parse_args()

    config = json.loads((ROOT / "configs/linear_regression.json").read_text())
    order = int(config["order"])
    limit = float(config["condition_limit"])
    beta_true = np.asarray(config["beta_true"], dtype=float)
    sizes = tuple(int(v) for v in args.sample_sizes.split(","))
    wanted = set(args.scenario or ["A0", "A2L", "A3L"])
    scenarios = [s for s in load_scenarios(config) if s["id"] in wanted]
    if not scenarios:
        parser.error("no scenario matched")

    rows: list[dict] = []
    for scenario in scenarios:
        alpha_plus, alpha_minus, g = frozen_controls(scenario, config, order)
        components = two_sided_components(alpha_plus, alpha_minus, order)
        print(
            f"{scenario['id']}: frozen controls=({alpha_plus:.2f}, {alpha_minus:.2f}) "
            f"g={g:.4f}",
            flush=True,
        )
        for size in sizes:
            started = time.perf_counter()
            design = fixed_design(size)
            clean = design @ beta_true
            pilot_size = max(20, int(round(args.pilot_ratio * size)))
            pilot_design = fixed_design(pilot_size)
            pilot_clean = pilot_design @ beta_true
            rng = np.random.default_rng([args.seed, size, hash(scenario["id"]) % 10_000])

            stats = {
                regime: {
                    "n": 0,
                    "errors": [],
                    "se": [],
                    "cover": {level: [0, 0] for level in LEVELS},
                }
                for regime in REGIMES
            }
            for _ in range(args.reps):
                observations = clean + draw_noise(scenario, size, rng.random(size))
                pilot_observations = pilot_clean + draw_noise(
                    scenario, pilot_size, rng.random(pilot_size)
                )
                result = run_replication(
                    observations, design, components, limit,
                    pilot_observations, pilot_design, rng,
                )
                for regime, value in result.items():
                    if value is None:
                        continue
                    estimate, covariance = value
                    error = estimate - beta_true
                    se = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
                    bucket = stats[regime]
                    bucket["n"] += 1
                    bucket["errors"].append(error)
                    bucket["se"].append(se)
                    for level in LEVELS:
                        z = sps.norm.ppf(0.5 + level / 2.0)
                        for j in (0, 1):
                            if abs(error[j]) <= z * se[j]:
                                bucket["cover"][level][j] += 1

            for regime in REGIMES:
                bucket = stats[regime]
                if bucket["n"] == 0:
                    continue
                errors = np.array(bucket["errors"])
                ses = np.array(bucket["se"])
                row = {
                    "scenario": scenario["id"],
                    "sample_size": size,
                    "regime": regime,
                    "replications": bucket["n"],
                    "g_theory": g,
                    "alpha_plus": alpha_plus,
                    "alpha_minus": alpha_minus,
                    "sd_beta0": float(errors[:, 0].std(ddof=1)),
                    "sd_beta1": float(errors[:, 1].std(ddof=1)),
                    "mean_se_beta0": float(ses[:, 0].mean()),
                    "mean_se_beta1": float(ses[:, 1].mean()),
                }
                for level in LEVELS:
                    tag = f"{int(level * 100)}"
                    for j, name in enumerate(("beta0", "beta1")):
                        cov = bucket["cover"][level][j] / bucket["n"]
                        row[f"coverage{tag}_{name}"] = cov
                        # Monte Carlo interval for the coverage itself
                        half = 1.96 * np.sqrt(max(cov * (1 - cov), 1e-12) / bucket["n"])
                        row[f"coverage{tag}_{name}_mc_lo"] = float(cov - half)
                        row[f"coverage{tag}_{name}_mc_hi"] = float(cov + half)
                    row[f"predicted_coverage{tag}_beta0"] = float(
                        2 * sps.norm.cdf(sps.norm.ppf(0.5 + level / 2.0) * np.sqrt(g)) - 1
                    )
                rows.append(row)
            print(
                f"  N={size:5d} done in {time.perf_counter() - started:.1f}s",
                flush=True,
            )

    out = ROOT / f"results/linear_regression_{args.tag}_coverage.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "study_id": f"hl_patp_e2_{args.tag}",
        "purpose": "fixed-control feasible coverage under three nuisance regimes",
        "predictions_under_test": {
            "P-COV": "intercept coverage = 2*Phi(z*sqrt(g))-1; slope coverage nominal",
            "cross_fitting_remark": "regime cross_fit behaves like same_sample, not like external_pilot",
        },
        "controls": "population-selected per scenario, frozen before the run",
        "regimes": list(REGIMES),
        "k_folds": K_FOLDS,
        "pilot_ratio": args.pilot_ratio,
        "replications": args.reps,
        "sample_sizes": list(sizes),
        "scenarios": sorted(wanted),
        "seed": args.seed,
        "sandwich": "A^-1 B A^-1 / N with A = kappa_hat * Q_N, B = N^-1 sum d d' psi^2",
    }
    (ROOT / f"results/linear_regression_{args.tag}_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {out.relative_to(ROOT)} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
