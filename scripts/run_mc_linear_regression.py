#!/usr/bin/env python3
"""Primary Monte Carlo harness: simple linear regression with HL-PATP errors.

The model is ``y_i = beta_0 + beta_1 x_i + eps_i``.  The deterministic design
is centred and scaled so that ``N^{-1} X'X = I_2``.  This removes nonlinear
signal geometry from the comparison and makes the slope variance ratio directly
comparable with the scalar oracle factor ``g``.

The feasible score moments are estimated from the same OLS residuals.  Because
each score component is sample-centred, its intercept correction is identically
zero at the starting fit.  The slope is therefore the primary finite-sample
estimand; intercept inference requires external or cross-fitted nuisance moments
and is intentionally not claimed by this harness.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from hl_patp_core import OneSidedMoments, SampleOneSidedMoments, standardized_aepd
from hl_patp_experiment import (
    METHOD_ORDER,
    ScoreSpec,
    build_method_specs,
    build_oracle_specs,
    draw_noise,
    score_values,
)
from run_mc_hl_patp import load_scenarios


PARAMETERS = ("beta0", "beta1")
LINEAR_METHOD_ORDER = ("ols",) + tuple(method for method in METHOD_ORDER if method != "nls")
COMPARISON_BASELINES = (
    "ols",
    "pmm2_feasible",
    "pmm3_feasible",
    "patp_feasible",
    "fullline_free",
)


def fixed_design(sample_size: int) -> np.ndarray:
    """Return ``[1, x]`` with exact sample mean zero and second moment one."""
    if sample_size < 3:
        raise ValueError("sample_size must be at least 3")
    x = np.linspace(-1.0, 1.0, sample_size, dtype=float)
    x -= x.mean()
    x /= np.sqrt(np.mean(x**2))
    return np.column_stack((np.ones(sample_size), x))


def fit_ols(observations: np.ndarray, design: np.ndarray) -> np.ndarray:
    """Ordinary least squares for the full-rank two-column design."""
    beta, _, rank, _ = np.linalg.lstsq(design, observations, rcond=None)
    if rank != design.shape[1] or not np.all(np.isfinite(beta)):
        raise np.linalg.LinAlgError("linear design is not estimable")
    return beta


def linear_one_step(
    observations: np.ndarray,
    design: np.ndarray,
    start_beta: np.ndarray,
    spec: ScoreSpec,
) -> tuple[np.ndarray, bool, float]:
    """One-step estimating-function update from OLS.

    Returns ``(estimate, fallback, correction_norm)``.  No trimming, ridge, or
    hidden winsorisation is applied; nonfinite systems fall back explicitly.
    """
    if spec.fallback:
        return start_beta.copy(), True, 0.0
    residuals = observations - design @ start_beta
    psi = score_values(residuals, spec)
    if not np.all(np.isfinite(psi)) or abs(spec.sensitivity) < 1e-12:
        return start_beta.copy(), True, 0.0
    try:
        correction = np.linalg.solve(design.T @ design, design.T @ psi) / spec.sensitivity
    except np.linalg.LinAlgError:
        return start_beta.copy(), True, 0.0
    if not np.all(np.isfinite(correction)):
        return start_beta.copy(), True, 0.0
    return start_beta + correction, False, float(np.linalg.norm(correction))


def _scenario_payload(scenario: dict) -> dict:
    keys = ("id", "family", "tau", "p_left", "p_right", "scale_left", "scale_right")
    return {key: scenario[key] for key in keys if key in scenario}


def run_cell(task: dict) -> list[dict]:
    """Run one ``(scenario, N)`` cell using common random numbers."""
    scenario = task["scenario"]
    sample_size = int(task["sample_size"])
    reps = int(task["reps"])
    seed = int(task["seed"])
    config = task["config"]
    order = int(task["order"])
    beta_true = np.asarray(task["beta_true"], dtype=float)

    law = standardized_aepd(
        float(scenario["tau"]),
        float(scenario["p_left"]),
        float(scenario["p_right"]),
        name=f"AEPD-{scenario['id']}",
    )
    oracle_specs = build_oracle_specs(OneSidedMoments(law), config, order)
    design = fixed_design(sample_size)
    clean = design @ beta_true
    rows: list[dict] = []

    for replication in range(reps):
        uniforms = np.random.default_rng([seed, sample_size, replication]).random(sample_size)
        errors = draw_noise(scenario, sample_size, uniforms)
        observations = clean + errors
        start = time.perf_counter()
        beta_ols = fit_ols(observations, design)
        ols_seconds = time.perf_counter() - start
        residuals = observations - design @ beta_ols
        sample = SampleOneSidedMoments(residuals)
        specs = build_method_specs(sample, oracle_specs, config, order)

        for method in LINEAR_METHOD_ORDER:
            started = time.perf_counter()
            if method == "ols":
                beta = beta_ols
                fallback = False
                correction_norm = 0.0
                spec = None
            else:
                spec = specs[method]
                beta, fallback, correction_norm = linear_one_step(
                    observations, design, beta_ols, spec
                )
            seconds = time.perf_counter() - started
            error = beta - beta_true
            rows.append(
                {
                    "scenario": scenario["id"],
                    "sample_size": sample_size,
                    "replication": replication,
                    "method": method,
                    "fallback": int(fallback),
                    "seconds": float(seconds + (ols_seconds if method == "ols" else 0.0)),
                    "correction_norm": correction_norm,
                    "error_beta0": float(error[0]),
                    "error_beta1": float(error[1]),
                    "squared_error_trace": float(error @ error),
                    "alpha_plus": float(spec.alpha_plus) if spec else float("nan"),
                    "alpha_minus": float(spec.alpha_minus) if spec else float("nan"),
                    "condition": float(spec.condition) if spec else float("nan"),
                    "g_estimate": float(spec.variance_factor) if spec else float("nan"),
                    "spec_reason": spec.reason if spec else "",
                }
            )
    return rows


def run_study(
    scenarios: Sequence[dict],
    sample_sizes: Sequence[int],
    reps: int,
    seed: int,
    config: dict,
    processes: int | None = None,
    progress: bool = True,
) -> list[dict]:
    tasks = [
        {
            "scenario": _scenario_payload(scenario),
            "sample_size": int(sample_size),
            "reps": reps,
            "seed": seed,
            "config": config,
            "order": int(config["order"]),
            "beta_true": config["beta_true"],
        }
        for sample_size in sample_sizes
        for scenario in scenarios
    ]
    workers = processes if processes is not None else min(len(tasks), os.cpu_count() or 1)
    rows: list[dict] = []
    if workers <= 1:
        for index, task in enumerate(tasks, start=1):
            rows.extend(run_cell(task))
            if progress:
                print(f"    linear cell {index}/{len(tasks)} done", flush=True)
    else:
        with mp.get_context("fork").Pool(workers) as pool:
            for index, cell_rows in enumerate(pool.imap_unordered(run_cell, tasks), start=1):
                rows.extend(cell_rows)
                if progress:
                    print(f"    linear cell {index}/{len(tasks)} done", flush=True)
    rows.sort(key=lambda row: (
        row["scenario"], row["sample_size"], row["replication"], row["method"]
    ))
    return rows


def _paired_ratio_ci(
    numerator: np.ndarray,
    denominator: np.ndarray,
    bootstrap_reps: int,
    rng: np.random.Generator,
    statistic: str,
) -> tuple[float, float, float]:
    mask = np.isfinite(numerator) & np.isfinite(denominator)
    numerator = numerator[mask]
    denominator = denominator[mask]
    if numerator.size < 4:
        return float("nan"), float("nan"), float("nan")

    def value(a: np.ndarray, b: np.ndarray) -> float:
        if statistic == "mse":
            den = float(np.mean(b**2))
            return float(np.mean(a**2) / den) if den > 0.0 else float("nan")
        if statistic == "variance":
            den = float(np.var(b, ddof=1))
            return float(np.var(a, ddof=1) / den) if den > 0.0 else float("nan")
        raise ValueError(f"unknown statistic: {statistic}")

    point = value(numerator, denominator)
    draws = np.empty(bootstrap_reps)
    n = numerator.size
    for index in range(bootstrap_reps):
        selected = rng.integers(0, n, n)
        draws[index] = value(numerator[selected], denominator[selected])
    finite = draws[np.isfinite(draws)]
    if finite.size < 2:
        return point, float("nan"), float("nan")
    low, high = np.percentile(finite, [2.5, 97.5])
    return point, float(low), float(high)


def summarise(
    rows: Sequence[dict], bootstrap_reps: int = 1000, seed: int = 20260810
) -> list[dict]:
    """Summarise bias, full covariance, slope efficiency, and paired MSE ratios."""
    rng = np.random.default_rng(seed)
    summary: list[dict] = []
    scenarios = sorted({row["scenario"] for row in rows})
    sample_sizes = sorted({int(row["sample_size"]) for row in rows})
    for scenario in scenarios:
        for sample_size in sample_sizes:
            cell = [
                row for row in rows
                if row["scenario"] == scenario and int(row["sample_size"]) == sample_size
            ]
            by_method = {
                method: sorted(
                    (row for row in cell if row["method"] == method),
                    key=lambda row: row["replication"],
                )
                for method in LINEAR_METHOD_ORDER
            }
            by_method = {method: values for method, values in by_method.items() if values}
            references = {
                method: {
                    "beta1": np.asarray([row["error_beta1"] for row in values], dtype=float),
                    "trace": np.asarray(
                        [row["squared_error_trace"] for row in values], dtype=float
                    ),
                }
                for method, values in by_method.items()
                if method in COMPARISON_BASELINES
            }
            for method, method_rows in by_method.items():
                errors = np.asarray(
                    [[row["error_beta0"], row["error_beta1"]] for row in method_rows],
                    dtype=float,
                )
                covariance = np.cov(errors, rowvar=False, ddof=1)
                record = {
                    "scenario": scenario,
                    "sample_size": sample_size,
                    "method": method,
                    "replications": len(method_rows),
                    "bias_beta0": float(np.mean(errors[:, 0])),
                    "bias_beta1": float(np.mean(errors[:, 1])),
                    "variance_beta0": float(covariance[0, 0]),
                    "variance_beta1": float(covariance[1, 1]),
                    "covariance_beta0_beta1": float(covariance[0, 1]),
                    "trace_covariance": float(np.trace(covariance)),
                    "mse_beta0": float(np.mean(errors[:, 0] ** 2)),
                    "mse_beta1": float(np.mean(errors[:, 1] ** 2)),
                    "trace_mse": float(np.mean(np.sum(errors**2, axis=1))),
                    "fallback_rate": float(np.mean([row["fallback"] for row in method_rows])),
                    "mean_condition": float(np.nanmean(
                        [row.get("condition", np.nan) for row in method_rows]
                    )) if method != "ols" else float("nan"),
                    "mean_g_estimate": float(np.nanmean(
                        [row.get("g_estimate", np.nan) for row in method_rows]
                    )) if method != "ols" else float("nan"),
                }
                trace_error = np.sqrt(np.asarray(
                    [row["squared_error_trace"] for row in method_rows], dtype=float
                ))
                slope_error = errors[:, 1]
                for baseline, base in references.items():
                    tag = baseline.replace("_feasible", "")
                    for statistic, current, reference in (
                        ("slope_mse", slope_error, base["beta1"]),
                        ("slope_variance", slope_error, base["beta1"]),
                        ("trace_mse", trace_error, np.sqrt(base["trace"])),
                    ):
                        kind = "variance" if statistic == "slope_variance" else "mse"
                        point, low, high = _paired_ratio_ci(
                            current, reference, bootstrap_reps, rng, kind
                        )
                        record[f"{statistic}_ratio_vs_{tag}"] = point
                        record[f"{statistic}_ratio_vs_{tag}_lo"] = low
                        record[f"{statistic}_ratio_vs_{tag}_hi"] = high
                    upper = record[f"slope_mse_ratio_vs_{tag}_hi"]
                    record[f"confirmed_slope_mse_better_than_{tag}"] = int(
                        np.isfinite(upper) and upper < 1.0
                    )
                summary.append(record)
    return summary


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    if not rows:
        raise ValueError("refusing to write an empty result table")
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)


def parse_sizes(value: str) -> tuple[int, ...]:
    sizes = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not sizes or any(size < 20 for size in sizes):
        raise argparse.ArgumentTypeError("sample sizes must be integers >= 20")
    return sizes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--publication", action="store_true")
    parser.add_argument("--reps", type=int, default=None)
    parser.add_argument("--sample-sizes", type=parse_sizes, default=None)
    parser.add_argument("--scenario", action="append", default=[])
    parser.add_argument("--bootstrap-reps", type=int, default=None)
    parser.add_argument("--processes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument(
        "--force",
        action="store_true",
        help="allow replacement of an existing result set with the same tag",
    )
    args = parser.parse_args()
    if args.pilot and args.publication:
        parser.error("choose either --pilot or --publication")

    config = json.loads((ROOT / "configs/linear_regression.json").read_text())
    publication = bool(args.publication)
    reps = args.reps or (
        config["publication_reps"] if publication else config["pilot_reps"]
    )
    sample_sizes = args.sample_sizes or tuple(
        config["sample_sizes"] if publication else config["pilot_sample_sizes"]
    )
    bootstrap_reps = args.bootstrap_reps or (
        config["bootstrap_reps"] if publication else config["pilot_bootstrap_reps"]
    )
    seed = int(config["seed"] if args.seed is None else args.seed)
    scenarios = load_scenarios(config)
    if args.scenario:
        wanted = set(args.scenario)
        scenarios = [scenario for scenario in scenarios if scenario["id"] in wanted]
        if not scenarios:
            parser.error("no scenario matched --scenario")

    tag = args.tag or ("publication" if publication else "pilot")
    result_dir = ROOT / "results"
    result_dir.mkdir(exist_ok=True)
    stem = f"linear_regression_{tag}"
    replication_path = result_dir / f"{stem}_replications.csv"
    summary_path = result_dir / f"{stem}_summary.csv"
    metadata_path = result_dir / f"{stem}_metadata.json"
    existing = [path for path in (replication_path, summary_path, metadata_path) if path.exists()]
    if existing and not args.force:
        names = ", ".join(str(path.relative_to(ROOT)) for path in existing)
        parser.error(f"result set already exists ({names}); use a new --tag or --force")

    print(
        f"Linear-regression {'publication' if publication else 'pilot'} run: "
        f"{len(scenarios)} scenarios, N={list(sample_sizes)}, reps={reps}",
        flush=True,
    )
    rows = run_study(
        scenarios,
        sample_sizes,
        reps,
        seed,
        config,
        processes=args.processes,
    )
    summary = summarise(rows, bootstrap_reps=bootstrap_reps, seed=seed + 1)
    write_csv(replication_path, rows)
    write_csv(summary_path, summary)

    design_checks = {}
    for sample_size in sample_sizes:
        design = fixed_design(int(sample_size))
        design_checks[str(sample_size)] = {
            "mean_x": float(np.mean(design[:, 1])),
            "mean_x2": float(np.mean(design[:, 1] ** 2)),
            "max_abs_q_minus_identity": float(
                np.max(np.abs(design.T @ design / sample_size - np.eye(2)))
            ),
        }
    metadata = {
        "study_id": config["study_id"],
        "tag": tag,
        "stage": "publication" if publication else "pilot",
        "model": "y_i = beta_0 + beta_1 x_i + epsilon_i",
        "beta_true": config["beta_true"],
        "design": config["design"],
        "primary_estimand": "beta_1",
        "intercept_boundary": (
            "same-sample centred feasible scores have zero intercept correction; "
            "external or cross-fitted nuisance centring is required for a full intercept claim"
        ),
        "sample_sizes": list(sample_sizes),
        "replications": reps,
        "bootstrap_replications": bootstrap_reps,
        "seed": seed,
        "scenarios": [scenario["id"] for scenario in scenarios],
        "methods": list(LINEAR_METHOD_ORDER),
        "design_checks": design_checks,
        "coverage_status": "not implemented; belongs to the fixed-feasible E2 gate",
        "mle_status": "not implemented in this harness",
        "artifacts": [
            str(replication_path.relative_to(ROOT)),
            str(summary_path.relative_to(ROOT)),
        ],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {replication_path.relative_to(ROOT)} ({len(rows)} rows)")
    print(f"wrote {summary_path.relative_to(ROOT)} ({len(summary)} rows)")
    print(f"wrote {metadata_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
