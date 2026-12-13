"""Feasible estimators and Monte Carlo machinery for HL-PATP.

Implements stages B and C of ``Spec_HLPATP.md``.  Everything here is
*feasible* unless a name says ``oracle``: moments come from centred bounded-NLS
residuals, never from the true noise law.

The separation the specification demands is enforced structurally:

* oracle specs are built from :class:`hl_patp_core.OneSidedMoments`;
* feasible specs are built from :class:`hl_patp_core.SampleOneSidedMoments`;
* both flow through the same component description, so a feasible estimator can
  never accidentally read a population quantity.

Selection of the two controls has two variants, kept apart because their
uncertainty is not the same object: a grid search over the estimated variance
factor, and the entropy-style rule that calibrates each half independently by
reflecting it into a symmetric law.  The gap between them is the cost of
adaptation and is reported, not hidden.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
import warnings
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

try:
    from aepd_core import standardized_aepd_rvs
    from hl_patp_core import (
        DEGENERACY_BAND,
        Component,
        OneSidedMoments,
        SampleOneSidedMoments,
        build_system,
        classical_pmm_components,
        evaluate_components,
        exponent,
        full_line_components,
        regular_alpha_floor,
        two_sided_components,
    )
    from patp_experiment_core import (
        LOWER_BOUNDS,
        TRUE_THETA,
        UPPER_BOUNDS,
        fit_bounded_nls,
        signal,
        signal_design,
        signal_gradient,
    )
except ModuleNotFoundError:  # pragma: no cover - package-style imports in tests
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from aepd_core import standardized_aepd_rvs
    from hl_patp_core import (  # type: ignore
        DEGENERACY_BAND,
        Component,
        OneSidedMoments,
        SampleOneSidedMoments,
        build_system,
        classical_pmm_components,
        evaluate_components,
        exponent,
        full_line_components,
        regular_alpha_floor,
        two_sided_components,
    )
    from patp_experiment_core import (  # type: ignore
        LOWER_BOUNDS,
        TRUE_THETA,
        UPPER_BOUNDS,
        fit_bounded_nls,
        signal,
        signal_design,
        signal_gradient,
    )

PARAMETERS = ("A", "Omega", "Phi")


# --------------------------------------------------------------------------
# Score specification
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ScoreSpec:
    """A solved estimating system ready to be applied to residuals."""

    components: tuple[Component, ...]
    means: tuple[float, ...]
    weights: np.ndarray
    sensitivity: float
    variance_factor: float
    condition: float
    fallback: bool
    reason: str = ""
    alpha_plus: float = float("nan")
    alpha_minus: float = float("nan")
    diagnostics: dict = field(default_factory=dict)


def _invalid_spec(reason: str, alpha_plus=float("nan"), alpha_minus=float("nan")) -> ScoreSpec:
    return ScoreSpec(
        components=(),
        means=(),
        weights=np.zeros(0),
        sensitivity=0.0,
        variance_factor=float("nan"),
        condition=float("inf"),
        fallback=True,
        reason=reason,
        alpha_plus=alpha_plus,
        alpha_minus=alpha_minus,
    )


def build_score_spec(
    moments,
    components: Sequence[Component],
    condition_limit: float = 1e8,
    alpha_plus: float = float("nan"),
    alpha_minus: float = float("nan"),
    dropped_anchor: bool = False,
) -> ScoreSpec:
    """Solve ``F h = b`` after span-preserving column scaling.

    No ridge is applied.  A system that fails the condition gate is returned as
    a fallback spec with a recorded reason instead of being regularised, since a
    ridge would change the weights, the estimand and the theoretical ``g``.
    """
    try:
        system = build_system(moments, components, dropped_anchor=dropped_anchor)
    except (ValueError, ZeroDivisionError, FloatingPointError):
        return _invalid_spec("system_build_failed", alpha_plus, alpha_minus)

    F, b = system.F, system.b
    if not (np.all(np.isfinite(F)) and np.all(np.isfinite(b))):
        return _invalid_spec("nonfinite_moments", alpha_plus, alpha_minus)

    diagonal = np.diag(F)
    if np.any(diagonal <= 0.0):
        return _invalid_spec("nonpositive_variance", alpha_plus, alpha_minus)
    scale = np.sqrt(diagonal)
    Fs = F / np.outer(scale, scale)
    bs = b / scale
    condition = float(np.linalg.cond(Fs))
    if not np.isfinite(condition) or condition > condition_limit:
        return _invalid_spec("ill_conditioned", alpha_plus, alpha_minus)
    try:
        weights_scaled = np.linalg.solve(Fs, bs)
    except np.linalg.LinAlgError:
        return _invalid_spec("singular_system", alpha_plus, alpha_minus)
    weights = weights_scaled / scale
    if not np.all(np.isfinite(weights)):
        return _invalid_spec("nonfinite_weights", alpha_plus, alpha_minus)

    kappa = float(bs @ weights_scaled)
    if not np.isfinite(kappa) or kappa <= 0.0:
        return _invalid_spec("nonpositive_information", alpha_plus, alpha_minus)
    sensitivity = float(weights @ b)
    if not np.isfinite(sensitivity) or abs(sensitivity) < 1e-12:
        return _invalid_spec("vanishing_sensitivity", alpha_plus, alpha_minus)

    return ScoreSpec(
        components=tuple(system.components),
        means=tuple(system.means),
        weights=weights,
        sensitivity=sensitivity,
        variance_factor=1.0 / (system.c2 * kappa),
        condition=condition,
        fallback=False,
        alpha_plus=alpha_plus,
        alpha_minus=alpha_minus,
        diagnostics={"kappa": kappa, "dimension": system.dimension},
    )


def score_values(residuals: np.ndarray, spec: ScoreSpec) -> np.ndarray:
    matrix = evaluate_components(residuals, spec.components, spec.means)
    return spec.weights @ matrix


# --------------------------------------------------------------------------
# Selection rules
# --------------------------------------------------------------------------

def feasible_alpha_grid(step: float, floor: float, band: float = DEGENERACY_BAND) -> np.ndarray:
    """Controls that keep every derivative moment root-``N`` estimable.

    The fractal endpoint is excluded by ``floor`` (see specification 12.3 and
    15.5); the degenerate diagonal band is handled separately by the expectile
    anchor rather than by this grid.
    """
    grid = np.round(np.arange(step, 1.0 + 1e-9, step), 6)
    return np.array([a for a in grid if a >= floor - 1e-12])


def select_mirror_grid(
    moments, grid, order: int, condition_limit: float
) -> tuple[float, float, float]:
    """Pick ``(alpha_plus, alpha_minus)`` minimising the estimated ``g``."""
    best = (float("nan"), float("nan"), float("inf"))
    for ap in grid:
        for am in grid:
            spec = build_score_spec(
                moments, two_sided_components(ap, am, order), condition_limit, ap, am
            )
            if spec.fallback:
                continue
            g = spec.variance_factor
            if np.isfinite(g) and 0.0 < g < best[2]:
                best = (float(ap), float(am), float(g))
    return best


def select_patp_grid(moments, grid, order: int, condition_limit: float) -> tuple[float, float]:
    best = (float("nan"), float("inf"))
    for a in grid:
        components = full_line_components([exponent(i, a) for i in range(2, order + 1)])
        spec = build_score_spec(moments, components, condition_limit)
        if spec.fallback:
            continue
        if np.isfinite(spec.variance_factor) and 0.0 < spec.variance_factor < best[1]:
            best = (float(a), float(spec.variance_factor))
    return best


def select_full_line_grid(moments, qgrid, condition_limit: float) -> tuple[tuple[float, ...], float]:
    """Equal-budget control: two freely tuned full-line signed exponents."""
    best: tuple[tuple[float, ...], float] = ((float("nan"), float("nan")), float("inf"))
    for i, q1 in enumerate(qgrid):
        for q2 in qgrid[i + 1 :]:
            spec = build_score_spec(moments, full_line_components([q1, q2]), condition_limit)
            if spec.fallback:
                continue
            if np.isfinite(spec.variance_factor) and 0.0 < spec.variance_factor < best[1]:
                best = ((float(q1), float(q2)), float(spec.variance_factor))
    return best


def reflected_half(sample: SampleOneSidedMoments, side: int) -> SampleOneSidedMoments:
    """Reflect one half of the residuals into a symmetric sample.

    The reflected law is symmetric by construction, so the parent one-parameter
    calibration applies to it directly.  This is what makes the entropy rule a
    reuse of the existing apparatus rather than a new criterion.
    """
    values = sample.residuals
    magnitudes = values[values > 0.0] if side > 0 else -values[values < 0.0]
    if magnitudes.size < 4:
        return SampleOneSidedMoments(np.array([-1.0, 1.0]), center=False)
    reflected = np.concatenate([magnitudes, -magnitudes])
    return SampleOneSidedMoments(reflected, center=False)


def select_mirror_entropy(
    sample: SampleOneSidedMoments, grid, order: int, condition_limit: float
) -> tuple[float, float]:
    """Calibrate each half independently on its reflected symmetric law."""
    alpha_plus, _ = select_patp_grid(reflected_half(sample, +1), grid, order, condition_limit)
    alpha_minus, _ = select_patp_grid(reflected_half(sample, -1), grid, order, condition_limit)
    return alpha_plus, alpha_minus


# --------------------------------------------------------------------------
# One-step estimation
# --------------------------------------------------------------------------

def estimating_score(theta, observations, t, envelope, spec: ScoreSpec) -> np.ndarray:
    residuals = observations - signal(theta, t, envelope)
    return signal_gradient(theta, t, envelope) @ score_values(residuals, spec)


def one_step_estimate(
    observations: np.ndarray,
    start_theta: np.ndarray,
    t: np.ndarray,
    envelope: np.ndarray,
    spec: ScoreSpec,
) -> tuple[np.ndarray, bool, float]:
    """Safeguarded one-step correction with damping and explicit NLS fallback."""
    if spec.fallback:
        return start_theta.copy(), True, 0.0
    residuals = observations - signal(start_theta, t, envelope)
    gradient = signal_gradient(start_theta, t, envelope)
    gram = gradient @ gradient.T
    psi = score_values(residuals, spec)
    if not np.all(np.isfinite(psi)):
        return start_theta.copy(), True, 0.0
    try:
        correction = np.linalg.solve(gram, gradient @ psi) / spec.sensitivity
    except np.linalg.LinAlgError:
        return start_theta.copy(), True, 0.0
    if not np.all(np.isfinite(correction)):
        return start_theta.copy(), True, 0.0

    base = float(np.linalg.norm(estimating_score(start_theta, observations, t, envelope, spec)))
    for damping in (1.0, 0.5, 0.25, 0.125, 0.0625):
        candidate = start_theta + damping * correction
        if np.any(candidate <= LOWER_BOUNDS) or np.any(candidate >= UPPER_BOUNDS):
            continue
        value = float(np.linalg.norm(estimating_score(candidate, observations, t, envelope, spec)))
        if value <= base * (1.0 - 1e-6 * damping) + 1e-12:
            return candidate, False, damping
    return start_theta.copy(), True, 0.0


# --------------------------------------------------------------------------
# Method registry
# --------------------------------------------------------------------------

def _grids(config: dict, order: int) -> tuple[np.ndarray, np.ndarray]:
    floor = max(regular_alpha_floor(order), float(config["feasible_alpha_floor"]))
    grid = feasible_alpha_grid(float(config["alpha_step"]), floor)
    qgrid = np.round(
        np.arange(
            float(config["free_exponent_min"]),
            float(config["free_exponent_max"]) + 1e-9,
            float(config["free_exponent_step"]),
        ),
        6,
    )
    return grid, qgrid


def build_oracle_specs(oracle: OneSidedMoments, config: dict, order: int) -> dict[str, ScoreSpec]:
    """Population-moment anchors.

    These depend only on the noise law, so they are built once per scenario
    rather than once per replication.
    """
    limit = float(config["condition_limit"])
    grid, _ = _grids(config, order)
    specs: dict[str, ScoreSpec] = {}
    ap, am, _ = select_mirror_grid(oracle, grid, order, limit)
    specs["mirror_oracle"] = (
        build_score_spec(oracle, two_sided_components(ap, am, order), limit, ap, am)
        if np.isfinite(ap)
        else _invalid_spec("oracle_selection_failed")
    )
    alpha, _ = select_patp_grid(oracle, grid, order, limit)
    specs["patp_oracle"] = (
        build_score_spec(
            oracle,
            full_line_components([exponent(i, alpha) for i in range(2, order + 1)]),
            limit,
            alpha,
            alpha,
        )
        if np.isfinite(alpha)
        else _invalid_spec("oracle_selection_failed")
    )
    return specs


def build_method_specs(
    sample: SampleOneSidedMoments,
    oracle_specs: dict[str, ScoreSpec],
    config: dict,
    order: int,
) -> dict[str, ScoreSpec]:
    """Every estimator evaluated on one replication, under common residuals."""
    limit = float(config["condition_limit"])
    grid, qgrid = _grids(config, order)
    specs: dict[str, ScoreSpec] = {}

    # --- classical baselines -------------------------------------------
    specs["pmm2_feasible"] = build_score_spec(sample, classical_pmm_components(2), limit)
    specs["pmm3_feasible"] = build_score_spec(sample, classical_pmm_components(3), limit)

    # --- one-parameter PATP --------------------------------------------
    alpha_patp, _ = select_patp_grid(sample, grid, order, limit)
    if np.isfinite(alpha_patp):
        components = full_line_components([exponent(i, alpha_patp) for i in range(2, order + 1)])
        spec = build_score_spec(sample, components, limit, alpha_patp, alpha_patp)
    else:
        spec = _invalid_spec("no_admissible_alpha")
    specs["patp_feasible"] = spec

    # --- HL-PATP: fixed controls ------------------------------------
    ap_fixed = float(config["fixed_alpha_plus"])
    am_fixed = float(config["fixed_alpha_minus"])
    specs["mirror_fixed"] = build_score_spec(
        sample, two_sided_components(ap_fixed, am_fixed, order), limit, ap_fixed, am_fixed
    )

    # --- HL-PATP: grid-selected -------------------------------------
    ap, am, _ = select_mirror_grid(sample, grid, order, limit)
    if np.isfinite(ap):
        specs["mirror_grid"] = build_score_spec(
            sample, two_sided_components(ap, am, order), limit, ap, am
        )
    else:
        specs["mirror_grid"] = _invalid_spec("no_admissible_pair")

    # --- HL-PATP: entropy-style rule --------------------------------
    ep, em = select_mirror_entropy(sample, grid, order, limit)
    if np.isfinite(ep) and np.isfinite(em):
        specs["mirror_entropy"] = build_score_spec(
            sample, two_sided_components(ep, em, order), limit, ep, em
        )
    else:
        specs["mirror_entropy"] = _invalid_spec("entropy_rule_failed")

    # --- HL-PATP: expectile anchor ----------------------------------
    specs["mirror_expectile"] = build_score_spec(
        sample,
        two_sided_components(0.5, 0.5, order, degenerate=True),
        limit,
        0.5,
        0.5,
        dropped_anchor=True,
    )

    # --- equal-budget full-line control ---------------------------------
    exps, _ = select_full_line_grid(sample, qgrid, limit)
    if np.all(np.isfinite(exps)):
        specs["fullline_free"] = build_score_spec(sample, full_line_components(list(exps)), limit)
    else:
        specs["fullline_free"] = _invalid_spec("no_admissible_exponents")

    # --- oracle anchors (prebuilt once per scenario) --------------------
    specs.update(oracle_specs)

    return specs


METHOD_ORDER = (
    "nls",
    "pmm2_feasible",
    "pmm3_feasible",
    "patp_feasible",
    "mirror_fixed",
    "mirror_grid",
    "mirror_entropy",
    "mirror_expectile",
    "fullline_free",
    "patp_oracle",
    "mirror_oracle",
)


# --------------------------------------------------------------------------
# Monte Carlo study
# --------------------------------------------------------------------------

def two_sided_cauchy(uniforms: np.ndarray, scale_left: float, scale_right: float) -> np.ndarray:
    """Two-piece Cauchy with independent left and right scales.

    Infinite variance is the point of this family: ``c_2`` does not exist, so
    the OLS-referenced variance factor, RMSE and PMM-relative efficiency are
    undefined by construction rather than merely large.  Results from this
    generator belong in the median-metric robustness panel only.
    """
    base = np.tan(np.pi * (np.asarray(uniforms, dtype=float) - 0.5))
    return np.where(base >= 0.0, scale_right * base, scale_left * base)


def draw_noise(scenario: dict, size: int, uniforms: np.ndarray) -> np.ndarray:
    if scenario.get("family", "aepd") == "cauchy2":
        return two_sided_cauchy(
            uniforms, float(scenario["scale_left"]), float(scenario["scale_right"])
        )
    return standardized_aepd_rvs(
        size,
        float(scenario["tau"]),
        float(scenario["p_left"]),
        float(scenario["p_right"]),
        probabilities=uniforms,
    )


def run_cell(task: dict) -> list[dict]:
    """All replications for one ``(sample_size, scenario)`` cell.

    Worker entry point for the process pool.  The scenario is passed as plain
    parameters and its population moments are rebuilt here, because the cached
    quadrature objects are not picklable.

    Common random numbers are preserved across processes: the uniforms depend
    only on ``(seed, sample_size, replication)``, never on the scenario, so every
    method and every scenario in a cell sees the same underlying draw and the
    comparisons stay paired.  Note that sharing one draw does *not* make
    mirror-paired scenarios exact reflections of each other -- that identity
    needs the complemented uniforms ``1 - u`` and is not used here.
    """
    from hl_patp_core import OneSidedMoments as _Moments
    from hl_patp_core import standardized_aepd as _law

    size = int(task["sample_size"])
    scenario = task["scenario"]
    config = task["config"]
    order = int(task["order"])
    reps = int(task["reps"])
    seed = int(task["seed"])

    if scenario.get("family", "aepd") == "cauchy2":
        # no finite second moment: an oracle anchor referenced to c_2 does not
        # exist for this family, so the panel runs without one
        oracle_specs = {
            "mirror_oracle": _invalid_spec("infinite_variance"),
            "patp_oracle": _invalid_spec("infinite_variance"),
        }
    else:
        law = _law(
            float(scenario["tau"]),
            float(scenario["p_left"]),
            float(scenario["p_right"]),
            name=f"AEPD-{scenario['id']}",
        )
        oracle_specs = build_oracle_specs(_Moments(law), config, order)

    t, envelope = signal_design(size)
    clean = signal(TRUE_THETA, t, envelope)
    rows: list[dict] = []

    for rep in range(reps):
        uniforms = np.random.default_rng([seed, size, rep]).random(size)
        errors = draw_noise(scenario, size, uniforms)
        observations = clean + errors
        started = time.perf_counter()
        fit = fit_bounded_nls(observations, t, envelope)
        nls_seconds = time.perf_counter() - started
        if not fit.success:
            rows.append(
                {
                    "scenario": scenario["id"],
                    "sample_size": size,
                    "replication": rep,
                    "method": "nls",
                    "nls_failed": 1,
                }
            )
            continue

        residuals = observations - signal(fit.theta, t, envelope)
        sample = SampleOneSidedMoments(residuals)
        specs = build_method_specs(sample, oracle_specs, config, order)

        for method in METHOD_ORDER:
            started = time.perf_counter()
            if method == "nls":
                theta, fallback, damping, spec = fit.theta, False, 0.0, None
            else:
                spec = specs[method]
                theta, fallback, damping = one_step_estimate(
                    observations, fit.theta, t, envelope, spec
                )
            seconds = time.perf_counter() - started
            error = theta - TRUE_THETA
            row = {
                "scenario": scenario["id"],
                "sample_size": size,
                "replication": rep,
                "method": method,
                "nls_failed": 0,
                "nls_bound_hit": int(fit.bound_hit),
                "fallback": int(fallback),
                "damping": float(damping),
                "seconds": float(seconds + (nls_seconds if method == "nls" else 0.0)),
            }
            for name, value in zip(PARAMETERS, error):
                row[f"error_{name}"] = float(value)
            row["squared_error_trace"] = float(error @ error)
            row["alpha_plus"] = float(spec.alpha_plus) if spec else float("nan")
            row["alpha_minus"] = float(spec.alpha_minus) if spec else float("nan")
            row["condition"] = float(spec.condition) if spec else float("nan")
            row["g_estimate"] = float(spec.variance_factor) if spec else float("nan")
            row["spec_reason"] = spec.reason if spec else ""
            rows.append(row)
    return rows


def run_study(
    scenarios: Sequence[dict],
    sample_sizes: Sequence[int],
    reps: int,
    seed: int,
    config: dict,
    order: int = 2,
    processes: int | None = None,
    progress: bool = True,
) -> list[dict]:
    """Paired Monte Carlo over the AEPD scenario family, parallel over cells."""
    keys = ("id", "family", "tau", "p_left", "p_right", "scale_left", "scale_right")
    tasks = [
        {
            "sample_size": size,
            "scenario": {k: scenario[k] for k in keys if k in scenario},
            "config": config,
            "order": order,
            "reps": reps,
            "seed": seed,
        }
        for size in sample_sizes
        for scenario in scenarios
    ]
    workers = processes if processes is not None else min(len(tasks), os.cpu_count() or 1)
    rows: list[dict] = []
    if workers <= 1:
        for index, task in enumerate(tasks, start=1):
            rows.extend(run_cell(task))
            if progress:
                print(f"    cell {index}/{len(tasks)} done", flush=True)
        return rows

    with mp.get_context("fork").Pool(workers) as pool:
        for index, cell_rows in enumerate(pool.imap_unordered(run_cell, tasks), start=1):
            rows.extend(cell_rows)
            if progress:
                print(f"    cell {index}/{len(tasks)} done", flush=True)
    rows.sort(key=lambda r: (r["scenario"], r["sample_size"], r["replication"], r["method"]))
    return rows


def _safe_nanmean(values) -> float:
    """``nanmean`` that returns ``nan`` for an all-``nan`` slice without warning."""
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    return float(finite.mean()) if finite.size else float("nan")


def _paired_ratio_ci(
    numerator: np.ndarray,
    denominator: np.ndarray,
    bootstrap_reps: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Percentile CI for a paired ratio of mean squared errors."""
    mask = np.isfinite(numerator) & np.isfinite(denominator)
    num, den = numerator[mask], denominator[mask]
    if num.size < 4 or den.mean() <= 0.0:
        return float("nan"), float("nan"), float("nan")
    point = float(num.mean() / den.mean())
    draws = np.empty(bootstrap_reps)
    n = num.size
    for index in range(bootstrap_reps):
        pick = rng.integers(0, n, n)
        denominator_mean = den[pick].mean()
        draws[index] = num[pick].mean() / denominator_mean if denominator_mean > 0 else np.nan
    finite = draws[np.isfinite(draws)]
    if finite.size < 2:
        return point, float("nan"), float("nan")
    low, high = np.percentile(finite, [2.5, 97.5])
    return point, float(low), float(high)


CATASTROPHIC_TRACE = 1.0


def summarise_median(
    rows: Sequence[dict], bootstrap_reps: int = 1000, seed: int = 7
) -> list[dict]:
    """Median-only summary for the infinite-variance robustness panel.

    Deliberately reports no RMSE, no variance factor and no PMM-relative
    efficiency: with ``c_2`` undefined those quantities are not merely large,
    they do not exist.  Comparisons use paired median ratios instead of means.
    """
    rng = np.random.default_rng(seed)
    usable = [r for r in rows if not r.get("nls_failed")]
    summary: list[dict] = []
    for scenario in sorted({r["scenario"] for r in usable}):
        for size in sorted({r["sample_size"] for r in usable}):
            cell = [r for r in usable if r["scenario"] == scenario and r["sample_size"] == size]
            if not cell:
                continue
            by_method: dict[str, list[dict]] = {}
            for row in cell:
                by_method.setdefault(row["method"], []).append(row)
            baseline = None
            if "nls" in by_method:
                ordered = sorted(by_method["nls"], key=lambda r: r["replication"])
                baseline = np.array([r["squared_error_trace"] for r in ordered])
            for method, method_rows in by_method.items():
                ordered = sorted(method_rows, key=lambda r: r["replication"])
                trace = np.array([r["squared_error_trace"] for r in ordered])
                record = {
                    "scenario": scenario,
                    "sample_size": size,
                    "method": method,
                    "replications": len(ordered),
                    "median_trace": float(np.median(trace)),
                    "catastrophic_rate": float(np.mean(trace > CATASTROPHIC_TRACE)),
                    "fallback_rate": float(np.mean([r["fallback"] for r in ordered])),
                }
                for name in PARAMETERS:
                    errors = np.array([r[f"error_{name}"] for r in ordered])
                    record[f"medae_{name}"] = float(np.median(np.abs(errors)))
                    q1, q3 = np.percentile(errors, [25, 75])
                    record[f"iqr_{name}"] = float(q3 - q1)
                    record[f"median_error_{name}"] = float(np.median(errors))
                if baseline is not None and baseline.size == trace.size:
                    point = float(np.median(trace) / np.median(baseline))
                    draws = np.empty(bootstrap_reps)
                    n = trace.size
                    for index in range(bootstrap_reps):
                        pick = rng.integers(0, n, n)
                        denominator = np.median(baseline[pick])
                        draws[index] = (
                            np.median(trace[pick]) / denominator if denominator > 0 else np.nan
                        )
                    finite = draws[np.isfinite(draws)]
                    low, high = (
                        np.percentile(finite, [2.5, 97.5])
                        if finite.size > 1
                        else (float("nan"), float("nan"))
                    )
                    record["median_trace_ratio_vs_nls"] = point
                    record["median_trace_ratio_vs_nls_lo"] = float(low)
                    record["median_trace_ratio_vs_nls_hi"] = float(high)
                summary.append(record)
    return summary


def summarise(rows: Sequence[dict], bootstrap_reps: int = 1000, seed: int = 7) -> list[dict]:
    """Per-cell metrics with paired bootstrap CIs against NLS, PMM2 and PATP."""
    rng = np.random.default_rng(seed)
    usable = [r for r in rows if not r.get("nls_failed")]
    scenarios = sorted({r["scenario"] for r in usable})
    sizes = sorted({r["sample_size"] for r in usable})
    summary: list[dict] = []

    for scenario in scenarios:
        for size in sizes:
            cell = [r for r in usable if r["scenario"] == scenario and r["sample_size"] == size]
            if not cell:
                continue
            by_method: dict[str, list[dict]] = {}
            for row in cell:
                by_method.setdefault(row["method"], []).append(row)
            reference = {}
            for name in ("nls", "pmm2_feasible", "patp_feasible"):
                if name in by_method:
                    ordered = sorted(by_method[name], key=lambda r: r["replication"])
                    reference[name] = np.array([r["squared_error_trace"] for r in ordered])

            for method, method_rows in by_method.items():
                ordered = sorted(method_rows, key=lambda r: r["replication"])
                trace = np.array([r["squared_error_trace"] for r in ordered])
                record = {
                    "scenario": scenario,
                    "sample_size": size,
                    "method": method,
                    "replications": len(ordered),
                    "trace_mse": float(np.mean(trace)),
                    "fallback_rate": float(np.mean([r["fallback"] for r in ordered])),
                    "mean_condition": _safe_nanmean(
                        [r.get("condition", np.nan) for r in ordered]
                    ),
                    "mean_g_estimate": _safe_nanmean(
                        [r.get("g_estimate", np.nan) for r in ordered]
                    ),
                    "mean_seconds": float(np.mean([r["seconds"] for r in ordered])),
                }
                for name in PARAMETERS:
                    errors = np.array([r[f"error_{name}"] for r in ordered])
                    record[f"bias_{name}"] = float(np.mean(errors))
                    record[f"variance_{name}"] = float(np.var(errors, ddof=1))
                    record[f"rmse_{name}"] = float(np.sqrt(np.mean(errors**2)))
                    record[f"medae_{name}"] = float(np.median(np.abs(errors)))
                for name in ("alpha_plus", "alpha_minus"):
                    values = np.array([r.get(name, np.nan) for r in ordered], dtype=float)
                    finite = values[np.isfinite(values)]
                    record[f"mean_{name}"] = float(finite.mean()) if finite.size else float("nan")
                    record[f"sd_{name}"] = (
                        float(finite.std(ddof=1)) if finite.size > 1 else float("nan")
                    )
                for name, base in reference.items():
                    if base.size != trace.size:
                        continue
                    point, low, high = _paired_ratio_ci(trace, base, bootstrap_reps, rng)
                    tag = name.replace("_feasible", "")
                    record[f"trace_mse_ratio_vs_{tag}"] = point
                    record[f"trace_mse_ratio_vs_{tag}_lo"] = low
                    record[f"trace_mse_ratio_vs_{tag}_hi"] = high
                    record[f"confirmed_better_than_{tag}"] = int(
                        np.isfinite(high) and high < 1.0 and np.isfinite(point) and point < 1.0
                    )
                summary.append(record)
    return summary
