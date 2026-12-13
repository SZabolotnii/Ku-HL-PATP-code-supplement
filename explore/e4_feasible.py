"""E4c: the equal-budget ladder-vs-shift ablation at the FEASIBLE level.

Tag `E4c`. `E4a`/`E4b` (explore/e4_ladder_vs_shift.py) settled the ladder-vs-shift question at
the oracle level and left one caveat standing: "under estimation the free kink
must be estimated, and its cost is not accounted for". This script is that
missing level, and it is also the first direct paired comparison against the
AEPD MLE score, so it carries `C13` and `C14` together.

Protocol (feasible fixed; the adaptive layer stays HOLD).

  Model    y = b0 + b1 x with the primary harness design (Q_N = I_2 exactly),
           common random numbers, every estimator a one-step update from the
           shared OLS start. The estimand is the slope b1 (Lemma 10.1: the
           same-sample intercept correction is identically zero).
  Panel    the nine frozen AEPD scenarios of configs/aepd_patp_s2.json.
  Controls frozen at their POPULATION argmin per scenario and variant, so no
           per-replication exponent search happens anywhere and every variant
           gets the same (zero) search budget at estimation time. The kink is
           the deliberate exception: `*_hat` variants estimate it per
           replication by the half-sample mode (n^{-1/3}; rule `C37` says the
           plug-in is asymptotically free exactly where g(k) is quadratic at
           an interior minimum -- `E5b`/`E5c` predict where that fails).

Variants and their budgets (nothing is equal for free; the ledger is printed):

  ols        reference
  pmm2/pmm3  classical integer-power PMM, 2/3 columns, no controls
  aepd_mle   AEPD location score with all FIVE parameters (mu, sigma, tau,
             p_left, p_right) refitted per replication by MLE on the OLS
             residuals: the prior-art structure (free kink mu-hat plus a free
             exponent per half-line), and the strongest competitor per `E4b`
  base_s2    HL-PATP S=2, split at 0, population controls        (3 columns)
  ladder_s3  HL-PATP S=3, split at 0, population controls        (5 columns)
  shift_pop  HL-PATP S=2, split at the population-optimal kink   (3 columns)
             -- the oracle-kink reference isolating the dictionary effect
  shift_hat  HL-PATP S=2, split at the HSM mode estimate; alphas frozen at
             the population argmin GIVEN the population-mode kink
  both_hat   HL-PATP S=3, split at the HSM mode estimate; alphas likewise

All HL variants (kinked or not) run through one shared system builder with the
same scaling, the same condition gate (1e8, as the harness) and the same
explicit fallback-to-OLS; a start-up self-check verifies that at k = 0 the
builder reproduces `build_score_spec` exactly, which is the span-equivalence
audit E4 requires. Population targets are printed next to realized ratios.

Output: human-readable report on stdout (redirect to results/), machine
summary CSV next to it. Progress goes to stderr.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mproc
import sys
import time
from pathlib import Path

import numpy as np
from scipy import integrate

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from aepd_core import (  # noqa: E402
    aepd_logpdf,
    aepd_moments,
    alpha_star,
    fit_aepd_mle,
    standardized_aepd_rvs,
)
from hl_patp_core import (  # noqa: E402
    OneSidedMoments,
    SampleOneSidedMoments,
    classical_pmm_components,
    exponent,
    regular_alpha_floor,
    standardized_aepd,
    two_sided_system,
    variance_factor,
)
from hl_patp_experiment import build_score_spec, feasible_alpha_grid, score_values  # noqa: E402
from run_mc_linear_regression import fixed_design, fit_ols  # noqa: E402

SEED = 20260814
ALPHA_STEP = 0.05
ALPHA_FLOOR = 0.15          # harness value; legal for S = 2, 3 only
COND_LIMIT = 1e8            # same gate as configs/linear_regression.json
KINK_HALF_WIDTH = 0.8       # the E4a kink grid, reused verbatim
KINK_POINTS = 9
BETA_TRUE = np.array([1.0, 1.0])

METHODS = (
    "ols", "pmm2", "pmm3", "aepd_mle",
    "base_s2", "ladder_s3", "shift_pop", "shift_hat", "both_hat",
)
HL_VARIANTS = ("base_s2", "ladder_s3", "shift_pop", "shift_hat", "both_hat")

BUDGET_LEDGER = (
    ("ols",       "--",        "--",                 "--"),
    ("pmm2",      "2",         "none",               "integer moments m2, m3"),
    ("pmm3",      "3",         "none",               "integer moments up to m6"),
    ("aepd_mle",  "score",     "5 MLE params/rep",   "mu, sigma, tau, pL, pR refit each replication"),
    ("base_s2",   "3",         "none",               "alphas frozen at population argmin, k = 0"),
    ("ladder_s3", "5",         "none",               "alphas frozen at population argmin, k = 0"),
    ("shift_pop", "3",         "none",               "alphas AND kink frozen at population argmin"),
    ("shift_hat", "3",         "1 (HSM kink)/rep",   "alphas frozen at population argmin given mode kink"),
    ("both_hat",  "5",         "1 (HSM kink)/rep",   "alphas frozen at population argmin given mode kink"),
)


# --------------------------------------------------------------------------
# shared HL system assembly (population and sample use the same formulas)
# --------------------------------------------------------------------------

def hl_alpha_grid(order: int) -> list[float]:
    """Harness alpha grid, additionally requiring strict root-N regularity."""
    floor = max(regular_alpha_floor(order), ALPHA_FLOOR)
    grid = feasible_alpha_grid(ALPHA_STEP, floor)
    return [
        float(a) for a in grid
        if min(exponent(i, float(a)) for i in range(2, order + 1)) > 0.5 + 1e-9
    ]


def assemble_hl(nu, c2_full: float, k: float, exps_p, exps_m):
    """(F, b, means) for z = (xi, phi_2^+..phi_S^+, phi_2^-..phi_S^-) split at k.

    ``nu(q, side)`` are one-sided moments of u = xi - k; ``c2_full`` is E[xi^2]
    of the untranslated residual. The linear anchor stays xi (mean zero), so
    with xi = u + k the linear cross terms carry the k-corrections; this is the
    same assembly as the mpmath oracle in `aepd_prior_art_ceiling.system`.
    """
    dim = 1 + len(exps_p) + len(exps_m)
    F = np.empty((dim, dim))
    b = np.empty(dim)
    mean_p = [nu(p, +1) for p in exps_p]
    mean_m = [nu(q, -1) for q in exps_m]
    F[0, 0] = c2_full
    b[0] = 1.0
    off = 1 + len(exps_p)
    for i, p in enumerate(exps_p):
        F[0, 1 + i] = F[1 + i, 0] = nu(p + 1.0, +1) + k * mean_p[i]
        b[1 + i] = p * nu(p - 1.0, +1)
    for j, q in enumerate(exps_m):
        F[0, off + j] = F[off + j, 0] = nu(q + 1.0, -1) - k * mean_m[j]
        b[off + j] = q * nu(q - 1.0, -1)
    for i, p in enumerate(exps_p):
        for l in range(i, len(exps_p)):
            raw = nu(p + exps_p[l], +1)
            F[1 + i, 1 + l] = F[1 + l, 1 + i] = raw - mean_p[i] * mean_p[l]
    for j, q in enumerate(exps_m):
        for l in range(j, len(exps_m)):
            raw = nu(q + exps_m[l], -1)
            F[off + j, off + l] = F[off + l, off + j] = raw - mean_m[j] * mean_m[l]
    for i in range(len(exps_p)):
        for j in range(len(exps_m)):
            F[1 + i, off + j] = F[off + j, 1 + i] = mean_p[i] * mean_m[j]
    return F, b, mean_p, mean_m


def solve_gated(F: np.ndarray, b: np.ndarray, c2_full: float, limit: float):
    """Scaled solve with the harness condition gate; None means fallback."""
    if not (np.all(np.isfinite(F)) and np.all(np.isfinite(b))):
        return None
    diagonal = np.diag(F)
    if np.any(diagonal <= 0.0):
        return None
    scale = np.sqrt(diagonal)
    Fs = F / np.outer(scale, scale)
    bs = b / scale
    cond = float(np.linalg.cond(Fs))
    if not np.isfinite(cond) or cond > limit:
        return None
    try:
        ws = np.linalg.solve(Fs, bs)
    except np.linalg.LinAlgError:
        return None
    weights = ws / scale
    kappa = float(bs @ ws)
    sens = float(weights @ b)
    if not np.all(np.isfinite(weights)) or kappa <= 0.0 or abs(sens) < 1e-12:
        return None
    return {
        "weights": weights,
        "sensitivity": sens,
        "g": 1.0 / (c2_full * kappa),
        "condition": cond,
    }


# --------------------------------------------------------------------------
# population layer: shifted one-sided moments and frozen controls
# --------------------------------------------------------------------------

def make_pop_nu(pdf, k: float, kink_xi: float):
    """Population nu(q, side) of u = xi - k with explicit breakpoints.

    The AEPD density has a branch kink at xi = kink_xi; it is inserted as an
    integration node together with a near-zero ladder for fractional orders.
    """
    cache: dict[tuple[float, int], float] = {}
    base_knots = [0.0, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0, 2.0, 5.0, 20.0, 60.0, 200.0]

    def nu(q: float, side: int) -> float:
        key = (round(float(q), 12), 1 if side > 0 else -1)
        if key in cache:
            return cache[key]
        sgn = 1.0 if side > 0 else -1.0
        break_u = sgn * (kink_xi - k)
        knots = sorted(set(base_knots) | ({break_u} if 0.0 < break_u < 200.0 else set()))
        total = 0.0
        for lo, hi in zip(knots[:-1], knots[1:]):
            value, _ = integrate.quad(
                lambda u: u**q * pdf(k + sgn * u), lo, hi,
                limit=200, epsabs=1e-12, epsrel=1e-10,
            )
            total += value
        cache[key] = float(total)
        return cache[key]

    return nu


def kink_candidates(mode_xi: float) -> list[float]:
    lo, hi = mode_xi - KINK_HALF_WIDTH, mode_xi + KINK_HALF_WIDTH
    pts = [lo + (hi - lo) * i / (KINK_POINTS - 1) for i in range(KINK_POINTS)]
    return sorted({round(p, 10) for p in pts} | {0.0, round(mode_xi, 10)})


def pop_best(pdf, mode_xi: float, order: int, kinks) -> dict | None:
    """Population argmin of g over the alpha grid (and the given kinks)."""
    grid = hl_alpha_grid(order)
    best = None
    for k in kinks:
        nu = make_pop_nu(pdf, float(k), mode_xi)
        for ap in grid:
            exps_p = [exponent(i, ap) for i in range(2, order + 1)]
            for am in grid:
                exps_m = [exponent(i, am) for i in range(2, order + 1)]
                F, b, _, _ = assemble_hl(nu, 1.0, float(k), exps_p, exps_m)
                sol = solve_gated(F, b, 1.0, COND_LIMIT)
                if sol is None:
                    continue
                if best is None or sol["g"] < best["g"]:
                    best = {
                        "g": sol["g"], "alpha_plus": ap, "alpha_minus": am,
                        "kink": float(k), "condition": sol["condition"],
                    }
    return best


def freeze_scenario(scenario: dict) -> dict:
    """Population-frozen controls for every HL variant of one scenario."""
    tau, pl, pr = float(scenario["tau"]), float(scenario["p_left"]), float(scenario["p_right"])
    stats = aepd_moments(0.0, 1.0, tau, pl, pr)
    mode_xi = float(-stats.mean / np.sqrt(stats.variance))
    pdf = standardized_aepd(tau, pl, pr).pdf
    frozen = {
        "id": scenario["id"], "mode_xi": mode_xi,
        "base_s2": pop_best(pdf, mode_xi, 2, [0.0]),
        "ladder_s3": pop_best(pdf, mode_xi, 3, [0.0]),
        "shift_pop": pop_best(pdf, mode_xi, 2, kink_candidates(mode_xi)),
        "shift_hat": pop_best(pdf, mode_xi, 2, [mode_xi]),
        "both_hat": pop_best(pdf, mode_xi, 3, [mode_xi]),
    }
    return frozen


# --------------------------------------------------------------------------
# feasible layer
# --------------------------------------------------------------------------

def half_sample_mode(values: np.ndarray) -> float:
    """Robertson-Cryer half-sample mode, n^{-1/3}-consistent for the mode."""
    v = np.sort(np.asarray(values, dtype=float))
    while v.size > 3:
        h = v.size // 2 + v.size % 2
        spans = v[h - 1:] - v[: v.size - h + 1]
        i = int(np.argmin(spans))
        v = v[i:i + h]
    return float(v.mean())


def hl_feasible_spec(residuals: np.ndarray, k: float, ap: float, am: float, order: int):
    """Sample plug-in HL system split at k; None on any gate failure."""
    u = residuals - k
    sample = SampleOneSidedMoments(u, center=False)
    c2_full = float(np.mean(residuals**2))
    exps_p = [exponent(i, ap) for i in range(2, order + 1)]
    exps_m = [exponent(i, am) for i in range(2, order + 1)]
    F, b, mean_p, mean_m = assemble_hl(sample.nu, c2_full, k, exps_p, exps_m)
    sol = solve_gated(F, b, c2_full, COND_LIMIT)
    if sol is None:
        return None
    sol.update(k=k, exps_p=exps_p, exps_m=exps_m, mean_p=mean_p, mean_m=mean_m)
    return sol


def hl_psi(residuals: np.ndarray, spec: dict) -> np.ndarray:
    u = residuals - spec["k"]
    up = np.maximum(u, 0.0)
    um = np.maximum(-u, 0.0)
    w = spec["weights"]
    psi = w[0] * residuals
    idx = 1
    for p, m in zip(spec["exps_p"], spec["mean_p"]):
        psi = psi + w[idx] * (up**p - m)
        idx += 1
    for q, m in zip(spec["exps_m"], spec["mean_m"]):
        psi = psi + w[idx] * (-(um**q) + m)
        idx += 1
    return psi


def aepd_score(residuals: np.ndarray, params) -> np.ndarray:
    """AEPD location score d/dmu log f at the fitted parameters."""
    mu, sigma, tau, p1, p2 = (float(v) for v in params)
    astar = alpha_star(tau, p1, p2)
    a_minus, a_plus = 2.0 * astar, 2.0 * (1.0 - astar)
    z = (residuals - mu) / sigma
    with np.errstate(divide="ignore", invalid="ignore"):
        psi = np.where(
            z <= 0.0,
            -np.power(np.abs(z) / a_minus, p1 - 1.0) / a_minus,
            np.power(np.abs(z) / a_plus, p2 - 1.0) / a_plus,
        ) / sigma
    psi[~np.isfinite(psi)] = 0.0
    return psi


def one_step_slope(gram: np.ndarray, design: np.ndarray, beta_ols: np.ndarray,
                   psi: np.ndarray, sensitivity: float) -> np.ndarray | None:
    if not np.all(np.isfinite(psi)) or abs(sensitivity) < 1e-12:
        return None
    try:
        correction = np.linalg.solve(gram, design.T @ psi) / sensitivity
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(correction)):
        return None
    return beta_ols + correction


# --------------------------------------------------------------------------
# Monte Carlo
# --------------------------------------------------------------------------

def run_cell(task: dict) -> list[dict]:
    scenario = task["scenario"]
    frozen = task["frozen"]
    size = int(task["sample_size"])
    reps = int(task["reps"])
    tau, pl, pr = float(scenario["tau"]), float(scenario["p_left"]), float(scenario["p_right"])

    design = fixed_design(size)
    gram = design.T @ design
    clean = design @ BETA_TRUE
    rows: list[dict] = []

    for rep in range(reps):
        uniforms = np.random.default_rng([SEED, size, rep]).random(size)
        errors = standardized_aepd_rvs(size, tau, pl, pr, probabilities=uniforms)
        observations = clean + errors
        beta_ols = fit_ols(observations, design)
        residuals = observations - design @ beta_ols
        k_hat = half_sample_mode(residuals)
        sample0 = SampleOneSidedMoments(residuals)

        estimates: dict[str, dict] = {"ols": {"beta": beta_ols, "fallback": 0}}

        for name, degree in (("pmm2", 2), ("pmm3", 3)):
            spec = build_score_spec(sample0, classical_pmm_components(degree), COND_LIMIT)
            if spec.fallback:
                estimates[name] = {"beta": beta_ols, "fallback": 1}
                continue
            beta = one_step_slope(gram, design, beta_ols, score_values(residuals, spec),
                                  spec.sensitivity)
            estimates[name] = (
                {"beta": beta, "fallback": 0, "condition": spec.condition,
                 "g_est": spec.variance_factor}
                if beta is not None else {"beta": beta_ols, "fallback": 1}
            )

        try:
            fit = fit_aepd_mle(residuals)
            psi = aepd_score(residuals, fit.x)
            info = float(np.mean(psi**2))
            beta = (one_step_slope(gram, design, beta_ols, psi, info)
                    if np.isfinite(info) and info > 1e-12 else None)
            estimates["aepd_mle"] = (
                {"beta": beta, "fallback": 0} if beta is not None
                else {"beta": beta_ols, "fallback": 1}
            )
        except (RuntimeError, ValueError, FloatingPointError):
            estimates["aepd_mle"] = {"beta": beta_ols, "fallback": 1}

        for variant in HL_VARIANTS:
            controls = frozen[variant]
            if controls is None:
                estimates[variant] = {"beta": beta_ols, "fallback": 1}
                continue
            order = 3 if variant in ("ladder_s3", "both_hat") else 2
            if variant in ("shift_hat", "both_hat"):
                kink = k_hat
            elif variant == "shift_pop":
                kink = controls["kink"]
            else:
                kink = 0.0
            spec = hl_feasible_spec(residuals, kink,
                                    controls["alpha_plus"], controls["alpha_minus"], order)
            if spec is None:
                estimates[variant] = {"beta": beta_ols, "fallback": 1, "k_used": kink}
                continue
            beta = one_step_slope(gram, design, beta_ols, hl_psi(residuals, spec),
                                  spec["sensitivity"])
            estimates[variant] = (
                {"beta": beta, "fallback": 0, "condition": spec["condition"],
                 "g_est": spec["g"], "k_used": kink}
                if beta is not None else {"beta": beta_ols, "fallback": 1, "k_used": kink}
            )

        for method in METHODS:
            entry = estimates[method]
            error = entry["beta"] - BETA_TRUE
            rows.append({
                "scenario": scenario["id"],
                "sample_size": size,
                "replication": rep,
                "method": method,
                "fallback": int(entry["fallback"]),
                "error_beta0": float(error[0]),
                "error_beta1": float(error[1]),
                "condition": float(entry.get("condition", np.nan)),
                "g_est": float(entry.get("g_est", np.nan)),
                "k_used": float(entry.get("k_used", np.nan)),
            })
    return rows


# --------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------

def paired_ratio(current: np.ndarray, reference: np.ndarray, kind: str,
                 bootstrap_reps: int, rng: np.random.Generator):
    mask = np.isfinite(current) & np.isfinite(reference)
    a, b = current[mask], reference[mask]
    if a.size < 8:
        return float("nan"), float("nan"), float("nan")

    def value(x, y):
        if kind == "mse":
            den = float(np.mean(y**2))
        else:
            den = float(np.var(y, ddof=1))
        if den <= 0.0:
            return float("nan")
        num = float(np.mean(x**2)) if kind == "mse" else float(np.var(x, ddof=1))
        return num / den

    point = value(a, b)
    draws = np.empty(bootstrap_reps)
    n = a.size
    for i in range(bootstrap_reps):
        pick = rng.integers(0, n, n)
        draws[i] = value(a[pick], b[pick])
    finite = draws[np.isfinite(draws)]
    if finite.size < 2:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return point, float(lo), float(hi)


def summarise(rows: list[dict], bootstrap_reps: int) -> list[dict]:
    rng = np.random.default_rng(SEED + 1)
    summary: list[dict] = []
    cells = sorted({(r["scenario"], r["sample_size"]) for r in rows})
    for scenario, size in cells:
        cell = [r for r in rows if r["scenario"] == scenario and r["sample_size"] == size]
        by_method = {
            m: sorted((r for r in cell if r["method"] == m), key=lambda r: r["replication"])
            for m in METHODS
        }
        slope = {m: np.array([r["error_beta1"] for r in v]) for m, v in by_method.items()}
        for method in METHODS:
            errs = slope[method]
            entries = by_method[method]
            record = {
                "scenario": scenario,
                "sample_size": size,
                "method": method,
                "replications": len(entries),
                "nvar_beta1": float(size * np.var(errs, ddof=1)),
                "mse_beta1": float(np.mean(errs**2)),
                "fallback_rate": float(np.mean([r["fallback"] for r in entries])),
                "mean_condition": float(np.nanmean([r["condition"] for r in entries]))
                if np.any(np.isfinite([r["condition"] for r in entries])) else float("nan"),
                "mean_g_est": float(np.nanmean([r["g_est"] for r in entries]))
                if np.any(np.isfinite([r["g_est"] for r in entries])) else float("nan"),
            }
            k_used = np.array([r["k_used"] for r in entries])
            finite_k = k_used[np.isfinite(k_used)]
            record["mean_k_used"] = float(finite_k.mean()) if finite_k.size else float("nan")
            record["sd_k_used"] = (
                float(finite_k.std(ddof=1)) if finite_k.size > 1 else float("nan")
            )
            for ref_name in ("ols", "base_s2", "aepd_mle", "pmm3"):
                point, lo, hi = paired_ratio(
                    errs, slope[ref_name],
                    "variance" if ref_name == "ols" else "mse",
                    bootstrap_reps, rng,
                )
                tag = "var_ratio_vs_ols" if ref_name == "ols" else f"mse_ratio_vs_{ref_name}"
                record[tag] = point
                record[f"{tag}_lo"] = lo
                record[f"{tag}_hi"] = hi
            summary.append(record)
    return summary


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------

def fmt_ci(record: dict, tag: str) -> str:
    point, lo, hi = record.get(tag), record.get(f"{tag}_lo"), record.get(f"{tag}_hi")
    if point is None or not np.isfinite(point):
        return "--"
    return f"{point:6.3f} [{lo:5.3f},{hi:5.3f}]"


def verdict_from_ci(lo: float, hi: float) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "n/a"
    if hi < 1.0:
        return "BETTER"
    if lo > 1.0:
        return "worse"
    return "tie"


def print_report(frozen_all: dict, summary: list[dict], reps: int, sizes) -> None:
    print("=" * 118)
    print(f"E4c  equal-budget ladder-vs-shift ablation, FEASIBLE level "
          f"(one-step from OLS, M={reps}, N={list(sizes)}, seed={SEED})")
    print("=" * 118)

    print("\n-- budget ledger (columns / per-replication free parameters / notes) --")
    for name, cols, free, note in BUDGET_LEDGER:
        print(f"  {name:10s} {cols:>6s}   {free:18s} {note}")

    print("\n-- frozen population controls (protocol; g targets are population oracle values) --")
    print(f"{'id':5s} {'variant':10s} {'S':>2s} {'kink':>8s} {'a+':>5s} {'a-':>5s} "
          f"{'pop g':>9s} {'cond(F)':>10s}")
    for sid in sorted(frozen_all):
        fr = frozen_all[sid]
        for variant in HL_VARIANTS:
            c = fr[variant]
            if c is None:
                print(f"{sid:5s} {variant:10s}  none admissible")
                continue
            order = 3 if variant in ("ladder_s3", "both_hat") else 2
            print(f"{sid:5s} {variant:10s} {order:2d} {c['kink']:8.4f} "
                  f"{c['alpha_plus']:5.2f} {c['alpha_minus']:5.2f} "
                  f"{c['g']:9.5f} {c['condition']:10.2e}")
        print(f"{sid:5s} {'mode_xi':10s}    {fr['mode_xi']:8.4f}")

    cells = sorted({(r["scenario"], r["sample_size"]) for r in summary})
    print("\n-- results per cell (slope beta1; paired bootstrap 95% CIs) --")
    for scenario, size in cells:
        recs = {r["method"]: r for r in summary
                if r["scenario"] == scenario and r["sample_size"] == size}
        print(f"\n[{scenario}  N={size}]")
        print(f"  {'method':10s} {'N*Var':>7s} {'vs OLS':>7s} "
              f"{'MSE vs base_s2':>22s} {'MSE vs aepd_mle':>22s} {'MSE vs pmm3':>22s} "
              f"{'fb%':>5s} {'k_used':>14s}")
        for method in METHODS:
            r = recs[method]
            k_str = (f"{r['mean_k_used']:6.3f}({r['sd_k_used']:5.3f})"
                     if np.isfinite(r["mean_k_used"]) else "--")
            print(f"  {method:10s} {r['nvar_beta1']:7.3f} "
                  f"{r['var_ratio_vs_ols']:7.3f} "
                  f"{fmt_ci(r, 'mse_ratio_vs_base_s2'):>22s} "
                  f"{fmt_ci(r, 'mse_ratio_vs_aepd_mle'):>22s} "
                  f"{fmt_ci(r, 'mse_ratio_vs_pmm3'):>22s} "
                  f"{100 * r['fallback_rate']:5.1f} {k_str:>14s}")

    # ------------------------------------------------------------------
    print("\n" + "=" * 118)
    print("verdicts")
    print("=" * 118)

    largest = max(s for _, s in cells)
    print(f"\n-- C14: does the half-line ladder survive the feasible equal-budget "
          f"ablation? (largest N = {largest}) --")
    print(f"{'id':5s} {'ladder vs base':>22s} {'shift_hat vs base':>22s} "
          f"{'both_hat vs base':>22s} {'ladder vs shift_hat':>10s}")
    counts = {"ladder": 0, "shift": 0, "tie": 0}
    for scenario, size in cells:
        if size != largest:
            continue
        recs = {r["method"]: r for r in summary
                if r["scenario"] == scenario and r["sample_size"] == size}
        lad, shf, both = recs["ladder_s3"], recs["shift_hat"], recs["both_hat"]
        lad_v = verdict_from_ci(lad["mse_ratio_vs_base_s2_lo"], lad["mse_ratio_vs_base_s2_hi"])
        shf_v = verdict_from_ci(shf["mse_ratio_vs_base_s2_lo"], shf["mse_ratio_vs_base_s2_hi"])
        if lad["mse_ratio_vs_base_s2"] < shf["mse_ratio_vs_base_s2"] - 1e-12:
            winner = "ladder"
        elif shf["mse_ratio_vs_base_s2"] < lad["mse_ratio_vs_base_s2"] - 1e-12:
            winner = "shift"
        else:
            winner = "tie"
        counts[winner] += 1
        print(f"{scenario:5s} {fmt_ci(lad, 'mse_ratio_vs_base_s2'):>22s} "
              f"{fmt_ci(shf, 'mse_ratio_vs_base_s2'):>22s} "
              f"{fmt_ci(both, 'mse_ratio_vs_base_s2'):>22s} "
              f"{winner:>10s}  ({lad_v}/{shf_v})")
    print(f"point-estimate winner at N={largest}: ladder {counts['ladder']}, "
          f"shift {counts['shift']}, tie {counts['tie']}")

    print("\n-- C13: HL-PATP fixed variants against PMM3 and the AEPD MLE score --")
    for ref in ("pmm3", "aepd_mle"):
        better = worse = tie = 0
        detail = []
        for scenario, size in cells:
            if size != largest:
                continue
            recs = {r["method"]: r for r in summary
                    if r["scenario"] == scenario and r["sample_size"] == size}
            best_hl = min(
                ("base_s2", "ladder_s3"),
                key=lambda m: recs[m][f"mse_ratio_vs_{ref}"]
                if np.isfinite(recs[m][f"mse_ratio_vs_{ref}"]) else np.inf,
            )
            r = recs[best_hl]
            v = verdict_from_ci(r[f"mse_ratio_vs_{ref}_lo"], r[f"mse_ratio_vs_{ref}_hi"])
            better += v == "BETTER"
            worse += v == "worse"
            tie += v == "tie"
            detail.append(f"  {scenario:5s} best={best_hl:10s} "
                          f"{fmt_ci(r, f'mse_ratio_vs_{ref}'):>22s}  {v}")
        print(f"vs {ref} at N={largest}: confirmed better {better}, "
              f"confirmed worse {worse}, tie {tie} of 9")
        for line in detail:
            print(line)


# --------------------------------------------------------------------------
# self-checks
# --------------------------------------------------------------------------

def self_checks() -> None:
    print("-- self-checks --")
    rng = np.random.default_rng(12345)
    sample = standardized_aepd_rvs(20000, 0.5, 1.2, 3.0, rng=rng)

    # 1) span equivalence at k = 0: shared builder == build_score_spec
    from hl_patp_core import two_sided_components
    resid = sample - sample.mean()
    ref = build_score_spec(SampleOneSidedMoments(resid), two_sided_components(0.45, 0.75, 2),
                           COND_LIMIT, 0.45, 0.75)
    mine = hl_feasible_spec(resid, 0.0, 0.45, 0.75, 2)
    gap_w = float(np.max(np.abs(mine["weights"] - ref.weights)))
    gap_g = abs(mine["g"] - ref.variance_factor)
    ok1 = gap_w < 1e-8 and gap_g < 1e-10
    print(f"  [{'PASS' if ok1 else 'FAIL'}] k=0 builder == build_score_spec: "
          f"max|dw|={gap_w:.2e}, |dg|={gap_g:.2e}")

    # 2) population assembly at k=0 == two_sided_system/variance_factor
    law = standardized_aepd(0.5, 1.2, 3.0)
    g_ref = variance_factor(two_sided_system(OneSidedMoments(law), 0.45, 0.75, 2))
    stats = aepd_moments(0.0, 1.0, 0.5, 1.2, 3.0)
    mode_xi = float(-stats.mean / np.sqrt(stats.variance))
    nu = make_pop_nu(law.pdf, 0.0, mode_xi)
    F, b, _, _ = assemble_hl(nu, 1.0,
                             0.0, [exponent(2, 0.45)], [exponent(2, 0.75)])
    sol = solve_gated(F, b, 1.0, COND_LIMIT)
    gap = abs(sol["g"] - g_ref)
    ok2 = gap < 1e-6
    print(f"  [{'PASS' if ok2 else 'FAIL'}] population assembly at k=0 vs core: |dg|={gap:.2e}")

    # 3) AEPD location score == numerical d/dmu log f
    params = (0.3, 1.2, 0.4, 1.5, 3.0)
    xs = np.array([-2.0, -0.5, 0.31, 1.7])
    h = 1e-6
    numeric = (np.asarray(aepd_logpdf(xs, params[0] + h, *params[1:]))
               - np.asarray(aepd_logpdf(xs, params[0] - h, *params[1:]))) / (2 * h)
    analytic = aepd_score(xs, params)
    gap3 = float(np.max(np.abs(numeric - analytic) / np.maximum(np.abs(numeric), 1e-8)))
    ok3 = gap3 < 1e-5
    print(f"  [{'PASS' if ok3 else 'FAIL'}] AEPD score vs numerical d/dmu: rel gap={gap3:.2e}")

    # 4) HSM sanity on a large sample
    k_hat = half_sample_mode(sample)
    gap4 = abs(k_hat - mode_xi)
    ok4 = gap4 < 0.06
    print(f"  [{'PASS' if ok4 else 'FAIL'}] half-sample mode near population mode: "
          f"k_hat={k_hat:.4f}, mode={mode_xi:.4f}, |gap|={gap4:.4f}")

    if not (ok1 and ok2 and ok3 and ok4):
        raise SystemExit("self-checks failed; aborting")


# --------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true",
                        help="publication-scale run (M=1000, N=200/1000/4000)")
    parser.add_argument("--processes", type=int, default=None)
    args = parser.parse_args()

    reps = 1000 if args.full else 120
    sizes = (200, 1000, 4000) if args.full else (200, 1000)
    bootstrap_reps = 1000 if args.full else 300
    scratch = ROOT / "scratch"
    scratch.mkdir(exist_ok=True)
    csv_path = (ROOT / "results/e4c_feasible_ablation_summary.csv" if args.full
                else scratch / "e4c_pilot_summary.csv")

    self_checks()

    scenarios = json.loads((ROOT / "configs/aepd_patp_s2.json").read_text())["scenarios"]

    print("\ncomputing frozen population controls ...", file=sys.stderr, flush=True)
    t0 = time.time()
    with mproc.get_context("fork").Pool(min(len(scenarios), 9)) as pool:
        frozen_list = pool.map(freeze_scenario, scenarios)
    frozen_all = {fr["id"]: fr for fr in frozen_list}
    print(f"population stage done in {time.time() - t0:.1f}s", file=sys.stderr, flush=True)

    tasks = [
        {"scenario": sc, "frozen": frozen_all[sc["id"]], "sample_size": n, "reps": reps}
        for n in sizes for sc in scenarios
    ]
    workers = args.processes or min(len(tasks), max((mproc.cpu_count() or 2) - 1, 1))
    t0 = time.time()
    rows: list[dict] = []
    with mproc.get_context("fork").Pool(workers) as pool:
        for i, cell_rows in enumerate(pool.imap_unordered(run_cell, tasks), start=1):
            rows.extend(cell_rows)
            print(f"cell {i}/{len(tasks)} done ({time.time() - t0:.0f}s)",
                  file=sys.stderr, flush=True)

    summary = summarise(rows, bootstrap_reps)
    print_report(frozen_all, summary, reps, sizes)

    fieldnames: list[str] = []
    for record in summary:
        for key in record:
            if key not in fieldnames:
                fieldnames.append(key)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(summary)
    print(f"\nwrote {csv_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
