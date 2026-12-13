"""E4d: the nuisance-estimation premium, measured and decomposed.

Tag `E4d`. `E4c` compared methods at fixed N; that mixes two different
quantities -- the asymptotic efficiency of the score and the finite-sample
cost of estimating the method's NON-informative layer (integer moments for
PMM, one-sided fractional moments for HL-PATP, all five distribution
parameters for the AEPD MLE). This script separates them, which is exactly
the comparison the Kunchenko programme is built around: stochastic-polynomial
estimators are deliberately sub-optimal in the known-density limit and
quasi-efficient under a-priori uncertainty, because their nuisance layer is
cheaper than the MLE's. Whether that trade actually pays at moderate N is an
empirical question; this is its measurement.

Two parts.

`E4d-a`, premium against the own asymptote (from the committed `E4c` data).
For each method the population limit g_pop of N*Var(slope) is computed
independently (quadrature; the Cramer-Rao floor for the MLE is validated
against the `PA1b` values), and the premium NVar/g_pop is tabulated over
N = 200 / 1000 / 4000. The premium ranks by the complexity of the nuisance
layer and burns out by N ~ 1000 for the moment methods, but NOT for the MLE
on the boundary cells.

`E4d-b`, oracle-nuisance decomposition (new Monte Carlo, same seed and draws
as `E4c`). Every method runs twice on identical replications: the feasible
arm re-estimates its nuisance layer from the OLS residuals each replication
(exactly as in `E4c`), and the oracle-nuisance arm uses the POPULATION values
-- population moments and weights for PMM and HL, the true standardized AEPD
parameters and population Fisher information for the MLE score -- while
everything else (design, OLS start, one-step form) is unchanged. The paired
ratio MSE(feasible)/MSE(oracle-nuisance) is the pure price of the nuisance
layer at that N, cleanly separated from the score's asymptotic efficiency.

Output: report on stdout (redirect to results/), machine summary CSV.
Progress on stderr.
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
sys.path.insert(0, str(ROOT / "explore"))

from e4_feasible import (  # noqa: E402
    BETA_TRUE,
    COND_LIMIT,
    SEED,
    aepd_score,
    hl_feasible_spec,
    hl_psi,
    one_step_slope,
    pop_best,
)
from aepd_core import (  # noqa: E402
    aepd_moments,
    fit_aepd_mle,
    standardized_aepd as standardized_aepd_params,
    standardized_aepd_rvs,
)
from hl_patp_core import (  # noqa: E402
    OneSidedMoments,
    SampleOneSidedMoments,
    classical_pmm_components,
    standardized_aepd,
    two_sided_components,
)
from hl_patp_experiment import build_score_spec, score_values  # noqa: E402
from run_mc_linear_regression import fixed_design, fit_ols  # noqa: E402

# PA1b Cramer-Rao floors (Spec section 18.6); used to validate the quadrature.
PA1_G_CR = {"A0": 1.0, "A1": 0.783171, "A2": 0.656283, "A3": 0.921982, "A4": 0.588728}

FEASIBLE = ("pmm2", "pmm3", "base_s2", "aepd_mle")
ALL_METHODS = ("ols",) + FEASIBLE + tuple(f"{m}_on" for m in FEASIBLE)


def fisher_information(params, mode_xi: float) -> float:
    """Population E[score^2] of the standardized AEPD, quadrature in xi units."""
    from aepd_core import aepd_pdf

    def integrand(x):
        return float(aepd_score(np.array([x]), params)[0] ** 2
                     * aepd_pdf(x, *params))

    offsets = [1e-6, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0, 2.0, 5.0, 20.0, 60.0, 200.0]
    knots = sorted({mode_xi + s * d for s in (-1.0, 1.0) for d in offsets}
                   | {mode_xi - 1e-12, mode_xi + 1e-12})
    total = 0.0
    for lo, hi in zip(knots[:-1], knots[1:]):
        if hi <= lo:
            continue
        value, _ = integrate.quad(integrand, lo, hi, limit=200,
                                  epsabs=1e-11, epsrel=1e-9)
        total += value
    return float(total)


def scenario_population(scenario: dict) -> dict:
    """Population asymptotes and oracle-nuisance score specs for one scenario."""
    tau, pl, pr = float(scenario["tau"]), float(scenario["p_left"]), float(scenario["p_right"])
    law = standardized_aepd(tau, pl, pr)
    oracle = OneSidedMoments(law)
    stats = aepd_moments(0.0, 1.0, tau, pl, pr)
    mode_xi = float(-stats.mean / np.sqrt(stats.variance))
    true_params = standardized_aepd_params(tau, pl, pr).parameters

    pmm2 = build_score_spec(oracle, classical_pmm_components(2), COND_LIMIT)
    pmm3 = build_score_spec(oracle, classical_pmm_components(3), COND_LIMIT)
    hl = pop_best(law.pdf, mode_xi, 2, [0.0])
    hl_spec = build_score_spec(
        oracle, two_sided_components(hl["alpha_plus"], hl["alpha_minus"], 2),
        COND_LIMIT, hl["alpha_plus"], hl["alpha_minus"],
    )
    info = fisher_information(true_params, mode_xi)

    return {
        "id": scenario["id"],
        "scenario": {k: scenario[k] for k in ("id", "tau", "p_left", "p_right")},
        "g_pop": {
            "pmm2": pmm2.variance_factor,
            "pmm3": pmm3.variance_factor,
            "base_s2": hl["g"],
            "aepd_mle": 1.0 / info,
        },
        "hl_controls": (hl["alpha_plus"], hl["alpha_minus"]),
        "oracle_specs": {"pmm2": pmm2, "pmm3": pmm3, "base_s2": hl_spec},
        "true_params": tuple(float(v) for v in true_params),
        "fisher_info": info,
    }


# --------------------------------------------------------------------------
# E4d-b Monte Carlo
# --------------------------------------------------------------------------

def run_cell(task: dict) -> list[dict]:
    pop = task["pop"]
    sc = pop["scenario"]
    size = int(task["sample_size"])
    reps = int(task["reps"])
    tau, pl, pr = float(sc["tau"]), float(sc["p_left"]), float(sc["p_right"])
    ap, am = pop["hl_controls"]

    design = fixed_design(size)
    gram = design.T @ design
    clean = design @ BETA_TRUE
    rows: list[dict] = []

    for rep in range(reps):
        uniforms = np.random.default_rng([SEED, size, rep]).random(size)
        observations = clean + standardized_aepd_rvs(size, tau, pl, pr,
                                                     probabilities=uniforms)
        beta_ols = fit_ols(observations, design)
        residuals = observations - design @ beta_ols
        sample = SampleOneSidedMoments(residuals)

        est: dict[str, tuple] = {"ols": (beta_ols, 0)}

        # feasible arms (identical to E4c)
        for name, degree in (("pmm2", 2), ("pmm3", 3)):
            spec = build_score_spec(sample, classical_pmm_components(degree), COND_LIMIT)
            beta = (one_step_slope(gram, design, beta_ols,
                                   score_values(residuals, spec), spec.sensitivity)
                    if not spec.fallback else None)
            est[name] = (beta, 0) if beta is not None else (beta_ols, 1)

        spec = hl_feasible_spec(residuals, 0.0, ap, am, 2)
        beta = (one_step_slope(gram, design, beta_ols, hl_psi(residuals, spec),
                               spec["sensitivity"]) if spec is not None else None)
        est["base_s2"] = (beta, 0) if beta is not None else (beta_ols, 1)

        try:
            fit = fit_aepd_mle(residuals)
            psi = aepd_score(residuals, fit.x)
            info_hat = float(np.mean(psi**2))
            beta = (one_step_slope(gram, design, beta_ols, psi, info_hat)
                    if np.isfinite(info_hat) and info_hat > 1e-12 else None)
            est["aepd_mle"] = (beta, 0) if beta is not None else (beta_ols, 1)
        except (RuntimeError, ValueError, FloatingPointError):
            est["aepd_mle"] = (beta_ols, 1)

        # oracle-nuisance arms: population moments / weights / parameters
        for name in ("pmm2", "pmm3", "base_s2"):
            spec = pop["oracle_specs"][name]
            beta = one_step_slope(gram, design, beta_ols,
                                  score_values(residuals, spec), spec.sensitivity)
            est[f"{name}_on"] = (beta, 0) if beta is not None else (beta_ols, 1)

        psi = aepd_score(residuals, pop["true_params"])
        beta = one_step_slope(gram, design, beta_ols, psi, pop["fisher_info"])
        est["aepd_mle_on"] = (beta, 0) if beta is not None else (beta_ols, 1)

        for method in ALL_METHODS:
            beta, fallback = est[method]
            rows.append({
                "scenario": sc["id"],
                "sample_size": size,
                "replication": rep,
                "method": method,
                "fallback": fallback,
                "error_beta1": float(beta[1] - BETA_TRUE[1]),
            })
    return rows


def paired_mse_ratio(a: np.ndarray, b: np.ndarray, bootstrap_reps: int,
                     rng: np.random.Generator):
    point = float(np.mean(a**2) / np.mean(b**2))
    draws = np.empty(bootstrap_reps)
    n = a.size
    for i in range(bootstrap_reps):
        pick = rng.integers(0, n, n)
        den = np.mean(b[pick] ** 2)
        draws[i] = np.mean(a[pick] ** 2) / den if den > 0 else np.nan
    finite = draws[np.isfinite(draws)]
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return point, float(lo), float(hi)


def summarise(rows: list[dict], pops: dict, bootstrap_reps: int) -> list[dict]:
    rng = np.random.default_rng(SEED + 3)
    summary = []
    cells = sorted({(r["scenario"], r["sample_size"]) for r in rows})
    for scenario, size in cells:
        cell = [r for r in rows if r["scenario"] == scenario and r["sample_size"] == size]
        errs = {}
        for method in ALL_METHODS:
            ordered = sorted((r for r in cell if r["method"] == method),
                             key=lambda r: r["replication"])
            errs[method] = np.array([r["error_beta1"] for r in ordered])
        for method in FEASIBLE:
            g_pop = pops[scenario]["g_pop"][method]
            feas, orac = errs[method], errs[f"{method}_on"]
            point, lo, hi = paired_mse_ratio(feas, orac, bootstrap_reps, rng)
            summary.append({
                "scenario": scenario,
                "sample_size": size,
                "method": method,
                "g_pop": g_pop,
                "nvar_feasible": float(size * np.var(feas, ddof=1)),
                "nvar_oracle_nuisance": float(size * np.var(orac, ddof=1)),
                "premium_feasible": float(size * np.var(feas, ddof=1) / g_pop),
                "premium_oracle_nuisance": float(size * np.var(orac, ddof=1) / g_pop),
                "nuisance_cost_ratio": point,
                "nuisance_cost_lo": lo,
                "nuisance_cost_hi": hi,
            })
    return summary


# --------------------------------------------------------------------------

def part_a(pops: dict) -> None:
    print("\n-- E4d-a  premium against the own asymptote, from the committed E4c data --")
    e4c = list(csv.DictReader(open(ROOT / "results/e4c_feasible_ablation_summary.csv")))
    nvar = {(r["scenario"], int(r["sample_size"]), r["method"]): float(r["nvar_beta1"])
            for r in e4c}
    sizes = (200, 1000, 4000)
    print(f"{'id':5s} {'method':9s} {'g_pop':>8s} |  premium NVar/g_pop at N=200/1000/4000")
    means: dict[str, list[list[float]]] = {m: [] for m in FEASIBLE}
    for sid in sorted(pops):
        for method in FEASIBLE:
            gp = pops[sid]["g_pop"][method]
            prem = [nvar[(sid, n, method)] / gp for n in sizes]
            if sid != "A0":
                means[method].append(prem)
            print(f"{sid:5s} {method:9s} {gp:8.5f} |  "
                  + "  ".join(f"{p:6.3f}" for p in prem))
        print()
    print("panel mean without the Gaussian A0 cell:")
    for method in FEASIBLE:
        avg = np.mean(means[method], axis=0)
        print(f"  {method:9s}  " + "  ".join(f"{p:6.3f}" for p in avg))


def print_report(pops: dict, summary: list[dict], reps: int, sizes) -> None:
    print("\n-- E4d-b  oracle-nuisance decomposition "
          f"(M={reps}, N={list(sizes)}, seed={SEED}; paired bootstrap CIs) --")
    print("nuisance cost = MSE(feasible) / MSE(oracle-nuisance), same draws\n")
    cells = sorted({(r["scenario"], r["sample_size"]) for r in summary})
    scen_ids = sorted({s for s, _ in cells})
    for sid in scen_ids:
        print(f"[{sid}]")
        print(f"  {'method':9s} {'g_pop':>8s} | " + " | ".join(
            f"{'N=' + str(n):>24s}" for n in sizes))
        for method in FEASIBLE:
            recs = {r["sample_size"]: r for r in summary
                    if r["scenario"] == sid and r["method"] == method}
            body = " | ".join(
                f"{recs[n]['nuisance_cost_ratio']:6.3f} "
                f"[{recs[n]['nuisance_cost_lo']:5.3f},{recs[n]['nuisance_cost_hi']:5.3f}]"
                for n in sizes)
            print(f"  {method:9s} {pops[sid]['g_pop'][method]:8.5f} | {body}")
        print()

    print("panel mean nuisance cost (without A0):")
    for method in FEASIBLE:
        line = []
        for n in sizes:
            vals = [r["nuisance_cost_ratio"] for r in summary
                    if r["method"] == method and r["sample_size"] == n
                    and r["scenario"] != "A0"]
            line.append(float(np.mean(vals)))
        print(f"  {method:9s}  " + "  ".join(f"{v:6.3f}" for v in line))

    print("\npanel mean premium of the ORACLE-nuisance arm (without A0) -- "
          "the one-step remainder alone:")
    for method in FEASIBLE:
        line = []
        for n in sizes:
            vals = [r["premium_oracle_nuisance"] for r in summary
                    if r["method"] == method and r["sample_size"] == n
                    and r["scenario"] != "A0"]
            line.append(float(np.mean(vals)))
        print(f"  {method:9s}  " + "  ".join(f"{v:6.3f}" for v in line))


def self_checks(pops: dict) -> None:
    print("-- self-checks --")
    ok_all = True
    for sid, family in (("A1L", "A1"), ("A2L", "A2"), ("A3L", "A3"), ("A4L", "A4")):
        got = pops[sid]["g_pop"]["aepd_mle"]
        want = PA1_G_CR[family]
        ok = abs(got - want) < 1e-4
        ok_all &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] g_CR({sid}) quadrature vs PA1b: "
              f"{got:.6f} vs {want:.6f}")
    print("  [INFO] E4c cross-check runs after the MC (same draws => same NVar)")
    if not ok_all:
        raise SystemExit("self-checks failed; aborting")


def cross_check_e4c(summary: list[dict]) -> None:
    e4c = list(csv.DictReader(open(ROOT / "results/e4c_feasible_ablation_summary.csv")))
    ref = {(r["scenario"], int(r["sample_size"]), r["method"]): float(r["nvar_beta1"])
           for r in e4c}
    gap = 0.0
    for r in summary:
        key = (r["scenario"], r["sample_size"], r["method"])
        if key in ref:
            gap = max(gap, abs(r["nvar_feasible"] - ref[key]))
    print(f"\n[{'PASS' if gap < 1e-9 else 'FAIL'}] feasible arms reproduce E4c "
          f"replication-for-replication: max |dNVar| = {gap:.2e}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--processes", type=int, default=None)
    args = parser.parse_args()

    reps = 1000 if args.full else 120
    sizes = (200, 1000, 4000) if args.full else (200, 1000)
    bootstrap_reps = 1000 if args.full else 300
    scratch = ROOT / "scratch"
    scratch.mkdir(exist_ok=True)
    csv_path = (ROOT / "results/e4d_nuisance_premium_summary.csv" if args.full
                else scratch / "e4d_pilot_summary.csv")

    scenarios = json.loads((ROOT / "configs/aepd_patp_s2.json").read_text())["scenarios"]
    print("computing population layer ...", file=sys.stderr, flush=True)
    t0 = time.time()
    with mproc.get_context("fork").Pool(min(len(scenarios), 9)) as pool:
        pop_list = pool.map(scenario_population, scenarios)
    pops = {p["id"]: p for p in pop_list}
    print(f"population layer done in {time.time() - t0:.1f}s", file=sys.stderr, flush=True)

    print("=" * 100)
    print(f"E4d  the nuisance-estimation premium, measured and decomposed "
          f"(M={reps}, N={list(sizes)})")
    print("=" * 100)
    self_checks(pops)
    part_a(pops)

    tasks = [{"pop": pops[sc["id"]], "sample_size": n, "reps": reps}
             for n in sizes for sc in scenarios]
    workers = args.processes or min(len(tasks), max((mproc.cpu_count() or 2) - 1, 1))
    rows: list[dict] = []
    t0 = time.time()
    with mproc.get_context("fork").Pool(workers) as pool:
        for i, cell_rows in enumerate(pool.imap_unordered(run_cell, tasks), start=1):
            rows.extend(cell_rows)
            print(f"cell {i}/{len(tasks)} done ({time.time() - t0:.0f}s)",
                  file=sys.stderr, flush=True)

    summary = summarise(rows, pops, bootstrap_reps)
    print_report(pops, summary, reps, sizes)
    if args.full:
        cross_check_e4c(summary)

    fieldnames = list(summary[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(summary)
    print(f"\nwrote {csv_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
