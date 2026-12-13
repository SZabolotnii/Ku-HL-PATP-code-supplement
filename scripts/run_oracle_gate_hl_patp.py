#!/usr/bin/env python3
"""Stage A oracle gate for HL-PATP (two-sided PATP).

This driver produces the only numbers that ``Spec_HLPATP.md`` is allowed to
quote.  It is an *oracle* study: every moment is a population quantity obtained
from the noise density by numerical integration.  It makes no claim about any
feasible plug-in estimator, and it does not run a Monte Carlo experiment.

Outputs
-------
``results/mirror_eatp_oracle_sweep.csv``
    Full ``(alpha_plus, alpha_minus)`` surface per DGP with conditioning and
    regularity diagnostics.
``results/mirror_eatp_oracle_summary.csv``
    Best-of-family per DGP together with the equal-budget ablation verdict.
``results/mirror_eatp_oracle_metadata.json``
    Run configuration and gate outcomes.
"""

from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

try:
    from hl_patp_core import (
        DEGENERACY_BAND,
        NoiseLaw,
        OneSidedMoments,
        classical_pmm_system,
        condition_number,
        exponent,
        full_line_system,
        minimum_eigenvalue,
        patp_system,
        reference_laws,
        regular_alpha_floor,
        standardized_aepd,
        two_sided_regularity,
        two_sided_system,
        variance_factor,
    )
except ModuleNotFoundError:  # pragma: no cover
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from hl_patp_core import (  # type: ignore
        DEGENERACY_BAND,
        NoiseLaw,
        OneSidedMoments,
        classical_pmm_system,
        condition_number,
        exponent,
        full_line_system,
        minimum_eigenvalue,
        patp_system,
        reference_laws,
        regular_alpha_floor,
        standardized_aepd,
        two_sided_regularity,
        two_sided_system,
        variance_factor,
    )

ROOT = Path(__file__).resolve().parents[1]


def load_scenarios() -> list[NoiseLaw]:
    """Standardized AEPD DGPs from the project's existing scenario manifests."""
    laws: list[NoiseLaw] = []
    seen: set[str] = set()
    for manifest_name in ("configs/aepd_patp_s2.json", "configs/aepd_patp_s3.json"):
        manifest = json.loads((ROOT / manifest_name).read_text())
        for scenario in manifest["scenarios"]:
            sid = scenario["id"]
            if sid in seen:
                continue
            seen.add(sid)
            laws.append(
                standardized_aepd(
                    tau=float(scenario["tau"]),
                    p_left=float(scenario["p_left"]),
                    p_right=float(scenario["p_right"]),
                    name=f"AEPD-{sid}",
                )
            )
    return laws


def shape_coefficients(moments: OneSidedMoments) -> tuple[float, float]:
    m3 = moments.raw_moment(3)
    m4 = moments.raw_moment(4)
    return float(m3), float(m4 - 3.0)


def best_two_sided(moments, grid, order, condition_limit):
    best = {"g": np.inf, "alpha_plus": np.nan, "alpha_minus": np.nan}
    rows = []
    for ap in grid:
        for am in grid:
            system = two_sided_system(moments, ap, am, order=order)
            g = variance_factor(system, condition_limit=condition_limit)
            reg = two_sided_regularity(ap, am, order=order)
            rows.append(
                {
                    "alpha_plus": float(ap),
                    "alpha_minus": float(am),
                    "dimension": system.dimension,
                    "dropped_anchor": int(system.dropped_anchor),
                    "g_two_sided": g,
                    "cond_F": condition_number(system),
                    "min_eigenvalue": minimum_eigenvalue(system),
                    **reg,
                }
            )
            if np.isfinite(g) and 0.0 < g < best["g"] and reg["root_n_regular"]:
                best = {"g": float(g), "alpha_plus": float(ap), "alpha_minus": float(am)}
    return best, rows


def schur_increment(moments, alpha_plus, alpha_minus, order, condition_limit):
    """Information gained by adding the second half-line block."""
    full = two_sided_system(moments, alpha_plus, alpha_minus, order=order)
    keep = [i for i, label in enumerate(full.labels) if not label.startswith("minus")]
    reduced = type(full)(
        F=full.F[np.ix_(keep, keep)],
        b=full.b[keep],
        c2=full.c2,
        labels=tuple(full.labels[i] for i in keep),
    )
    g_full = variance_factor(full, condition_limit=condition_limit)
    g_red = variance_factor(reduced, condition_limit=condition_limit)
    if not (np.isfinite(g_full) and np.isfinite(g_red)):
        return float("nan")
    return float(1.0 / g_full - 1.0 / g_red) / full.c2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--order", type=int, default=2)
    parser.add_argument("--alpha-step", type=float, default=0.05)
    parser.add_argument("--condition-limit", type=float, default=1e10)
    parser.add_argument("--free-exponent-min", type=float, default=0.30)
    parser.add_argument("--free-exponent-max", type=float, default=3.00)
    parser.add_argument("--free-exponent-step", type=float, default=0.10)
    parser.add_argument("--skip-triple-control", action="store_true")
    parser.add_argument("--quick", action="store_true", help="reference laws only")
    args = parser.parse_args()

    grid = np.round(np.arange(args.alpha_step, 1.0 + 1e-9, args.alpha_step), 6)
    qgrid = np.round(
        np.arange(args.free_exponent_min, args.free_exponent_max + 1e-9, args.free_exponent_step),
        6,
    )
    qgrid_coarse = qgrid[::2]

    laws: list[NoiseLaw] = list(reference_laws().values())
    if not args.quick:
        laws += load_scenarios()

    sweep_rows: list[dict] = []
    summary_rows: list[dict] = []

    for law in laws:
        moments = OneSidedMoments(law)
        skew, ex_kurt = shape_coefficients(moments)

        best_ts, rows = best_two_sided(moments, grid, args.order, args.condition_limit)
        for row in rows:
            sweep_rows.append({"law": law.name, **row})

        # --- controls -----------------------------------------------------
        best_patp = {"g": np.inf, "alpha": np.nan}
        for a in grid:
            g = variance_factor(patp_system(moments, a, order=args.order), args.condition_limit)
            reg = two_sided_regularity(a, a, order=args.order)
            if np.isfinite(g) and 0.0 < g < best_patp["g"] and reg["root_n_regular"]:
                best_patp = {"g": float(g), "alpha": float(a)}

        best_free2 = np.inf
        for q1, q2 in combinations(qgrid, 2):
            g = variance_factor(full_line_system(moments, [q1, q2]), args.condition_limit)
            if np.isfinite(g) and 0.0 < g < best_free2:
                best_free2 = float(g)

        best_free3 = np.nan
        if not args.skip_triple_control:
            best_free3 = np.inf
            for q1, q2, q3 in combinations(qgrid_coarse, 3):
                g = variance_factor(full_line_system(moments, [q1, q2, q3]), args.condition_limit)
                if np.isfinite(g) and 0.0 < g < best_free3:
                    best_free3 = float(g)

        g_pmm2 = variance_factor(classical_pmm_system(moments, 2), args.condition_limit)
        g_pmm3 = variance_factor(classical_pmm_system(moments, 3), args.condition_limit)

        competitors = [
            value
            for value in (best_patp["g"], best_free2, best_free3, g_pmm2, g_pmm3)
            if np.isfinite(value)
        ]
        best_competitor = min(competitors) if competitors else float("nan")
        increment = schur_increment(
            moments, best_ts["alpha_plus"], best_ts["alpha_minus"], args.order, args.condition_limit
        )
        reg = two_sided_regularity(best_ts["alpha_plus"], best_ts["alpha_minus"], args.order)

        summary_rows.append(
            {
                "law": law.name,
                "symmetric": int(law.symmetric),
                "skewness": skew,
                "excess_kurtosis": ex_kurt,
                "order": args.order,
                "g_two_sided": best_ts["g"],
                "alpha_plus_star": best_ts["alpha_plus"],
                "alpha_minus_star": best_ts["alpha_minus"],
                "exponent_plus_star": exponent(2, best_ts["alpha_plus"]),
                "exponent_minus_star": exponent(2, best_ts["alpha_minus"]),
                "g_patp_one_parameter": best_patp["g"],
                "alpha_patp_star": best_patp["alpha"],
                "g_full_line_two_free": best_free2,
                "g_full_line_three_free": best_free3,
                "g_pmm2": g_pmm2,
                "g_pmm3": g_pmm3,
                "best_competitor": best_competitor,
                "reduction_vs_patp_pct": 100.0 * (best_patp["g"] - best_ts["g"]) / best_patp["g"]
                if np.isfinite(best_patp["g"]) and best_patp["g"] > 0
                else float("nan"),
                "reduction_vs_best_competitor_pct": 100.0
                * (best_competitor - best_ts["g"])
                / best_competitor
                if np.isfinite(best_competitor) and best_competitor > 0
                else float("nan"),
                "equal_budget_win": int(
                    np.isfinite(best_competitor) and best_ts["g"] < best_competitor * (1.0 - 1e-9)
                ),
                "schur_increment": increment,
                **reg,
            }
        )
        print(
            f"  {law.name:22s} skew={skew:+7.3f}  two-sided g={best_ts['g']:.5f} "
            f"@({best_ts['alpha_plus']:.2f},{best_ts['alpha_minus']:.2f})  "
            f"1-param PATP g={best_patp['g']:.5f}  best competitor={best_competitor:.5f}"
        )

    results = ROOT / "results"
    results.mkdir(exist_ok=True)

    sweep_path = results / "mirror_eatp_oracle_sweep.csv"
    with sweep_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sweep_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sweep_rows)

    summary_path = results / "mirror_eatp_oracle_summary.csv"
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    asym = [r for r in summary_rows if not r["symmetric"]]
    sym = [r for r in summary_rows if r["symmetric"]]
    neutrality_violation = max(
        (abs(r["g_two_sided"] - r["g_patp_one_parameter"]) for r in sym), default=float("nan")
    )
    metadata = {
        "study_id": "mirror_eatp_oracle_gate",
        "stage": "A (oracle only; no feasible estimator, no Monte Carlo)",
        "order": args.order,
        "alpha_grid_step": args.alpha_step,
        "condition_limit": args.condition_limit,
        "degeneracy_band": DEGENERACY_BAND,
        "regular_alpha_floor": regular_alpha_floor(args.order),
        "laws": len(summary_rows),
        "asymmetric_laws": len(asym),
        "symmetric_laws": len(sym),
        "asymmetric_equal_budget_wins": sum(r["equal_budget_win"] for r in asym),
        "symmetric_equal_budget_wins": sum(r["equal_budget_win"] for r in sym),
        "max_symmetric_neutrality_deviation": neutrality_violation,
        "artifacts": [str(sweep_path.relative_to(ROOT)), str(summary_path.relative_to(ROOT))],
    }
    (results / "mirror_eatp_oracle_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    print()
    print(f"asymmetric equal-budget wins : {metadata['asymmetric_equal_budget_wins']}/{len(asym)}")
    print(f"symmetric neutrality max dev : {neutrality_violation:.3e}")
    print(f"wrote {sweep_path.relative_to(ROOT)} ({len(sweep_rows)} rows)")
    print(f"wrote {summary_path.relative_to(ROOT)} ({len(summary_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
