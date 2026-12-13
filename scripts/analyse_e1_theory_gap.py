#!/usr/bin/env python3
"""E1 gate: does the linear harness reproduce the theoretical oracle ``g``?

Theorem T10 predicts ``Avar(sqrt(N) beta1_hat) = 1/kappa`` and, because the
primary design has ``Q_N = I_2`` exactly, a slope variance ratio against OLS of
exactly ``g``.  Corollary T11' predicts the same limit for the feasible
one-step.  This script confronts both predictions with a completed run of
``run_mc_linear_regression.py`` and writes a machine-readable artifact.

It checks, not asserts: a wide pilot interval that merely *covers* ``g`` is
weak evidence, and the output reports the interval width so that weakness stays
visible.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from hl_patp_core import (  # noqa: E402
    OneSidedMoments,
    exponent,
    regular_alpha_floor,
    standardized_aepd,
)
from hl_patp_experiment import (  # noqa: E402
    feasible_alpha_grid,
    select_mirror_grid,
    select_patp_grid,
)
from hl_patp_core import full_line_system, two_sided_system, variance_factor  # noqa: E402
from run_mc_hl_patp import load_scenarios  # noqa: E402

ORACLE_METHODS = ("mirror_oracle", "patp_oracle")
FEASIBLE_METHODS = ("mirror_fixed", "mirror_grid", "pmm2_feasible", "patp_feasible")


def theoretical_g(scenario: dict, config: dict, order: int) -> dict:
    """Population ``g`` at the controls the oracle methods actually use."""
    law = standardized_aepd(
        float(scenario["tau"]), float(scenario["p_left"]), float(scenario["p_right"])
    )
    moments = OneSidedMoments(law)
    limit = float(config["condition_limit"])
    floor = max(regular_alpha_floor(order), float(config["feasible_alpha_floor"]))
    grid = feasible_alpha_grid(float(config["alpha_step"]), floor)

    alpha_plus, alpha_minus, g_hl = select_mirror_grid(moments, grid, order, limit)
    alpha_patp, g_patp = select_patp_grid(moments, grid, order, limit)

    fixed_plus = float(config["fixed_alpha_plus"])
    fixed_minus = float(config["fixed_alpha_minus"])
    g_fixed = variance_factor(
        two_sided_system(moments, fixed_plus, fixed_minus, order=order), limit
    )
    return {
        "mirror_oracle": float(g_hl),
        "patp_oracle": float(g_patp),
        "mirror_fixed": float(g_fixed),
        "alpha_plus_oracle": float(alpha_plus),
        "alpha_minus_oracle": float(alpha_minus),
        "alpha_patp_oracle": float(alpha_patp),
    }


def load_summary(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def intercept_degeneracy(replications: Path) -> dict:
    """Lemma 10.1: same-sample feasible methods must not move the intercept."""
    if not replications.exists():
        return {"checked": False}
    per_key: dict[tuple, dict[str, float]] = {}
    with replications.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["scenario"], row["sample_size"], row["replication"])
            per_key.setdefault(key, {})[row["method"]] = float(row["error_beta0"])
    worst_feasible = 0.0
    worst_oracle = 0.0
    for values in per_key.values():
        if "ols" not in values:
            continue
        base = values["ols"]
        for method in FEASIBLE_METHODS:
            if method in values:
                worst_feasible = max(worst_feasible, abs(values[method] - base))
        for method in ORACLE_METHODS:
            if method in values:
                worst_oracle = max(worst_oracle, abs(values[method] - base))
    return {
        "checked": True,
        "max_feasible_intercept_shift": worst_feasible,
        "max_oracle_intercept_shift": worst_oracle,
        "lemma_10_1_holds": bool(worst_feasible < 1e-9),
        "oracle_moves_intercept": bool(worst_oracle > 1e-6),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="pilot")
    args = parser.parse_args()

    config = json.loads((ROOT / "configs/linear_regression.json").read_text())
    order = int(config["order"])
    scenarios = {scenario["id"]: scenario for scenario in load_scenarios(config)}

    summary_path = ROOT / f"results/linear_regression_{args.tag}_summary.csv"
    if not summary_path.exists():
        print(f"missing {summary_path.relative_to(ROOT)}; run the harness first", file=sys.stderr)
        return 2
    summary = load_summary(summary_path)

    theory = {sid: theoretical_g(scenario, config, order) for sid, scenario in scenarios.items()}

    rows: list[dict] = []
    for record in summary:
        method = record["method"]
        if method not in theory[record["scenario"]]:
            continue
        predicted = theory[record["scenario"]][method]
        empirical = float(record["slope_variance_ratio_vs_ols"])
        lo = float(record["slope_variance_ratio_vs_ols_lo"])
        hi = float(record["slope_variance_ratio_vs_ols_hi"])
        rows.append(
            {
                "scenario": record["scenario"],
                "sample_size": int(record["sample_size"]),
                "method": method,
                "g_theory": predicted,
                "slope_variance_ratio": empirical,
                "ci_lo": lo,
                "ci_hi": hi,
                "ci_width": hi - lo,
                "covers_theory": int(lo <= predicted <= hi),
                "signed_gap": empirical - predicted,
                "fallback_rate": float(record["fallback_rate"]),
            }
        )

    out_path = ROOT / f"results/linear_regression_{args.tag}_theory_gap.csv"
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"E1 theory gate ({args.tag}) — slope variance ratio vs theoretical g\n")
    for size in sorted({row["sample_size"] for row in rows}):
        block = [row for row in rows if row["sample_size"] == size]
        for method in ("mirror_oracle", "patp_oracle", "mirror_fixed"):
            subset = [row for row in block if row["method"] == method]
            if not subset:
                continue
            gaps = np.array([row["signed_gap"] for row in subset])
            covered = sum(row["covers_theory"] for row in subset)
            widths = np.array([row["ci_width"] for row in subset])
            print(
                f"  N={size:5d} {method:15s} "
                f"cover={covered:2d}/{len(subset):2d}  "
                f"mean_gap={gaps.mean():+.4f}  max|gap|={np.abs(gaps).max():.4f}  "
                f"mean_CI_width={widths.mean():.4f}"
            )

    degeneracy = intercept_degeneracy(ROOT / f"results/linear_regression_{args.tag}_replications.csv")
    print("\nLemma 10.1 (same-sample intercept degeneracy):")
    if degeneracy["checked"]:
        print(
            f"  feasible max |beta0 - beta0_ols| = {degeneracy['max_feasible_intercept_shift']:.3e} "
            f"-> {'HOLDS' if degeneracy['lemma_10_1_holds'] else 'VIOLATED'}"
        )
        print(
            f"  oracle-weight max |beta0 - beta0_ols| = {degeneracy['max_oracle_intercept_shift']:.3e} "
            f"-> {'moves intercept, as predicted' if degeneracy['oracle_moves_intercept'] else 'UNEXPECTEDLY frozen'}"
        )
    else:
        print("  replication file absent; skipped")

    print(f"\nwrote {out_path.relative_to(ROOT)} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
