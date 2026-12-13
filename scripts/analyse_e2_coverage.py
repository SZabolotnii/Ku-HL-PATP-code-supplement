#!/usr/bin/env python3
"""E2 gate: verdict on the two falsifiable predictions of §11.

P-COV               intercept coverage -> 2*Phi(z*sqrt(g)) - 1, slope nominal.
Cross-fitting Remark  regime ``cross_fit`` behaves like ``same_sample``.

Both are checked against the Monte Carlo interval of the coverage itself, not
against a point estimate, so "agrees" means "the prediction lies inside the
interval the experiment can resolve".
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(tag: str) -> list[dict]:
    path = ROOT / f"results/linear_regression_{tag}_coverage.csv"
    if not path.exists():
        print(f"missing {path.relative_to(ROOT)}; run run_e2_coverage.py first", file=sys.stderr)
        raise SystemExit(2)
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="e2")
    parser.add_argument("--level", type=int, default=95)
    args = parser.parse_args()
    rows = load(args.tag)
    lvl = args.level
    nominal = lvl / 100.0

    index = {(r["scenario"], int(r["sample_size"]), r["regime"]): r for r in rows}
    scenarios = sorted({r["scenario"] for r in rows})
    sizes = sorted({int(r["sample_size"]) for r in rows})

    print(f"E2 coverage gate (tag={args.tag}, nominal {lvl}%)\n")
    print(f"{'scenario':>8} {'N':>6} {'g':>7} {'regime':>15} "
          f"{'cov b0':>8} {'pred b0':>8} {'ok':>4}   {'cov b1':>8} {'ok':>4}")
    pcov_hits = pcov_total = 0
    slope_hits = slope_total = 0
    for scenario in scenarios:
        for size in sizes:
            for regime in ("same_sample", "external_pilot", "cross_fit"):
                row = index.get((scenario, size, regime))
                if row is None:
                    continue
                g = float(row["g_theory"])
                cov0 = float(row[f"coverage{lvl}_beta0"])
                lo0 = float(row[f"coverage{lvl}_beta0_mc_lo"])
                hi0 = float(row[f"coverage{lvl}_beta0_mc_hi"])
                pred0 = float(row[f"predicted_coverage{lvl}_beta0"])
                cov1 = float(row[f"coverage{lvl}_beta1"])
                lo1 = float(row[f"coverage{lvl}_beta1_mc_lo"])
                hi1 = float(row[f"coverage{lvl}_beta1_mc_hi"])
                ok0 = lo0 <= pred0 <= hi0
                ok1 = lo1 <= nominal <= hi1
                if regime == "same_sample":
                    pcov_total += 1
                    pcov_hits += int(ok0)
                    slope_total += 1
                    slope_hits += int(ok1)
                print(f"{scenario:>8} {size:>6} {g:>7.4f} {regime:>15} "
                      f"{cov0:>8.3f} {pred0:>8.3f} {'yes' if ok0 else 'NO':>4}   "
                      f"{cov1:>8.3f} {'yes' if ok1 else 'NO':>4}")

    print("\nPrediction P-COV (same_sample regime):")
    print(f"  intercept coverage matches 2*Phi(z*sqrt(g))-1 in {pcov_hits}/{pcov_total} cells")
    print(f"  slope coverage contains nominal {nominal:.2f} in {slope_hits}/{slope_total} cells")

    print("\nCross-fitting Remark (cross_fit vs same_sample intercept coverage):")
    gaps = []
    for scenario in scenarios:
        for size in sizes:
            a = index.get((scenario, size, "same_sample"))
            b = index.get((scenario, size, "cross_fit"))
            c = index.get((scenario, size, "external_pilot"))
            if not (a and b):
                continue
            ga = abs(float(a[f"coverage{lvl}_beta0"]) - float(b[f"coverage{lvl}_beta0"]))
            gaps.append(ga)
            extra = ""
            if c:
                extra = (f"  external_pilot={float(c[f'coverage{lvl}_beta0']):.3f}")
            print(f"  {scenario:>6} N={size:<6} same={float(a[f'coverage{lvl}_beta0']):.3f} "
                  f"cross={float(b[f'coverage{lvl}_beta0']):.3f}  |gap|={ga:.3f}{extra}")
    if gaps:
        width = float(np.mean([
            float(r[f"coverage{lvl}_beta0_mc_hi"]) - float(r[f"coverage{lvl}_beta0_mc_lo"])
            for r in rows if r["regime"] == "same_sample"
        ]))
        print(f"\n  mean |gap| = {np.mean(gaps):.4f}, max = {np.max(gaps):.4f}; "
              f"mean Monte Carlo interval width = {width:.4f}")
        verdict = "consistent with the Remark" if np.max(gaps) <= width else "NOT consistent"
        print(f"  verdict: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
