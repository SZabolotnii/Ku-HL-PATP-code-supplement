#!/usr/bin/env python3
"""Stages B and C of ``Spec_HLPATP.md``: Monte Carlo for HL-PATP.

``--pilot`` runs the mandatory gate before any publication claim.  ``--publication``
runs the full paired design.  Both write replication-level rows, a summary with
paired bootstrap confidence intervals, and metadata.

Confirmation rule (specification 18.3): an advantage counts only when the upper
end of the paired bootstrap CI for the trace MSE ratio lies strictly below one.
Point estimates below one without CI support are not reported as wins.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

try:
    from hl_patp_core import OneSidedMoments, standardized_aepd
    from hl_patp_experiment import METHOD_ORDER, run_study, summarise
except ModuleNotFoundError:  # pragma: no cover
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from hl_patp_core import OneSidedMoments, standardized_aepd  # type: ignore
    from hl_patp_experiment import METHOD_ORDER, run_study, summarise  # type: ignore

ROOT = Path(__file__).resolve().parents[1]


def load_scenarios(config: dict) -> list[dict]:
    scenarios: list[dict] = []
    seen: set[str] = set()
    for manifest_name in config["scenario_manifests"]:
        manifest = json.loads((ROOT / manifest_name).read_text())
        for entry in manifest["scenarios"]:
            if entry["id"] in seen:
                continue
            seen.add(entry["id"])
            law = standardized_aepd(
                float(entry["tau"]),
                float(entry["p_left"]),
                float(entry["p_right"]),
                name=f"AEPD-{entry['id']}",
            )
            scenarios.append(
                {
                    "id": entry["id"],
                    "tau": float(entry["tau"]),
                    "p_left": float(entry["p_left"]),
                    "p_right": float(entry["p_right"]),
                    "role": entry.get("role", ""),
                    "symmetric": bool(law.symmetric),
                    "oracle_moments": OneSidedMoments(law),
                }
            )
    return scenarios


#: Two-piece Cauchy panel required by specification 16.4 and 17.2.  Scale pairs
#: are deliberately asymmetric so the panel probes the same asymmetry axis as
#: the AEPD family, but with no finite variance anywhere.
CAUCHY_PANEL = (
    {"id": "C-sym-1", "scale_left": 1.0, "scale_right": 1.0},
    {"id": "C-asym-2", "scale_left": 1.0, "scale_right": 2.0},
    {"id": "C-asym-4", "scale_left": 1.0, "scale_right": 4.0},
    {"id": "C-mirror-2", "scale_left": 2.0, "scale_right": 1.0},
    {"id": "C-narrow", "scale_left": 0.5, "scale_right": 1.5},
)


def cauchy_scenarios() -> list[dict]:
    return [
        {**entry, "family": "cauchy2", "symmetric": entry["scale_left"] == entry["scale_right"]}
        for entry in CAUCHY_PANEL
    ]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)


def run_cauchy_panel(
    config: dict, reps: int, sizes: tuple[int, ...], bootstrap_reps: int, seed: int
) -> int:
    """Infinite-variance robustness panel: median metrics, no efficiency claims."""
    from hl_patp_experiment import summarise_median

    scenarios = cauchy_scenarios()
    print(
        f"HL-PATP Cauchy panel: {len(scenarios)} scale pairs, "
        f"N={list(sizes)}, reps={reps}"
    )
    rows = run_study(
        scenarios=scenarios,
        sample_sizes=sizes,
        reps=reps,
        seed=seed,
        config=config,
        order=int(config["order"]),
    )
    summary = summarise_median(rows, bootstrap_reps=bootstrap_reps, seed=seed + 1)

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    replication_path = results / "mirror_eatp_cauchy_replications.csv"
    summary_path = results / "mirror_eatp_cauchy_summary.csv"
    write_csv(replication_path, rows)
    write_csv(summary_path, summary)

    worst_fallback = max(
        (r["fallback_rate"] for r in summary if r["method"].startswith("mirror")), default=0.0
    )
    worst_catastrophe = max((r["catastrophic_rate"] for r in summary), default=0.0)
    metadata = {
        "study_id": "mirror_eatp_cauchy_panel",
        "stage": "robustness panel (infinite variance)",
        "scale_pairs": [dict(entry) for entry in CAUCHY_PANEL],
        "sample_sizes": list(sizes),
        "replications": reps,
        "bootstrap_replications": bootstrap_reps,
        "seed": seed,
        "metrics": "median absolute error, IQR, median trace, catastrophic rate",
        "excluded_metrics": (
            "RMSE, variance factor g and PMM-relative efficiency are undefined "
            "because c_2 does not exist for this family"
        ),
        "catastrophic_threshold_squared_trace": 1.0,
        "max_mirror_fallback_rate": float(worst_fallback),
        "max_catastrophic_rate": float(worst_catastrophe),
        "artifacts": [
            str(replication_path.relative_to(ROOT)),
            str(summary_path.relative_to(ROOT)),
        ],
    }
    (results / "mirror_eatp_cauchy_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print()
    print(f"max HL-PATP fallback rate : {worst_fallback:.3f}")
    print(f"max catastrophic rate    : {worst_catastrophe:.3f}")
    print(f"wrote {summary_path.relative_to(ROOT)} ({len(summary)} rows)")
    return 0


def parse_sizes(value: str) -> tuple[int, ...]:
    sizes = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not sizes or any(size < 20 for size in sizes):
        raise argparse.ArgumentTypeError("sample sizes must be integers >= 20")
    return sizes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--publication", action="store_true")
    parser.add_argument(
        "--cauchy",
        action="store_true",
        help="run the infinite-variance robustness panel with median metrics only",
    )
    parser.add_argument("--reps", type=int, default=None)
    parser.add_argument("--sample-sizes", type=parse_sizes, default=None)
    parser.add_argument("--scenario", action="append", default=[])
    parser.add_argument("--bootstrap-reps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--tag", type=str, default=None)
    args = parser.parse_args()

    if args.pilot and args.publication:
        parser.error("choose either --pilot or --publication")
    config = json.loads((ROOT / "configs/hl_patp.json").read_text())

    publication = bool(args.publication)
    tag = args.tag or ("" if publication else "pilot")
    reps = args.reps or (config["publication_reps"] if publication else config["pilot_reps"])
    sizes = args.sample_sizes or tuple(
        config["sample_sizes"] if publication else config["pilot_sample_sizes"]
    )
    bootstrap_reps = args.bootstrap_reps or (
        config["bootstrap_reps"] if publication else config["pilot_bootstrap_reps"]
    )
    seed = args.seed if args.seed is not None else int(config["seed"])

    if args.cauchy:
        return run_cauchy_panel(config, reps, sizes, bootstrap_reps, seed)

    scenarios = load_scenarios(config)
    if args.scenario:
        wanted = set(args.scenario)
        scenarios = [s for s in scenarios if s["id"] in wanted]
        if not scenarios:
            parser.error("no scenario matched --scenario")

    print(
        f"HL-PATP {'publication' if publication else 'pilot'} run: "
        f"{len(scenarios)} scenarios, N={list(sizes)}, reps={reps}"
    )
    rows = run_study(
        scenarios=scenarios,
        sample_sizes=sizes,
        reps=reps,
        seed=seed,
        config=config,
        order=int(config["order"]),
    )
    summary = summarise(rows, bootstrap_reps=bootstrap_reps, seed=seed + 1)

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    prefix = f"mirror_eatp_{tag}_" if tag else "mirror_eatp_"
    replication_path = results / f"{prefix}replications.csv"
    summary_path = results / f"{prefix}summary.csv"
    write_csv(replication_path, rows)
    write_csv(summary_path, summary)

    # --- gate read-out -------------------------------------------------
    asymmetric = {s["id"] for s in scenarios if not s["symmetric"]}
    confirmed_vs_patp = sorted(
        {
            (r["scenario"], r["sample_size"])
            for r in summary
            if r["method"] == "mirror_grid"
            and r["scenario"] in asymmetric
            and r.get("confirmed_better_than_patp")
        }
    )
    confirmed_vs_pmm2 = sorted(
        {
            (r["scenario"], r["sample_size"])
            for r in summary
            if r["method"] == "mirror_grid"
            and r["scenario"] in asymmetric
            and r.get("confirmed_better_than_pmm2")
        }
    )
    symmetric_harm = [
        r
        for r in summary
        if r["method"] == "mirror_grid"
        and r["scenario"] not in asymmetric
        and np.isfinite(r.get("trace_mse_ratio_vs_patp_lo", np.nan))
        and r["trace_mse_ratio_vs_patp_lo"] > 1.0
    ]
    fallback_max = max(
        (r["fallback_rate"] for r in summary if r["method"].startswith("mirror")), default=0.0
    )

    metadata = {
        "study_id": config["study_id"],
        "stage": "C (publication)" if publication else "B (pilot)",
        "scenarios": len(scenarios),
        "asymmetric_scenarios": len(asymmetric),
        "sample_sizes": list(sizes),
        "replications": reps,
        "bootstrap_replications": bootstrap_reps,
        "seed": seed,
        "order": int(config["order"]),
        "feasible_alpha_floor": config["feasible_alpha_floor"],
        "condition_limit": config["condition_limit"],
        "methods": list(METHOD_ORDER),
        "trace_definition": "squared Euclidean error of (A, Omega, Phi) against the true theta",
        "confirmation_rule": "upper end of the paired bootstrap CI for the trace MSE ratio < 1",
        "common_random_numbers": "shared uniforms across methods and scenarios",
        "mirror_grid_confirmed_better_than_patp": [list(x) for x in confirmed_vs_patp],
        "mirror_grid_confirmed_better_than_pmm2": [list(x) for x in confirmed_vs_pmm2],
        "symmetric_cells_with_confirmed_harm": [
            [r["scenario"], r["sample_size"]] for r in symmetric_harm
        ],
        "max_mirror_fallback_rate": float(fallback_max),
        "artifacts": [
            str(replication_path.relative_to(ROOT)),
            str(summary_path.relative_to(ROOT)),
        ],
    }
    (results / f"{prefix}metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    print()
    print(f"confirmed better than PATP (asymmetric cells): {len(confirmed_vs_patp)}")
    print(f"confirmed better than PMM2 (asymmetric cells): {len(confirmed_vs_pmm2)}")
    print(f"symmetric cells with confirmed harm          : {len(symmetric_harm)}")
    print(f"max HL-PATP fallback rate                     : {fallback_max:.3f}")
    print(f"wrote {replication_path.relative_to(ROOT)} ({len(rows)} rows)")
    print(f"wrote {summary_path.relative_to(ROOT)} ({len(summary)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
