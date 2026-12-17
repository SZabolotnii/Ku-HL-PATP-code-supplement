# Ku-HL-PATP code supplement

[![Lean](https://github.com/SZabolotnii/Ku-HL-PATP-code-supplement/actions/workflows/lean.yml/badge.svg)](https://github.com/SZabolotnii/Ku-HL-PATP-code-supplement/actions/workflows/lean.yml)

Code, configurations, frozen results and Lean sources for the manuscript

**Half-Line PATP: Exact Structure of the Two-Sided Extension of a Signed-Parity
Fractional Polynomial Dictionary**
*Serhii Zabolotnii* (preprint; the link will be added when it is posted).

The manuscript lifts the one-parameter PATP dictionary to the half-line: each
semi-axis of the regression residual gets its own control, `alpha+` and `alpha-`.
It proves the exact structure of the resulting dictionary and tests the feasible
estimators by Monte Carlo at declared claim levels.

## Start here

```sh
pip install -r requirements.txt
python scripts/verify_theory.py           # 50 symbolic and quadrature checks, 2-3 minutes
python scripts/build_paper_assets.py      # every table and figure, from results/ only
python -m unittest discover -s tests      # 89 unit and regression tests, about 3 minutes
```

`build_paper_assets.py` reads only the frozen files in `results/` and writes the
manuscript's tables and figures to `paper_assets/`. It never re-runs a simulation.
It asserts anchor values at build time (the Cramér–Rao floor of cell A4 to 1e-6,
Gaussian flatness of the oracle sweep to 1e-9, the E4c and E4d verdict marks), so a
drifted result file fails the build.

## Map: manuscript object → result file → script

| Manuscript | Result file(s) in `results/` | Produced by |
|---|---|---|
| Table 1 (CR floors vs. attainable ladder) | `pa1_aepd_prior_art_ceiling.txt` | `explore/aepd_prior_art_ceiling.py` |
| Table 2, Figure 3 (unimodality of g(k)) | `e5b_kink_unimodality.txt`, `e5c_kink_unimodality_panel.txt` | `explore/kink_curvature.py` (E5b), `explore/kink_unimodality_panel.py` (E5c) |
| Section 7, median-kink numbers | `e5_median_kink.txt`, `e5_kink_curvature.txt` | `explore/median_kink.py`, `explore/kink_curvature.py` |
| Table 3 (E1, feasible-vs-oracle slope ratios) | `linear_regression_pilot_*`, `linear_regression_pilot_theory_gap.csv` | `scripts/run_mc_linear_regression.py --pilot`, `scripts/analyse_e1_theory_gap.py` |
| Table 4 (E2, coverage in three regimes) | `linear_regression_e2_*` | `scripts/run_e2_coverage.py --reps 2000 --tag e2`, `scripts/analyse_e2_coverage.py` |
| Theorem T13 check (pilot-ratio sweep, A2L, N = 4000) | `linear_regression_t13_rho{1,2,4,16}_*` | `scripts/run_e2_coverage.py --pilot-ratio R --tag t13_rhoR` |
| Section 8, S = 3 with data-chosen controls | `hl_patp_s3_mc.csv`, `hl_s3_slopes_*.npz`, `hl_patp_s3_mc_ratios.txt` | `scripts/hl_patp_s3_mc.py`, `scripts/analyse_hl_patp_s3_mc.py` |
| Tables 5–6 (E4c, equal-budget ablation; M = 1000, seed 20260814) | `e4c_feasible_ablation*.{txt,csv}` | `explore/e4_feasible.py --full` |
| Table 7, Figure 4 (E4d, oracle-nuisance twins) | `e4d_nuisance_premium*.{txt,csv}` | `explore/e4d_nuisance_premium.py --full` |
| E4a/E4b (oracle ladder vs. shift) | `e4_ladder_vs_shift.txt` | `explore/e4_ladder_vs_shift.py` |
| Section 6, centring conventions and the intercept | `e2b_centring_conventions.txt`, `e2c_uncentred_intercept.txt` | `explore/e2b_centring_conventions.py`, `explore/e2c_uncentred_intercept.py` |
| Table 8 (infinite-variance panel) | `mirror_eatp_cauchy_*` | `scripts/run_mc_hl_patp.py` |
| Figure 1 (oracle surface, S = 2) | `mirror_eatp_oracle_*` | `scripts/run_oracle_gate_hl_patp.py` |
| Figure 2 (conditioning ceiling) | `conditioning_rate_tables.md` | measured values; parsed by `build_paper_assets.py` |

Seeds, replication counts and sample sizes of every Monte Carlo run are stored in the
matching `*_metadata.json`. The `explore/` scripts print their report to standard
output; the `.txt` files in `results/` are those reports. Without `--full`, `e4_feasible.py`
and `e4d_nuisance_premium.py` run a small pilot and write to `scratch/`, leaving the frozen
results untouched.

The prefix `mirror_eatp_` is the project's earlier working name for HL-PATP; the files
were kept under that name so that their recorded hashes and metadata stay valid. A few
`.txt` reports and the Lean comments are in Ukrainian; the numbers and identifiers are not
affected.

## Layout

```
aepd_core.py        AEPD noise laws: densities, moments, sampling
scripts/            core library (hl_patp_core.py, hl_patp_experiment.py),
                    theory checks, Monte Carlo drivers, asset builder
explore/            the E2b/E2c, E4, E5 and prior-art studies
configs/            scenario panels (AEPD S = 2 and S = 3, linear regression)
results/            frozen result files behind every reported number
tests/              unittest suite
Lean/               Lean 4 formalization of the algebraic layer (lakefile.lean)
```

## Lean layer

```sh
lake exe cache get && lake build
bash <(curl -sL https://raw.githubusercontent.com/SZabolotnii/lean-ci/v1/scripts/audit-axioms.sh) PATP HLPATP   # axiom audit
```

The axiom audit lists the axioms behind every declaration in `PATP` and `HLPATP` and
fails on anything beyond `propext`, `Classical.choice` and `Quot.sound`, so a `sorry`,
a `native_decide` or a declared `axiom` fails it. CI
([lean-ci](https://github.com/SZabolotnii/lean-ci)) runs the build and the audit on
every push and pull request (badge above).

Lean 4 `v4.26.0` with Mathlib `v4.26.0` (see `lean-toolchain`, `lake-manifest.json`).
It machine-checks the algebra of the exponent map and the dictionary: nesting on the
diagonal, the exact regular-domain thresholds, and the PATP anchors. Matrix-analytic
statements and everything probabilistic are outside it; a Lean theorem here certifies
algebra, never asymptotics.

## Licence

MIT, see `LICENSE`.
