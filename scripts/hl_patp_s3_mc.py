"""Feasible Monte Carlo for HL-PATP at S=3 on the primary linear stand.

Question left open by HL_PATP_S3_ANALYSIS_2026-09-09 section 5: the population
margin of HL-PATP3 over the classical ladder PMM5 is 0.4-6.4 per cent on
asymmetric cells, and the feasible selector may cost more than that.

Harness: the project's primary deterministic design, mean(x) = 0 and
mean(x^2) = 1, so Q_N = I_2 and the slope variance ratio against OLS estimates g
directly.  Every system is built by ``hl_patp_core``; only the harness is local.
Oracle arms use ``OneSidedMoments``, feasible arms ``SampleOneSidedMoments`` --
the same constructors, which is the point of that duck-typing.
"""
import sys; sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
import argparse, json, csv
import numpy as np
from aepd_core import standardized_aepd_rvs
from hl_patp_core import (OneSidedMoments, SampleOneSidedMoments, standardized_aepd,
                          two_sided_system, patp_system, classical_pmm_system,
                          variance_factor, condition_number, regular_alpha_floor,
                          evaluate_components, exponent)

COND_LIMIT = 1e6

def design(n):
    x = np.linspace(-1.0, 1.0, n)
    x = x - x.mean()
    x = x / np.sqrt((x**2).mean())
    return np.column_stack([np.ones(n), x])

def one_step(X, y, beta_ols, resid, system):
    """One Newton step on the estimating equation; OLS fallback on trouble."""
    F, b = system.F, system.b
    try:
        h = np.linalg.solve(F, b)
    except np.linalg.LinAlgError:
        return beta_ols, True
    kappa = float(b @ h)
    if not np.isfinite(kappa) or kappa <= 0.0:
        return beta_ols, True
    z = evaluate_components(resid, system.components, system.means)
    psi = h @ z
    try:
        step = np.linalg.solve(X.T @ X, X.T @ psi) / kappa
    except np.linalg.LinAlgError:
        return beta_ols, True
    if not np.all(np.isfinite(step)):
        return beta_ols, True
    return beta_ols + step, False


def usable(system):
    if not np.all(np.isfinite(system.F)) or not np.all(np.isfinite(system.b)):
        return False
    try:
        c = condition_number(system)
    except Exception:
        return False
    return np.isfinite(c) and c <= COND_LIMIT and np.linalg.eigvalsh(system.F).min() > 0

def alpha_grid(order, step=0.05):
    lo = regular_alpha_floor(order)
    g = [round(a,3) for a in np.arange(0.0, 1.0001, step)
         if a > lo + 1e-9 and abs(a-0.5) > 0.02]
    return g

def population_optima(mom):
    out = {}
    best = (np.inf, None)
    for a in alpha_grid(3):
        s = patp_system(mom, a, 3)
        if not usable(s): continue
        g = variance_factor(s)
        if 0 < g < best[0]: best = (g, a)
    out["patp3"] = best[1]
    best = (np.inf, None, None)
    G = alpha_grid(3)
    for ap in G:
        for am in G:
            s = two_sided_system(mom, ap, am, 3)
            if not usable(s): continue
            g = variance_factor(s)
            if 0 < g < best[0]: best = (g, ap, am)
    out["hl3"] = (best[1], best[2])
    return out


ARMS_STATIC = ("pmm3", "pmm5", "patp3", "hl3")


def run_cell(shape, n, reps, seed, opt, pop_mom):
    rng = np.random.default_rng(seed)
    X = design(n)
    beta_true = np.array([0.0, 1.0])
    sys_pop = {
        "pmm3": classical_pmm_system(pop_mom, 3),
        "pmm5": classical_pmm_system(pop_mom, 5),
        "patp3": patp_system(pop_mom, opt["patp3"], 3),
        "hl3": two_sided_system(pop_mom, opt["hl3"][0], opt["hl3"][1], 3),
    }
    est = {f"{a}_{lay}": np.empty((reps, 2))
           for a in ARMS_STATIC for lay in ("or", "fe")}
    est["ols"] = np.empty((reps, 2))
    est["hl3_sel"] = np.empty((reps, 2))
    fb = {k: 0 for k in est}
    sel_hits = []
    grid = alpha_grid(3, 0.1)
    for rep in range(reps):
        xi = standardized_aepd_rvs(n, *shape, probabilities=rng.random(n))
        y = X @ beta_true + xi
        beta_ols = np.linalg.lstsq(X, y, rcond=None)[0]
        r = y - X @ beta_ols
        est["ols"][rep] = beta_ols
        smom = SampleOneSidedMoments(r)
        for a in ARMS_STATIC:
            th, f = one_step(X, y, beta_ols, r, sys_pop[a])
            est[f"{a}_or"][rep] = th; fb[f"{a}_or"] += f
            if a == "pmm3":   s_fe = classical_pmm_system(smom, 3)
            elif a == "pmm5": s_fe = classical_pmm_system(smom, 5)
            elif a == "patp3":s_fe = patp_system(smom, opt["patp3"], 3)
            else:             s_fe = two_sided_system(smom, opt["hl3"][0], opt["hl3"][1], 3)
            if usable(s_fe):
                th, f = one_step(X, y, beta_ols, r, s_fe)
            else:
                th, f = beta_ols, True
            est[f"{a}_fe"][rep] = th; fb[f"{a}_fe"] += f
        best = (np.inf, None, None)
        for ap in grid:
            for am in grid:
                s_fe = two_sided_system(smom, ap, am, 3)
                if not usable(s_fe): continue
                g = variance_factor(s_fe)
                if 0 < g < best[0]: best = (g, ap, am)
        if best[1] is None:
            est["hl3_sel"][rep], fb["hl3_sel"] = beta_ols, fb["hl3_sel"] + 1
        else:
            s_fe = two_sided_system(smom, best[1], best[2], 3)
            th, f = one_step(X, y, beta_ols, r, s_fe)
            est["hl3_sel"][rep] = th; fb["hl3_sel"] += f
            sel_hits.append((best[1], best[2]))
    base = est["ols"][:, 1].var()
    out = []
    for k, v in est.items():
        out.append({"arm": k, "sample_size": n, "reps": reps,
                    "bias_slope": float(v[:, 1].mean() - 1.0),
                    "var_slope": float(v[:, 1].var()),
                    "g_slope": float(v[:, 1].var() / base),
                    "fallback_rate": fb[k] / reps})
    slopes = {k: v[:, 1].copy() for k, v in est.items()}
    return out, sel_hits, {a: variance_factor(sys_pop[a]) for a in ARMS_STATIC}, slopes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--sample-sizes", default="500,2000,8000")
    ap.add_argument("--seed", type=int, default=20260909)
    ap.add_argument("--cells", default="A2L,A4L,S100")
    ap.add_argument("--out", default="results/hl_patp_s3_mc.csv")
    args = ap.parse_args()
    catalogue = {"A2L": (0.50, 1.2, 3.0), "A4L": (0.30, 0.8, 3.0),
                 "S100": (0.50, 1.0, 1.0), "A0": (0.50, 2.0, 2.0)}
    rows = []
    for name in [c.strip() for c in args.cells.split(",") if c.strip()]:
        shape = catalogue[name]
        pop_mom = OneSidedMoments(standardized_aepd(*shape, name))
        opt = population_optima(pop_mom)
        print(f"== {name} shape={shape}  population optima: "
              f"PATP3 a*={opt['patp3']}, HL3 (a+,a-)={opt['hl3']}")
        for n in [int(v) for v in args.sample_sizes.split(",")]:
            block, hits, gpop, slopes = run_cell(shape, n, args.reps, args.seed, opt, pop_mom)
            np.savez(f"results/hl_s3_slopes_{name}_{n}.npz", **slopes)
            print("   n=%d  популяційні g: %s" % (
                n, {k: round(v, 4) for k, v in gpop.items()}))
            print("   %-12s %10s %10s %10s %9s" % ("arm","bias","var","g vs OLS","fallback"))
            for r in block:
                r["cell"] = name
                r["g_population"] = gpop.get(r["arm"].replace("_or","").replace("_fe",""), float("nan"))
                print("   %-12s %+10.2e %10.3e %10.4f %9.3f"
                      % (r["arm"], r["bias_slope"], r["var_slope"],
                         r["g_slope"], r["fallback_rate"]))
                rows.append(r)
            if hits:
                h = np.array(hits)
                print("   селектор HL3: медіана (a+,a-) = (%.2f, %.2f), розкид (%.2f, %.2f)"
                      % (np.median(h[:,0]), np.median(h[:,1]), h[:,0].std(), h[:,1].std()))
            print()
    import os
    os.makedirs("results", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print("written:", args.out)


if __name__ == "__main__":
    main()
