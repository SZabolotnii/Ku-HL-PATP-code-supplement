"""Paired bootstrap over replications for the ratios that carry the claim."""
import glob, os, re
import numpy as np

def ci(a, b, reps=4000, seed=11):
    rng = np.random.default_rng(seed); m = a.size
    idx = rng.integers(0, m, size=(reps, m))
    r = a[idx].var(axis=1) / b[idx].var(axis=1)
    return float(a.var()/b.var()), float(np.quantile(r,0.025)), float(np.quantile(r,0.975))

pairs = [("hl3_fe","pmm5_fe","HL-PATP3 проти PMM5, обидва здійсненні"),
         ("hl3_fe","pmm3_fe","HL-PATP3 проти PMM3"),
         ("hl3_fe","hl3_or","ціна підстановки HL-PATP3"),
         ("hl3_sel","hl3_fe","ціна селектора двох контролів"),
         ("hl3_fe","patp3_fe","півосі проти одностороннього PATP3")]
files = sorted(glob.glob("results/hl_s3_slopes_*.npz"),
               key=lambda f: (re.search(r"_([A-Z0-9]+)_(\d+)\.npz",f).group(1),
                              int(re.search(r"_(\d+)\.npz",f).group(1))))
for f in files:
    cell, n = re.search(r"slopes_([A-Za-z0-9]+)_(\d+)\.npz", f).groups()
    d = np.load(f)
    print("== %s, n=%s ==" % (cell, n))
    for a,b,lab in pairs:
        if a not in d or b not in d: continue
        r,lo,hi = ci(d[a], d[b])
        verdict = "краще" if hi < 1.0 else ("гірше" if lo > 1.0 else "нічия")
        print("   %-42s %7.4f  CI [%.4f, %.4f]  %s" % (lab, r, lo, hi, verdict))
    print()
