"""Tighter version of t08c for bma/hbma only (independent seeds per cell, 96 chains per cell per side)."""
from t08c_funcs import *
from scipy.stats import mannwhitneyu
NS = 48
tot_z = []
for lam in (4.0, 8.0):
    for mode in ("bma", "hbma"):
        for keep in (True, False):
            mine, lib = [], []
            for k, name in enumerate(("gcp_p12_s0", "gcp_p12_s2")):
                inst0 = [i for i in soft if i.name == name][0]
                th = tl.train_deterministic(inst0, seed=0)["theta"]
                det = inst0.with_theta(th); path = tl.ideal_path(det)
                chan = tl.Channel(det, store, lam); dem = tl.Dem(det, store, lam)
                tag = int(lam * 10) * 1000 + (1 if mode == "bma" else 2) * 100 + int(keep) * 10 + k
                mine += [my_chain(inst0, th, lam, mode, 64, np.random.default_rng([s, tag, 1]), keep) for s in range(NS)]
                lib += [tl.run_chain(det, chan, "st_" + mode, 64, np.random.default_rng([s, tag, 2]), dem=dem, path=path,
                                     resample="keep" if keep else "multinomial")[0]["on_path_final"] for s in range(NS)]
            mine, lib = np.array(mine), np.array(lib)
            se = np.sqrt(mine.var(ddof=1) / len(mine) + lib.var(ddof=1) / len(lib))
            z = (mine.mean() - lib.mean()) / se
            p = mannwhitneyu(mine, lib).pvalue
            tot_z.append(z)
            print(f"lam={lam} st_{mode:4s} {'keep ' if keep else 'multi'}: independent {mine.mean():.3f} | trajlib {lib.mean():.3f} | z={z:+.2f} | MWU p={p:.2f} (n={len(mine)} each)")
print("sum z / sqrt(k) =", round(float(np.sum(tot_z) / np.sqrt(len(tot_z))), 2))
