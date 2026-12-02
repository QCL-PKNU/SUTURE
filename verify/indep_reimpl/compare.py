"""Compare my simulator with the published CSVs for gcp_p24_s0 across the whole lam grid.
For each (arm, lam): my N-seed distribution, the CSV 12-seed mean, and where the CSV mean
falls in the distribution of 12-seed means bootstrapped from MY runs (two-sided p)."""
import os, sys, csv, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim
ROOT = sim.ROOT
def read(fn, arm):
    out = {}
    with open(os.path.join(ROOT, "results", fn)) as fh:
        for r in csv.DictReader(fh):
            if r["instance"] == "gcp_p24_s0" and r["arm"] == arm and r["shots"] == "64":
                out.setdefault(float(r["lam"]), []).append((float(r["on_path_final"]), float(r["f_mean"]), float(r["reg_cost"])))
    return {k: np.array(v) for k, v in out.items()}
pb = sim.load_problem(); path = sim.ideal_states(pb)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
rng = np.random.default_rng(99)
jobs = [("st_hbma", "e2_soft_det_iter3.csv", "st_hbma", dict()),
        ("suture_c", "e2_soft_det_iter2.csv", "suture_c", dict()),
        ("st_hbma", "e2_soft_det_iter3.csv", "st_bma", dict(use_prior=False))]
for arm, fn, csv_arm, kw in jobs:
    pub = read(fn, csv_arm)
    for lam in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
        tabs = sim.load_tables(lam)
        n_here = N if arm == "st_hbma" else max(48, N // 4)
        rs = [sim.run(pb, path, lam, arm, 5_500_000 + 100000 * int(round(lam * 10)) + s + (777 if kw else 0), tabs=tabs, **kw) for s in range(n_here)]
        op = np.array([r["on_path_final"] for r in rs]); fm = np.array([r["f_mean"] for r in rs]); rc = np.array([r["reg_cost"] for r in rs])
        p = pub[lam]
        boot = op[rng.integers(0, n_here, size=(20000, len(p)))].mean(axis=1)
        pm = p[:, 0].mean()
        pval = min(1.0, 2 * min((boot <= pm + 1e-12).mean(), (boot >= pm - 1e-12).mean()))
        zf = (p[:, 1].mean() - fm.mean()) / (fm.std(ddof=1) / np.sqrt(len(p)))
        zc = (p[:, 2].mean() - rc.mean()) / (rc.std(ddof=1) / np.sqrt(len(p))) if rc.std() > 0 else float("nan")
        print(f"{csv_arm:8s} lam={lam:4g} | MINE n={n_here}: on_path median={np.median(op):.3f} mean={op.mean():.4f} P(<1)={np.mean(op<1):.3f} P(<0.9)={np.mean(op<0.9):.3f} "
              f"f_mean={fm.mean():.4f} cost={rc.mean():.3f} | CSV n={len(p)}: median={np.median(p[:,0]):.3f} mean={pm:.4f} n(<1)={int((p[:,0]<1).sum())} f_mean={p[:,1].mean():.4f} cost={p[:,2].mean():.3f} "
              f"| boot p(on_path mean)={pval:.3f} z(f_mean)={zf:+.2f} z(cost)={zc:+.2f}", flush=True)
