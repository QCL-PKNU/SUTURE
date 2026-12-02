import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim
pb = sim.load_problem(); path = sim.ideal_states(pb)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
lams = [float(a) for a in sys.argv[2].split(",")] if len(sys.argv) > 2 else [2.0, 4.0]
for lam in lams:
    tabs = sim.load_tables(lam)
    rs = [sim.run(pb, path, lam, "st_hbma", 9_100_000 + 1000 * int(round(lam * 10)) * 0 + 100000 * int(round(lam * 10)) + s, tabs=tabs, trace=True) for s in range(N)]
    op = np.array([r["on_path_final"] for r in rs])
    h2 = np.array([r["n_h2"] for r in rs]); nl = np.array([r["n_live_seg"] for r in rs])
    wd = np.array([r["n_wrong_det"] for r in rs])
    # where do the H2 picks occur (live-segment ordinal)
    ords = []
    for r in rs:
        k = 0
        for (t, n_l, h, pi, nf) in r["diag"]:
            if h == 2: ords.append(k)
            k += 1
    ords = np.array(ords)
    # batches of 12 and 24 seeds: how often is the median >= 0.9, how often all == 1
    b12 = op[: (N // 12) * 12].reshape(-1, 12); b24 = op[: (N // 24) * 24].reshape(-1, 24)
    print(f"lam={lam:g} N={N}: median={np.median(op):.4f} mean={op.mean():.4f} sem={op.std(ddof=1)/np.sqrt(N):.4f} "
          f"P(<1)={np.mean(op<1):.4f} P(<0.9)={np.mean(op<0.9):.4f} P(==0)={np.mean(op==0):.4f} "
          f"quantiles[1%,5%,10%,25%]={np.quantile(op,[0.01,0.05,0.1,0.25]).round(3).tolist()}")
    print(f"    f_mean={np.mean([r['f_mean'] for r in rs]):.4f} live_seg/chain={nl.mean():.2f} "
          f"H2 picks/chain={h2.mean():.4f} (rate per live seg {h2.sum()/nl.sum():.5f}) chains with >=1 H2 pick={np.mean(h2>0):.4f} "
          f"wrong deterministic picks total={wd.sum()}")
    print(f"    H2-pick ordinals (live-segment index): first5 share={np.mean(ords<5) if len(ords) else float('nan'):.3f} "
          f"first10 share={np.mean(ords<10) if len(ords) else float('nan'):.3f} median ordinal={np.median(ords) if len(ords) else float('nan')}")
    print(f"    12-seed batches: all==1 in {np.mean((b12==1).all(axis=1)):.3f}, median>=0.9 in {np.mean(np.median(b12,axis=1)>=0.9):.3f}; "
          f"24-seed batches: median>=0.9 in {np.mean(np.median(b24,axis=1)>=0.9):.3f}, mean of batch means={b12.mean():.4f}")
    print("    P(on_path<1 | >=1 H2 pick)=%.3f   P(on_path<1 | no H2 pick)=%.3f" % (np.mean(op[h2>0]<1) if (h2>0).any() else float('nan'), np.mean(op[h2==0]<1)))
