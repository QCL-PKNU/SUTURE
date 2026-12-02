import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim
pb = sim.load_problem(); path = sim.ideal_states(pb)
lam = 2.0
tabs = sim.load_tables(lam)
for base, N in ((7_500_000, 300), (11_100_000, 600), (123_456_789, 600)):
    rs = [sim.run(pb, path, lam, "st_hbma", base + s, tabs=tabs, trace=True) for s in range(N)]
    op = np.array([r["on_path_final"] for r in rs]); h2 = np.array([r["n_h2"] for r in rs])
    bad = np.flatnonzero(op < 1)
    print(f"base={base} N={N} P(<1)={np.mean(op<1):.4f} chains with H2={np.mean(h2>0):.4f} H2 picks={h2.sum()} bad idx={bad.tolist()[:30]}")
    # blocks of 100
    print("   per-100 blocks: n(<1) =", [int((op[i:i+100] < 1).sum()) for i in range(0, N, 100)], " H2 picks =", [int(h2[i:i+100].sum()) for i in range(0, N, 100)])
