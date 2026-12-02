import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim
pb = sim.load_problem(); path = sim.ideal_states(pb)
lam = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
tabs = sim.load_tables(lam)
truth_fire = np.sin(pb["theta"]) ** 2 > 0.5
for base, N in ((7_500_000, 300), (11_100_000, 600), (123_456_789, 600)):
    n_pick = n_dev = n_bad = 0; ext_times = []; after = []
    for s in range(N):
        r = sim.run(pb, path, lam, "st_hbma", base + s, tabs=tabs, trace=True)
        tr = r["trace"]
        for (t, nl, h, pi, nf) in r["diag"]:
            if h == 2:
                n_pick += 1
                wrong = (nl - nf) if truth_fire[t] else nf       # shots decoded off the ideal move
                if wrong > 0:
                    n_dev += 1
                after.append((wrong, round(float(tr[t]), 3), T_left := len(tr) - 1 - t, round(float(tr[-1]), 3)))
        n_bad += r["on_path_final"] < 1
    a = np.array(after)
    print(f"base={base}: H2 picks={n_pick}, picks that sent >=1 shot off-path={n_dev}, chains bad at end={n_bad}")
    print("   mean wrong shots per pick = %.2f ; mean on-path right after pick = %.3f ; mean segments left = %.1f ; share of picks with final<1 = %.3f"
          % (a[:, 0].mean(), a[:, 1].mean(), a[:, 2].mean(), (a[:, 3] < 1).mean()))
    print("   picks with >=1 wrong shot:", [tuple(x) for x in a[a[:, 0] > 0][:14].tolist()])
