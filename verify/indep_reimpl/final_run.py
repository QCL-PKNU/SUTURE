"""Definitive numbers.  Primary = first 24 seeds per cell; extended = N_BIG seeds (tail estimate)."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim
pb = sim.load_problem(); path = sim.ideal_states(pb)
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
out = {}
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 4), round(c + h, 4)
for lam in (2.0, 4.0):
    tabs = sim.load_tables(lam)
    for arm, N in (("st_hbma", NB), ("suture_c", 200)):
        base = 20261202 + int(lam) * 10_000_000 + (0 if arm == "st_hbma" else 5_000_000)
        rs = [sim.run(pb, path, lam, arm, base + s, tabs=tabs) for s in range(N)]
        op = np.array([r["on_path_final"] for r in rs])
        p24 = op[:24]
        rec = dict(primary24=dict(values=p24.tolist(), median=float(np.median(p24)), mean=float(p24.mean()),
                                  min=float(p24.min()), max=float(p24.max()), n_lt1=int((p24 < 1).sum())),
                   big=dict(n=N, median=float(np.median(op)), mean=float(op.mean()),
                            sem=float(op.std(ddof=1) / np.sqrt(N)),
                            n_lt1=int((op < 1).sum()), n_lt09=int((op < 0.9).sum()), n_eq0=int((op == 0).sum()),
                            ci_lt1=wilson(int((op < 1).sum()), N), ci_lt09=wilson(int((op < 0.9).sum()), N),
                            ci_eq0=wilson(int((op == 0).sum()), N),
                            max=float(op.max()),
                            f_mean=float(np.mean([r["f_mean"] for r in rs])),
                            reg_cost=float(np.mean([r["reg_cost"] for r in rs])),
                            reg_opt=float(np.mean([r["reg_opt_frac"] for r in rs]))))
        if arm == "st_hbma":
            h2 = np.array([r["n_h2"] for r in rs]); nl = np.array([r["n_live_seg"] for r in rs])
            rec["big"].update(h2_rate_per_live_seg=float(h2.sum() / nl.sum()), chains_with_h2=float(np.mean(h2 > 0)),
                              wrong_det_picks=int(sum(r["n_wrong_det"] for r in rs)),
                              p_lt1_given_h2=float(np.mean(op[h2 > 0] < 1)), p_lt1_given_no_h2=float(np.mean(op[h2 == 0] < 1)),
                              p_all12_eq1=float(np.mean(op < 1) and (1 - np.mean(op < 1)) ** 12))
        out[f"{arm}@lam{lam:g}"] = rec
        b = rec["big"]; p = rec["primary24"]
        print(f"{arm:9s} lam={lam:g} | primary 24 seeds: median={p['median']:.4f} mean={p['mean']:.4f} min={p['min']:.4f} max={p['max']:.4f} n(<1)={p['n_lt1']}"
              f" | N={N}: median={b['median']:.4f} mean={b['mean']:.4f}+-{b['sem']:.4f} n(<1)={b['n_lt1']} {b['ci_lt1']} n(<0.9)={b['n_lt09']} {b['ci_lt09']} n(==0)={b['n_eq0']} {b['ci_eq0']} max={b['max']:.3f}"
              f" f_mean={b['f_mean']:.4f} cost={b['reg_cost']:.3f}", flush=True)
        if arm == "st_hbma":
            print(f"            H2 rate/live seg={b['h2_rate_per_live_seg']:.5f} chains with H2={b['chains_with_h2']:.4f} wrong H0/H1 picks={b['wrong_det_picks']} "
                  f"P(<1|H2)={b['p_lt1_given_h2']:.3f} P(<1|no H2)={b['p_lt1_given_no_h2']:.3f} P(12 seeds all ==1)={b['p_all12_eq1']:.3f}", flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "final_numbers.json"), "w"), indent=1)
