"""Seed-pooled trajectory bias for stochastic chains.

Per (instance, lam, arm, shots): average the final-register marginals over seeds, then take the
TV distance to the exact noise-free marginals (block-wise for one-hot families).  Pooling over
seeds removes most finite-S sampling noise, so what is left is drift (bias) of the policy.
The `twin` arm is the noise-free chain sampled with the same S and seeds: its value is the
sampling floor of the metric."""
import sys, os, pickle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np, pandas as pd


def pooled_table(prefix, block=3, nblocks=None):
    df = pd.read_csv(prefix + ".csv")
    tr = pickle.load(open(prefix + ".traces.pkl", "rb"))
    surv = {(r.instance, r.lam, r.seed, r.arm, r.shots): r.survived for r in df.itertuples()}
    acc = {}
    for (name, lam, seed, arm, S), d in tr.items():
        if not surv[(name, lam, seed, arm, S)]:
            continue
        a = acc.setdefault((name, lam, arm, S), dict(sum=0.0, k=0, ideal=d["ideal_marg"]))
        a["sum"] = a["sum"] + d["marg_final"].astype(float); a["k"] += 1
    rows = []
    nmap = df.drop_duplicates("instance").set_index("instance").n.to_dict()
    fam = df.family.iloc[0]
    for (name, lam, arm, S), a in acc.items():
        m = a["sum"] / a["k"]; ideal = a["ideal"].astype(float)
        if fam in ("soft", "hard"):
            v = nmap[name] // 3 if fam == "soft" else None
            nb = v if v else int(round(ideal[: len(ideal)].sum()))  # hard: #vertices = sum of one-hot marginals
            x = m[: nb * 3].reshape(nb, 3); y = ideal[: nb * 3].reshape(nb, 3)
            tv = float(0.5 * np.abs(x - y).sum(axis=1).mean())
        else:
            tv = float(np.abs(m - ideal).mean())
        rows.append(dict(instance=name, n=nmap[name], lam=lam, arm=arm, shots=S, pooled_tv=tv, seeds=a["k"]))
    return pd.DataFrame(rows), df


if __name__ == "__main__":
    prefix = sys.argv[1]
    t, df = pooled_table(prefix)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    order = [a for a in ["purify", "suture_c", "suture_g", "coset", "st_ml", "st_em", "st_bma", "st_bmaq", "st_bms",
                         "junk_st_em", "junk_st_bma", "twin"] if a in set(t.arm)]
    order += sorted(a for a in set(t.arm) if a not in order)
    for S in sorted(t.shots.unique()):
        print(f"\n=== pooled marginal TV to the exact ideal chain (mean over instances), S={S} ===")
        print(t[t.shots == S].pivot_table(index=["n", "lam"], columns="arm", values="pooled_tv", aggfunc="mean")[order].round(3).to_string())
        d = df[df.shots == S].assign(bias=lambda d: d.reg_cost - d.ideal_cost)
        print(f"\n=== mean (register cost - ideal cost), S={S} ===")
        print(d.pivot_table(index=["n", "lam"], columns="arm", values="bias", aggfunc="mean")[order].round(2).to_string())
