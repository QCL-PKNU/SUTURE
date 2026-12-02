"""Hidden-angle dose-response: the decoder never reads theta_t; does its batch estimate
pi_hat_t track sin^2(theta_t)?  Real device data vs junk-fed control (A0)."""
import sys, os, pickle, types
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import trajlib as tl, run_grid


def collect():
    rows = []
    for ch in ("mix0.1", "mix0.25", "paper"):
        args = types.SimpleNamespace(family="soft", chain=ch, instances="", train_seed=0)
        insts = run_grid.prepare(args)
        tr = pickle.load(open(f"results/e3_soft_{ch}.traces.pkl", "rb"))
        for (name, lam, seed, arm, S), d in tr.items():
            if arm not in ("st_em", "junk_st_em"):
                continue
            s2 = np.sin(insts[name].theta) ** 2
            p = d["pis"]
            ok = np.isfinite(p)
            for a, b in zip(s2[ok], p[ok]):
                rows.append((ch, insts[name].n, lam, arm, round(float(a), 3), float(b)))
    return pd.DataFrame(rows, columns=["chain", "n", "lam", "arm", "sin2", "pi_hat"])


if __name__ == "__main__":
    df = collect()
    df.to_parquet("results/dose_response.parquet") if False else df.to_pickle("results/dose_response.pkl")
    pd.set_option("display.width", 200)
    df["bin"] = (df.sin2 * 20).round() / 20
    out = []
    for (arm, lam), g in df.groupby(["arm", "lam"]):
        slope, icpt = np.polyfit(g.sin2, g.pi_hat, 1)
        out.append(dict(arm=arm, lam=lam, slope=round(slope, 3), intercept=round(icpt, 3),
                        rmse=round(float(np.sqrt(np.mean((g.pi_hat - g.sin2) ** 2))), 3), n=len(g)))
    print(pd.DataFrame(out).to_string(index=False))
    t = df[df.lam.isin([1.0, 4.0, 8.0])].pivot_table(index="bin", columns=["arm", "lam"], values="pi_hat", aggfunc="mean").round(3)
    print(t.to_string())
