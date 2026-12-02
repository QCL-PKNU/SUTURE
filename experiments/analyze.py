"""Paired statistics (as in the SUTURE paper: per-cell paired tests, Holm over the lam grid)."""
import sys, numpy as np, pandas as pd
from scipy.stats import binomtest, wilcoxon


def holm(ps):
    ps = np.asarray(ps, dtype=float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    m = len(ps); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def paired(df, ours, base, metric, higher_better=True, by=("n",), grid="lam"):
    """Per (by, lam): exact sign test on (instance, seed) pairs; Holm across lam within each `by`."""
    rows = []
    piv = df[df.arm.isin([ours, base])].pivot_table(index=list(by) + [grid, "instance", "seed"],
                                                    columns="arm", values=metric, aggfunc="first")
    piv = piv.fillna(0.0) if metric in ("on_path_final", "reg_opt_frac", "hit_opt_seen") else piv.dropna()
    for key, g in piv.groupby(list(by)):
        sub = []
        for lam, h in g.groupby(grid):
            d = (h[ours].astype(float) - h[base].astype(float)) * (1 if higher_better else -1)
            w, l, t = int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())
            p = binomtest(w, w + l, 0.5).pvalue if (w + l) > 0 else 1.0
            sub.append(dict(lam=lam, wins=w, losses=l, ties=t, p=p,
                            med_ours=float(h[ours].median()), med_base=float(h[base].median())))
        adj = holm([s["p"] for s in sub])
        for s, a in zip(sub, adj):
            k = key if isinstance(key, tuple) else (key,)
            rows.append(dict(**{b: kk for b, kk in zip(by, k)}, base=base, **s, p_holm=a))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit("usage: analyze.py <csv> <our_arm> <base1,base2,...> [metric1,metric2]")
    path, ours = sys.argv[1], sys.argv[2]
    bases = sys.argv[3].split(",")
    metrics = sys.argv[4].split(",") if len(sys.argv) > 4 else ["on_path_final", "hit_opt_seen"]
    df = pd.read_csv(path)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 2000)
    for metric in metrics:
        if metric not in df.columns:
            continue
        for base in bases:
            r = paired(df, ours, base, metric, higher_better=metric not in ("ARG", "reg_cost", "mtv_final"))
            r["sig"] = np.where(r.p_holm < 0.05, "*", "")
            print(f"\n### {metric}: {ours} vs {base}  (wins/losses over instance-seed pairs; Holm over lam within size)")
            t = r.assign(wl=r.wins.astype(str) + "/" + r.losses.astype(str) + r.sig).pivot(index="n", columns="lam", values="wl")
            print(t.to_string())
            print("total losses:", int(r.losses.sum()), " cells significant:", int((r.p_holm < 0.05).sum()), "/", len(r))
