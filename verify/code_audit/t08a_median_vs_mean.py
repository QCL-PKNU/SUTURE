"""(8) is the 'median on-path' statistic hiding failures?  multinomial redraw -> fixation (0 or 1)."""
import pandas as pd, numpy as np, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pd.set_option("display.width", 250)
m = pd.read_csv(os.path.join(ROOT, "results/e7_soft_det_confirm_multi.csv"))
k = pd.read_csv(os.path.join(ROOT, "results/e7_soft_det_confirm_keep.csv"))
for arm in ("st_bma", "st_hbma", "st_em"):
    rows = []
    for (n, lam), g in m[m.arm == arm].groupby(["n", "lam"]):
        h = k[(k.arm == arm) & (k.n == n) & (k.lam == lam)]
        v = g.on_path_final.values
        rows.append(dict(n=n, lam=lam, multi_median=np.median(v), multi_mean=v.mean(),
                         multi_frac_zero=(v < 0.05).mean(), multi_frac_one=(v > 0.95).mean(),
                         keep_median=h.on_path_final.median(), keep_mean=h.on_path_final.mean(), chains=len(v)))
    t = pd.DataFrame(rows).round(3)
    print(f"\n== {arm}: on_path_final, multinomial redraw vs keep (e7 confirm CSVs, S=64)")
    print(t[(t.n.isin([24, 72, 120]))].to_string(index=False))
