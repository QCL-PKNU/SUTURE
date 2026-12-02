"""Compact per-size summary tables from a run_grid CSV."""
import sys, pandas as pd, numpy as np
pd.set_option("display.width", 260); pd.set_option("display.max_rows", 3000); pd.set_option("display.max_columns", 60)
df = pd.read_csv(sys.argv[1])
metrics = sys.argv[2].split(",") if len(sys.argv) > 2 else ["survived", "on_path_final", "reg_opt_frac", "hit_opt_seen"]
agg = {"survived": "mean", "on_path_final": "median", "reg_opt_frac": "median", "hit_opt_seen": "mean",
       "reg_cost": "mean", "ARG": "median", "mtv_final": "mean", "f_min": "median", "on_path_mean": "median"}
order = [a for a in ["purify", "purify_last", "suture_c", "suture_g", "st_pin", "st_ml", "st_em", "st_emq",
                     "st_bma", "st_bmaq", "junk_suture_g", "junk_st_em", "junk_st_emq", "junk_st_bma", "junk_st_bmaq", "twin"]
         if a in set(df.arm)]
order += sorted(a for a in set(df.arm) if a not in order)
for m in metrics:
    if m not in df.columns:
        continue
    t = df.pivot_table(index=["n", "lam"], columns="arm", values=m, aggfunc=agg[m])[order].round(3)
    print(f"\n=== {m} ({agg[m]} over seeds x instances of that size) ===")
    print(t.to_string())
