"""Summary of the paper-trained family packs (FLP / KPP / SCP).

  python experiments/fam_summary.py [--arm st_hbmas] results/e6_fam_s1024_keep.csv ...
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from analyze import paired
import trajlib as tl

pd.set_option("display.width", 240); pd.set_option("display.max_rows", 400)
amax = {i.name: max(len(A) for A in i.active) for i in tl.load_family()}
args = sys.argv[1:]
ours = "st_hbmas"
if "--arm" in args:
    i = args.index("--arm"); ours = args[i + 1]; del args[i:i + 2]
for path in args:
    df = pd.read_csv(path)
    df["fam"] = df.instance.str[:3]
    df["amax"] = df.instance.map(amax)
    S = sorted(df.shots.unique())
    arms = [a for a in ["purify", "suture_c", "st_ml", "st_em", "st_bma", "st_hbma", "st_hbmas", "coin", "st_hold", "junk_st_hbmas",
                        "junk_st_hbma", "twin_dev"] if a in set(df.arm)]
    print(f"\n################ {path}  shots={S}")
    io = df.groupby("instance").ideal_opt.first()
    tierA = set(io[io >= 0.85].index)
    print("Tier A (noise-free P(optimum) >= 0.85):", sorted(tierA))
    a = df[df.instance.isin(tierA)]
    print("\nTier A: mean share of final register at the optimum (noise-free value in column 'ideal')")
    t = a.pivot_table(index=["fam", "lam"], columns="arm", values="reg_opt_frac", aggfunc="mean")[arms]
    t.insert(0, "ideal", a.groupby(["fam", "lam"]).ideal_opt.mean())
    print(t.round(2).to_string())
    print("\nTier A: survival")
    print(a.pivot_table(index=["fam", "lam"], columns="arm", values="survived", aggfunc="mean")[arms].round(2).to_string())
    print("\nTier A: optimum measured at innovation level (rate over runs)")
    print(a.pivot_table(index=["fam", "lam"], columns="arm", values="hit_opt_innov", aggfunc="mean")[arms].round(2).to_string())
    print("\nAll packs: mean (register cost - noise-free cost)")
    d = df.assign(bias=df.reg_cost - df.ideal_cost)
    print(d.pivot_table(index=["fam", "lam"], columns="arm", values="bias", aggfunc="mean")[arms].round(2).to_string())
    if ours not in set(df.arm):
        print(f"\n(arm {ours} is not in this file: no paired tests)")
        continue
    print(f"\nTier A by largest active set: {ours} mean optimum share / noise-free")
    print(a[a.arm == ours].assign(rel=lambda x: x.reg_opt_frac / x.ideal_opt).pivot_table(index="amax", columns="lam", values="rel", aggfunc="mean").round(2).to_string())
    for base in ("purify", "suture_c"):
        if base in set(df.arm):
            r = paired(a, ours, base, "reg_opt_frac", by=("fam",))
            r["wl"] = r.wins.astype(str) + "/" + r.losses.astype(str) + np.where(r.p_holm < 0.05, "*", "")
            print(f"\nTier A paired sign test on optimum share, {ours} vs {base} (wins/losses, * Holm p<0.05):")
            print(r.pivot(index="fam", columns="lam", values="wl").to_string())
