import os, sys, pickle
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import trajlib as tl

soft, lams = tl.load_soft()
print("soft lams", lams)
for i in soft:
    print(i.name, "n", i.n, "T", i.T, "seed_col", sorted(set(np.flatnonzero(i.seed_bits) % 3)),
          "chain[:6]", i.meta["chain"][:6], "sin2 uniq", np.unique(np.round(np.sin(i.theta) ** 2, 3))[:8])
kv = tl.load_kv()
for i in kv:
    ms = sorted({len(A) for A in i.active})
    print(i.name, "n", i.n, "T", i.T, "active sizes", ms, "|F|", len(i.meta["F_bits"]), "best", i.meta["best_cost"])
store = tl.ChannelStore(os.path.join(ROOT, "results", "channels_soft.pkl"))
print("store keys", len(store.data))
ks = list(store.data.keys())
from collections import Counter
print(Counter(k[0] for k in ks))
print("thetas sample", sorted({k[1] for k in ks})[:10], "...", len({k[1] for k in ks}))
k0 = ((0, 1), 0.0)
print("lams for", k0, sorted(store.data[k0].keys()) if k0 in store.data else None)
print("restrs", {l: sorted(tuple(r) for r in d.keys()) for l, d in store.data[k0].items()} if k0 in store.data else None)
