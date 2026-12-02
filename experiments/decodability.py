"""Pre-execution decodability of a transition from its DEM tables.

For each (|A|, lam): Chernoff information C between P(y_A|stay) and P(y_A|fire) (readout
included).  A consensus over n live shots confuses "never fires" with "always fires" with
probability about exp(-n C), so  n_1% = ln(100)/C  shots are needed for a 1% error per segment."""
import sys, os, pickle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np, pandas as pd
from chanbuild import apply_readout, p_ro_of

if len(sys.argv) < 2:
    sys.exit("usage: decodability.py results/channels_*.pkl   (channel tables written by build_channels.py / run_grid.py)")
rows = []
for path in sys.argv[1:]:
    store = pickle.load(open(path, "rb"))
    for (hdi, th), ent in store.items():
        if abs(th) > 1e-9:
            continue
        other = store.get((hdi, round(float(np.pi / 2), 10)))
        if other is None:
            continue
        m = len(hdi)
        a = bytes(1 - h for h in hdi)
        for lam, d in ent.items():
            if a not in d or lam not in other or a not in other[lam]:
                continue
            p0 = apply_readout(d[a], m, p_ro_of(lam)); p1 = apply_readout(other[lam][a], m, p_ro_of(lam))
            ss = np.linspace(0.01, 0.99, 99)
            C = float((-np.log(np.sum(p0[None, :] ** ss[:, None] * p1[None, :] ** (1 - ss[:, None]), axis=1))).max())
            rows.append(dict(A=m, lam=lam, tv=0.5 * np.abs(p0 - p1).sum(), chernoff=C))
df = pd.DataFrame(rows).groupby(["A", "lam"]).mean()
df["shots_for_1pct"] = np.ceil(np.log(100) / df.chernoff)
pd.set_option("display.width", 200)
print(df.tv.unstack("lam").round(3).to_string())
print(df.shots_for_1pct.unstack("lam").to_string())
