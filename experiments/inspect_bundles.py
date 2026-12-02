import pickle, sys, numpy as np
from pathlib import Path
P = Path("third_party/SUTURE/suture/packs")
def desc(o, depth=0, maxd=3):
    pad = "  " * depth
    if isinstance(o, dict):
        ks = list(o.keys())
        print(f"{pad}dict[{len(ks)}] keys sample: {ks[:8]}")
        if depth < maxd:
            for k in ks[:3]:
                print(f"{pad} [{k!r}] ->", end=" "); desc(o[k], depth+1, maxd)
    elif isinstance(o, (list, tuple)):
        print(f"{pad}{type(o).__name__}[{len(o)}]")
        if o and depth < maxd: desc(o[0], depth+1, maxd)
    elif isinstance(o, np.ndarray):
        print(f"{pad}ndarray {o.shape} {o.dtype}")
    else:
        s = repr(o); print(f"{pad}{type(o).__name__}: {s[:80]}")
for name in ["scale_bundle.pkl", "hard_ladder_bundle.pkl", "bench10_bundle.pkl", "hard_bundle.pkl", "heron_channel_bundle.pkl", "fake_heron_bundle.pkl", "families_eval_bundle.pkl"]:
    print("=" * 20, name)
    with open(P / name, "rb") as fh:
        b = pickle.load(fh)
    desc(b)
