import pickle, numpy as np
from pathlib import Path
P = Path("third_party/SUTURE/suture/packs")
np.set_printoptions(precision=4, suppress=True, linewidth=160)
b = pickle.load(open(P / "scale_bundle.pkl", "rb"))
print("scale lams", b["lams"])
for d in b["instances"]:
    th = np.asarray(d["params"])
    s2 = np.sin(th) ** 2
    print(d["name"], "v", d["v"], "n", d["v"]*3, "E", len(d["edges"]), "chain", len(d["chain"]),
          "sin2 quantiles", np.round(np.quantile(s2, [0, .25, .5, .75, 1]), 3),
          "frac near 0/1:", round(float(np.mean((s2 < .05) | (s2 > .95))), 2))
d = b["instances"][0]
print("channels keys", list(d["channels"].keys())[:3], type(d["channels"][1.0]), d["channels"][1.0].keys())
print("T shape", d["channels"][1.0]["T"].shape, "p_ro", d["channels"][1.0]["p_ro"])
print("chain[:6]", d["chain"][:6], "theta[:6]", np.asarray(d["params"])[:6])
for lam in (0.5, 1.0, 4.0):
    if lam in d["channels"]:
        print("lam", lam, "T[0] rows b_in=(from<<1|to) 00,01,10,11:\n", d["channels"][lam]["T"][0])
print()
b = pickle.load(open(P / "hard_ladder_bundle.pkl", "rb"))
print("hard lams", b["lams"])
for d in b["instances"]:
    print(d["name"], {k: (v if isinstance(v, (int, float, str)) else type(v).__name__) for k, v in d.items() if k not in ("channels",)})
    th = np.asarray(d["params"]); s2 = np.sin(th)**2
    print("   chain", len(d["chain"]), "sin2 q", np.round(np.quantile(s2, [0, .25, .5, .75, 1]), 3),
          "active sizes", sorted(set(len(a) for a in d["active_sets"])),
          "chan entries lam1:", len(d["channels"][1.0]))
d = b["instances"][0]
k0 = list(d["channels"][1.0].keys())[:4]
for k in k0:
    codes, probs = d["channels"][1.0][k]
    o = np.argsort(-probs)[:6]
    print("  key", k[0], list(k[1]), "top outs", [(bin(int(codes[i])), round(float(probs[i]), 4)) for i in o])
print()
b = pickle.load(open(P / "bench10_bundle.pkl", "rb"))
for d in b["paper_kv"]:
    th = np.asarray(d["params"]); s2 = np.sin(th)**2
    print(d["name"], "n", d["n"], "|F|", len(d["F_bits"]), "chain", len(d["chain_vecs"]),
          "active sizes", sorted(set(len(a) for a in d["active_sets"])), "sin2 q", np.round(np.quantile(s2, [0, .5, 1]), 2))
