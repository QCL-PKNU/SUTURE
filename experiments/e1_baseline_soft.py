"""E1: baseline diagnosis on the paper's soft-edge scale ladder with the paper's angles.
Checks (a) my harness reproduces the published scale_gcp.csv arms, (b) how far each published
policy's register sits from the exact noise-free chain."""
import sys, os, time, zlib
sys.path.insert(0, "src")
import numpy as np, pandas as pd
from multiprocessing import Pool
import trajlib as tl

LAMS = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
SEEDS = 12
S = 64
ARMS = ["purify", "suture_c", "suture_g"]
STORE = "results/channels_soft.pkl"
_G = {}

def init():
    insts, _ = tl.load_soft()
    _G["insts"] = {i.name: i for i in insts}
    _G["store"] = tl.ChannelStore(STORE)

def cell(args):
    name, lam, seed = args
    inst = _G["insts"][name]
    chan = tl.Channel(inst, _G["store"], lam)
    ref = _G.setdefault(("ref", name), tl.ideal_reference(inst, N=20000))
    rows = []
    for arm in ARMS:
        rng = np.random.default_rng(zlib.crc32(f"{name}|{lam}|{seed}|{arm}".encode()))
        out, tr = tl.run_chain(inst, chan, arm, S, rng, record=False)
        mtv = tl.marginal_tv(inst, tr["final"].mean(axis=0), ref["marg"][-1]) if out["survived"] else np.nan
        rows.append(dict(instance=name, n=inst.n, lam=lam, seed=seed, arm=arm, mtv_final=mtv,
                         ideal_cost=float(ref["cost_mean"][-1]), **out))
    return rows

if __name__ == "__main__":
    insts, _ = tl.load_soft()
    store = tl.ChannelStore(STORE)
    reqs = []
    for i in insts:
        reqs += tl.channel_requests(i, LAMS)
    t0 = time.time()
    nb = store.ensure(reqs, workers=10)
    print(f"channel build: {nb} tables in {time.time()-t0:.0f}s", flush=True)
    names = [i.name for i in insts if i.name.endswith("_s0") or i.name == "gcp_v8"]
    cells = [(nm, lam, s) for nm in names for lam in LAMS for s in range(SEEDS)]
    t0 = time.time()
    with Pool(10, initializer=init) as pool:
        rows = [r for out in pool.imap_unordered(cell, cells, chunksize=2) for r in out]
    df = pd.DataFrame(rows)
    df.to_csv("results/e1_baseline_soft.csv", index=False)
    print(f"ran {len(cells)} cells in {time.time()-t0:.0f}s")
    g = df.groupby(["n", "lam", "arm"]).agg(surv=("survived", "mean"), proper_seen=("hit_opt_seen", "mean"),
                                           reg_cost=("reg_cost", "mean"), ideal_cost=("ideal_cost", "mean"),
                                           mtv=("mtv_final", "mean")).round(3)
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 400)
    print(g.to_string())
    # comparison with the published campaign
    pub = pd.read_csv("third_party/SUTURE/suture/results/scale_gcp.csv")
    pub = pub[(pub.shots == 64) & pub.instance.isin(names) & pub.lam.isin(LAMS)]
    amap = {"purify": "purify", "rec_nearest": "suture_c", "rec_synd": "suture_g"}
    pub = pub[pub.arm.isin(amap)].assign(arm=lambda d: d.arm.map(amap))
    p = pub.groupby(["n", "lam", "arm"]).agg(surv_pub=("survived", "mean"), proper_pub=("proper_seen", "mean"),
                                             cost_pub=("reg_mean_conflicts", "mean"))
    m = g.join(p, how="inner")[["surv", "surv_pub", "proper_seen", "proper_pub", "reg_cost", "cost_pub"]]
    print("\n== mine vs published (same arms; different RNG streams) ==")
    print(m.to_string())
    print("max |surv diff|", (m.surv - m.surv_pub).abs().max(), " max |proper diff|", (m.proper_seen - m.proper_pub).abs().max())
