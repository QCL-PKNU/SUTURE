"""SEPARATE cross-check (not part of my simulator): run the library under test itself on more
seeds, read-only, to see whether the tail my simulator finds is also in trajlib.  Uses the saved
angle vector (no second training call) and never calls ChannelStore.ensure/save."""
import os, sys, zlib, csv
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, HERE)
import numpy as np
import trajlib as tl
import sim
insts, _ = tl.load_soft()
inst = [i for i in insts if i.name == "gcp_p24_s0"][0].with_theta(np.load(os.path.join(HERE, "theta_gcp_p24_s0.npy")))
store = tl.ChannelStore(os.path.join(ROOT, "results", "channels_soft.pkl"))
path = tl.ideal_path(inst)
pb = sim.load_problem(); mypath = sim.ideal_states(pb)
print("my ideal path == trajlib ideal path:", bool((mypath == path).all()))
pub = {}
with open(os.path.join(ROOT, "results", "e2_soft_det_iter3.csv")) as fh:
    for r in csv.DictReader(fh):
        if r["instance"] == "gcp_p24_s0" and r["arm"] == "st_hbma":
            pub[(float(r["lam"]), int(r["seed"]))] = (float(r["on_path_final"]), int(r["n_feasible_meas"]), float(r["f_min"]))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 600
for lam in (2.0, 4.0):
    chan = tl.Channel(inst, store, lam); dem = tl.Dem(inst, store, lam)
    # (1) my decoder tables vs the library's DEM tables
    _, stay, fire = sim.load_tables(lam)
    dmax = max(np.abs(stay[c] - dem.stay[0][c]).max() for c in (1, 2)); dmax = max(dmax, max(np.abs(fire[c] - dem.fire[0][c]).max() for c in (1, 2)))
    # (2) can the published rows be regenerated bit-for-bit (salt '' assumed)?
    rep = 0
    for seed in range(400, 412):
        rng = np.random.default_rng(zlib.crc32(f"gcp_p24_s0|{lam}|{seed}|st_hbma|64|".encode()))
        o, _ = tl.run_chain(inst, chan, "st_hbma", 64, rng, dem=dem, path=path)
        rep += (o["on_path_final"], o["n_feasible_meas"], o["f_min"]) == pub[(lam, seed)]
    # (3) fresh seeds through the library
    ops, h2 = [], []
    for seed in range(5000, 5000 + N):
        rng = np.random.default_rng(zlib.crc32(f"gcp_p24_s0|{lam}|{seed}|st_hbma|64|verify".encode()))
        o, tr = tl.run_chain(inst, chan, "st_hbma", 64, rng, dem=dem, path=path)
        ops.append(o["on_path_final"]); p = tr["pis"][np.isfinite(tr["pis"])]; h2.append(int(((p > 0) & (p < 1)).sum()))
    ops = np.array(ops); h2 = np.array(h2)
    print(f"lam={lam:g}: max|my DEM - lib DEM|={dmax:.2e}; published rows regenerated exactly: {rep}/12; "
          f"LIBRARY on {N} fresh seeds: median={np.median(ops):.4f} mean={ops.mean():.4f} n(<1)={int((ops<1).sum())} n(<0.9)={int((ops<0.9).sum())} n(==0)={int((ops==0).sum())} "
          f"chains with H2 pick={np.mean(h2>0):.4f}", flush=True)
