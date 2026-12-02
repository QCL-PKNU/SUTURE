"""SEPARATE read-only library run: st_hbma with the decoder DEM built at the wrong noise scale
(the plan's criterion C5), to check that the collapse my simulator sees at DEM = lam/2 is real."""
import os, sys, zlib
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import trajlib as tl
insts, _ = tl.load_soft()
inst = [i for i in insts if i.name == "gcp_p24_s0"][0].with_theta(np.load(os.path.join(HERE, "theta_gcp_p24_s0.npy")))
store = tl.ChannelStore(os.path.join(ROOT, "results", "channels_soft.pkl"))
path = tl.ideal_path(inst)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 150
for lam in (2.0, 4.0):
    chan = tl.Channel(inst, store, lam)
    for f in (0.5, 1.0, 2.0):
        dem = tl.Dem(inst, store, lam * f)
        ops = []
        for seed in range(9000, 9000 + N):
            rng = np.random.default_rng(zlib.crc32(f"gcp_p24_s0|{lam}|{seed}|st_hbma@dem{f:g}|64|verify".encode()))
            o, _ = tl.run_chain(inst, chan, "st_hbma", 64, rng, dem=dem, path=path)
            ops.append(o["on_path_final"])
        ops = np.array(ops)
        print(f"LIBRARY lam={lam:g} DEM at {f:g} x lam, {N} seeds: median={np.median(ops):.4f} mean={ops.mean():.4f} P(<1)={np.mean(ops<1):.3f} P(<0.9)={np.mean(ops<0.9):.3f} P(==0)={np.mean(ops==0):.3f}", flush=True)
