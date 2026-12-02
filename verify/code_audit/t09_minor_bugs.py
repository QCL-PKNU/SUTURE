"""Minor defects: tie handling toward 'stay', T=0 chains, hbma without state, run_grid dem-factor lookup."""
from common import *
import traceback
soft, _ = tl.load_soft()
store = tl.ChannelStore(STORE_SOFT)
inst0 = soft[1]
det = inst0.with_theta(tl.train_deterministic(inst0, seed=0)["theta"])
# (a) completely uninformative likelihoods: which way do the decoders fall?
dem = tl.Dem(det, store, 1.0, p_ro=0.5)          # readout at 0.5 makes every table uniform
flat = max(np.abs(dem.stay[0][c] - dem.fire[0][c]).max() for c in dem.stay[0])
S = 4096
X = np.tile(det.seed_bits, (S, 1)); t = 0
Y = np.random.default_rng(0).integers(0, 2, size=X.shape, dtype=np.int8)
print(f"uninformative DEM (max |stay-fire| = {flat:.1e}); fraction of live shots fired per mode:")
for mode in sorted(set(tl.ST_MODES.values())):
    Z = tl.st_decode(det, dem, t, X, Y, np.random.default_rng(1), mode, {}, {})
    print(f"   {mode:6s}: {(Z != X).any(axis=1).mean():.3f}")
# (b) T = 0 chain (coverage chain of a frozen KV seed)
kv = tl.load_kv()
k = [i for i in kv if i.name == "kv_v4e3_c0"][0]
cc = tl.coverage_chain(k)
print("coverage_chain(kv_v4e3_c0): T =", cc.T, "vecs shape", cc.vecs.shape)
try:
    cc2 = cc.with_theta(tl.train_dp(cc)["theta"])
    path = tl.ideal_path(cc2)
    class _C:  # empty channel view
        tables = []; p_ro = 0.0; lam = 1.0
    tl.run_chain(cc2, _C(), "st_ml", 8, np.random.default_rng(0), dem=None, path=path)
    print("   run_chain on a T=0 chain: no error")
except Exception as e:
    print("   run_chain on a T=0 chain raises:", type(e).__name__, str(e)[:80])
# (c) hbma without a state dict
try:
    tl.st_decode(det, tl.Dem(det, store, 1.0), 0, X[:8], Y[:8], np.random.default_rng(0), "hbma")
    print("hbma with state=None: no error")
except Exception as e:
    print("hbma with state=None raises:", type(e).__name__, str(e)[:60])
# (d) unknown arm names fall through to hf_decode
try:
    chan = tl.Channel(det, store, 1.0)
    out, _ = tl.run_chain(det, chan, "st_typo", 8, np.random.default_rng(0), dem=tl.Dem(det, store, 1.0))
    print("unknown arm 'st_typo' silently ran as:", "survived" if out["survived"] else "died", "(treated as a history-free arm -> decode_synd)")
except Exception as e:
    print("unknown arm raises:", type(e).__name__, str(e)[:60])
