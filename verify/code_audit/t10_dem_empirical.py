"""Code added to trajlib during the audit (DemEmpirical, ro_asym branch of noisy_step): theta-blindness
and conventions."""
from common import *
import inspect, ast, textwrap
soft, _ = tl.load_soft()
store = tl.ChannelStore(STORE_SOFT)
if not hasattr(tl, "DemEmpirical"):
    print("DemEmpirical not present in this version"); raise SystemExit
tree = ast.parse(textwrap.dedent(inspect.getsource(tl.DemEmpirical)))
print("DemEmpirical reads inst.:", sorted({n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
                                          and isinstance(n.value, ast.Name) and n.value.id == "inst"}))
inst = soft[1]
det = inst.with_theta(tl.train_deterministic(inst, seed=0)["theta"])
poi = det.with_theta(det.theta.copy()); poi.theta = Poison(); poi.cost = Poison(); poi.meta = TrapMeta(det.meta)
for lam in (1.0, 8.0):
    for asym in (0.0, 0.5):
        d1 = tl.DemEmpirical(det, store, lam, 2000, np.random.default_rng(5), asym)
        d2 = tl.DemEmpirical(poi, store, lam, 2000, np.random.default_rng(5), asym)
        d3 = tl.DemEmpirical(det.with_theta(np.random.default_rng(1).uniform(-3, 3, det.T)), store, lam, 2000, np.random.default_rng(5), asym)
        same = all(np.array_equal(d1.stay[t][c], d.stay[t][c]) and np.array_equal(d1.fire[t][c], d.fire[t][c])
                   for d in (d2, d3) for t in range(det.T) for c in d1.stay[t])
        # convention: large-n histogram -> exact table (asym = 0) / -> device histogram with the same asymmetry
        big = tl.DemEmpirical(det, store, lam, 400000, np.random.default_rng(6), asym)
        ex = tl.Dem(det, store, lam)
        dev = max(np.abs(big.stay[0][c] - ex.stay[0][c]).max() for c in ex.stay[0])
        dev = max(dev, max(np.abs(big.fire[0][c] - ex.fire[0][c]).max() for c in ex.fire[0]))
        chan = tl.Channel(det, store, lam); chan.ro_asym = asym
        t = 0; N = 400000
        worst = 0.0
        for code in (det.code_a[t], det.code_b[t]):
            X = np.zeros((N, det.n), dtype=np.int8)
            for i, j in enumerate(det.active[t]): X[:, j] = (code >> i) & 1
            Y = tl.noisy_step(det, chan, t, X, np.random.default_rng(8))
            h = np.bincount(sum(Y[:, int(j)].astype(np.int64) << i for i, j in enumerate(det.active[t])), minlength=4) / N
            ref = big.stay[t][code] if np.sin(det.theta[t]) ** 2 < 0.5 else big.fire[t][code]
            worst = max(worst, np.abs(h - ref).max())
        print(f"lam={lam} ro_asym={asym}: tables identical under poisoned/random theta: {same}; meta keys read: {sorted(set(poi.meta.read))}; "
              f"max|empirical(4e5) - model Dem| = {dev:.4f}{' (expected ~0)' if asym == 0 else ' (model Dem is mis-specified here by design)'}; "
              f"max|empirical DEM - device histogram| = {worst:.4f}")
        assert same
# junk still hides the device with ro_asym switched on
chan = tl.Channel(det, store, 4.0); chan.ro_asym = 0.5
dem = tl.DemEmpirical(det, store, 4.0, 1000, np.random.default_rng(0), 0.5)
orig = tl.noisy_step
def flipped(i, c, t, X, rng):
    return (1 - orig(i, c, t, X, rng)).astype(np.int8)
o1, t1 = tl.run_chain(det, chan, "junk_st_hbma", 64, np.random.default_rng(3), dem=dem, record=True)
tl.noisy_step = flipped
o2, t2 = tl.run_chain(det, chan, "junk_st_hbma", 64, np.random.default_rng(3), dem=dem, record=True)
tl.noisy_step = orig
print("junk_st_hbma + DemEmpirical + ro_asym: register unchanged when device output is inverted:",
      np.array_equal(np.array(t1["snaps"]), np.array(t2["snaps"])))
