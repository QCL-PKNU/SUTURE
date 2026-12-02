"""(3b) pat_a / code_a / code_b / live_patterns / Dem tables / noisy_step agree (soft store + own KV store)."""
from common import *
import time
from itertools import product

def brute_readout(p, m, pr):
    q = np.zeros(2 ** m)
    for x in range(2 ** m):
        for y in range(2 ** m):
            d = bin(x ^ y).count("1")
            q[y] += p[x] * pr ** d * (1 - pr) ** (m - d)
    return q

def my_codes(Y, A):
    c = np.zeros(len(Y), dtype=np.int64)
    for i, j in enumerate(A):          # active position i -> bit i
        c += Y[:, int(j)].astype(np.int64) * (2 ** i)
    return c

def check_instance(inst, store, lams, N=200000, label=""):
    rng = np.random.default_rng(123)
    worst_tab, worst_z, n_hist = 0.0, 0.0, 0
    for t in range(inst.T):
        u = inst.vecs[t].astype(int); A = inst.active[t]; m = len(A)
        a = inst.pat_a[t]
        la, lb = cb.live_patterns(inst.hdi[t])
        assert tuple(int(b) for b in a) == la and tuple(int(1 - b) for b in a) == lb
        assert inst.code_a[t] == cb.code_of(la) and inst.code_b[t] == cb.code_of(lb)
        assert inst.code_a[t] ^ inst.code_b[t] == 2 ** m - 1
        # definition: x_A = a  <=> x + u binary ; x_A = abar <=> x - u binary
        for bits in product((0, 1), repeat=m):
            x = np.zeros(inst.n, dtype=int); x[A] = bits
            plus = ((x + u >= 0) & (x + u <= 1)).all(); minus = ((x - u >= 0) & (x - u <= 1)).all()
            assert plus == (cb.code_of(bits) == inst.code_a[t]) and minus == (cb.code_of(bits) == inst.code_b[t])
    for lam in lams:
        dem = tl.Dem(inst, store, lam); chan = tl.Channel(inst, store, lam)
        pr = cb.p_ro_of(lam)
        for t in range(inst.T):
            A = inst.active[t]; m = len(A)
            for code, comp in ((inst.code_a[t], inst.code_b[t]), (inst.code_b[t], inst.code_a[t])):
                bits = tuple((code >> i) & 1 for i in range(m))
                s_ref = brute_readout(store.get(inst.hdi[t], 0.0, lam)[bytes(bits)], m, pr)
                f_ref = brute_readout(store.get(inst.hdi[t], np.pi / 2, lam)[bytes(bits)], m, pr)
                worst_tab = max(worst_tab, np.abs(dem.stay[t][code] - s_ref).max(), np.abs(dem.fire[t][code] - f_ref).max())
                assert abs(dem.stay[t][code].sum() - 1) < 1e-9 and abs(dem.fire[t][code].sum() - 1) < 1e-9
                if lam <= 4:
                    assert int(np.argmax(dem.stay[t][code])) == code, (t, code)
                    assert int(np.argmax(dem.fire[t][code])) == comp, (t, code)
        # empirical histograms of noisy_step on a subset of segments
        segs = list(range(inst.T)) if inst.T <= 12 else sorted(set(np.linspace(0, inst.T - 1, 8).astype(int)))
        for t in segs:
            A = inst.active[t]; m = len(A)
            for code in sorted(chan.tables[t].keys()):
                X = np.tile(inst.seed_bits, (N, 1)).astype(np.int8)
                # randomise spectators so a row/column mix-up would show
                X[:] = rng.integers(0, 2, size=X.shape, dtype=np.int8)
                for i, j in enumerate(A):
                    X[:, j] = (code >> i) & 1
                Y = tl.noisy_step(inst, chan, t, X, rng)
                h = np.bincount(my_codes(Y, A), minlength=2 ** m) / N
                bits = tuple((code >> i) & 1 for i in range(m))
                exp = brute_readout(store.get(inst.hdi[t], inst.theta[t], lam)[bytes(bits)], m, pr)
                z = np.abs(h - exp) / np.sqrt(np.maximum(exp * (1 - exp), 1e-12) / N)
                worst_z = max(worst_z, z.max()); n_hist += len(z)
                s2 = np.sin(inst.theta[t]) ** 2
                if code in (inst.code_a[t], inst.code_b[t]) and (s2 < 1e-12 or s2 > 1 - 1e-12):
                    ref = dem.stay[t][code] if s2 < 0.5 else dem.fire[t][code]
                    z2 = np.abs(h - ref) / np.sqrt(np.maximum(ref * (1 - ref), 1e-12) / N)
                    worst_z = max(worst_z, z2.max())
                # spectators: only readout flips, independent of everything
                spec = np.setdiff1d(np.arange(inst.n), A)
                fr = (Y[:, spec] != X[:, spec]).mean()
                assert abs(fr - pr) < 5 * np.sqrt(pr * (1 - pr) / (N * len(spec))) + 1e-12, (fr, pr)
    print(f"{label}{inst.name}: lams={lams} pattern/code checks OK for all T={inst.T}; "
          f"max|Dem - brute-force readout of theta=0/pi/2 tables| = {worst_tab:.1e}; "
          f"noisy_step histograms: {n_hist} cells, worst z-score = {worst_z:.2f} (N={N} per input)")
    return worst_z

soft, _ = tl.load_soft()
store = tl.ChannelStore(STORE_SOFT)
inst0 = soft[0]
det = inst0.with_theta(tl.train_deterministic(inst0, seed=0)["theta"])
print("soft det thetas:", np.unique(det.theta), " explicit example t=1:",
      "chain", det.meta["chain"][1], "A", det.active[1], "u_A", det.vecs[1][det.active[1]], "hdi", det.hdi[1],
      "pat_a", det.pat_a[1], "code_a", det.code_a[1], "code_b", det.code_b[1])
dm = tl.Dem(det, store, 4.0)
np.set_printoptions(precision=4, suppress=True)
print("  Dem(lam=4).stay[1][code_a]:", dm.stay[1][det.code_a[1]], " fire[1][code_a]:", dm.fire[1][det.code_a[1]])
print("  Dem(lam=4).stay[1][code_b]:", dm.stay[1][det.code_b[1]], " fire[1][code_b]:", dm.fire[1][det.code_b[1]])
z1 = check_instance(det, store, [1.0, 4.0, 16.0], label="[soft det] ")
z2 = check_instance(inst0, store, [1.0, 8.0], label="[soft paper angles] ")

# ---- |A| >= 4: no local results/channels_*.pkl for KV/hard, so build a private store (verify/ only)
kv = tl.load_kv()
k0 = [i for i in kv if i.name == "kv_v3e2_c0"][0]
dp = tl.train_dp(k0)
kdet = k0.with_theta(dp["theta"])
print("kv_v3e2_c0 dp:", {k: v for k, v in dp.items() if k != "theta"}, "active sizes", sorted({len(A) for A in kdet.active}))
mystore = tl.ChannelStore(os.path.join(HERE, "channels_kv_test.pkl"))
t0 = time.time()
nb = mystore.ensure(tl.channel_requests(kdet, [1.0, 2.0], with_dem=True) + tl.channel_requests(k0, [1.0], with_dem=False),
                    workers=1, verbose=False)
print(f"built {nb} (hdi,theta) tables into verify/code_audit/channels_kv_test.pkl in {time.time()-t0:.0f}s")
t = [i for i in range(kdet.T) if len(kdet.active[i]) == 6][0]
print(" explicit KV example t=%d: A=%s u_A=%s hdi=%s pat_a=%s code_a=%d code_b=%d" % (
    t, kdet.active[t], kdet.vecs[t][kdet.active[t]], kdet.hdi[t], kdet.pat_a[t], kdet.code_a[t], kdet.code_b[t]))
dk = tl.Dem(kdet, mystore, 1.0)
print("   argmax stay[code_a], fire[code_a], stay[code_b], fire[code_b] =",
      int(dk.stay[t][kdet.code_a[t]].argmax()), int(dk.fire[t][kdet.code_a[t]].argmax()),
      int(dk.stay[t][kdet.code_b[t]].argmax()), int(dk.fire[t][kdet.code_b[t]].argmax()),
      " peak probs %.3f %.3f" % (dk.stay[t][kdet.code_a[t]].max(), dk.fire[t][kdet.code_a[t]].max()))
z3 = check_instance(kdet, mystore, [1.0, 2.0], N=100000, label="[kv dp-det, |A| 4/6] ")
z4 = check_instance(k0, mystore, [1.0], N=100000, label="[kv paper angles] ")
print("worst z over everything:", max(z1, z2, z3, z4))
