"""(3f) KV |A|=4/6, ALL table restrictions (live and non-live): chi-square of noisy_step histograms vs
readout-pushed store tables, splitting cells by expected count (explains the z=4.5 seen in t03b)."""
from common import *
from scipy.stats import chi2
kv = tl.load_kv()
k0 = [i for i in kv if i.name == "kv_v3e2_c0"][0]
kdet = k0.with_theta(tl.train_dp(k0)["theta"])
store = tl.ChannelStore(os.path.join(HERE, "channels_kv_test.pkl"))
rng = np.random.default_rng(31)
N = 100000
for lam in (1.0, 2.0):
    chan = tl.Channel(kdet, store, lam); pr = cb.p_ro_of(lam)
    zb, zs, chis, dof, ninp = [], [], 0.0, 0, 0
    for t in sorted(set(np.linspace(0, kdet.T - 1, 8).astype(int))):
        A = kdet.active[t]; m = len(A)
        for code in sorted(chan.tables[t]):
            X = rng.integers(0, 2, size=(N, kdet.n), dtype=np.int8)
            for i, j in enumerate(A): X[:, j] = (code >> i) & 1
            Y = tl.noisy_step(kdet, chan, t, X, rng)
            cnt = np.bincount(sum(Y[:, int(j)].astype(np.int64) << i for i, j in enumerate(A)), minlength=2 ** m)
            ref = cb.apply_readout(chan.tables[t][code], m, pr)   # apply_readout itself is verified in t04
            e = ref * N; z = np.abs(cnt - e) / np.sqrt(e * (1 - ref)); big = e >= 20
            zb += list(z[big]); zs += list(z[~big]); chis += float((((cnt - e) ** 2) / e)[big].sum()); dof += int(big.sum()) - 1; ninp += 1
    print(f"lam={lam}: {ninp} (segment, input) pairs; cells with expected>=20: {len(zb)}, max|z|={max(zb):.2f}, chi2={chis:.0f}, dof={dof}, "
          f"p={1 - chi2.cdf(chis, dof):.3f}; sparse cells (<20 expected): {len(zs)}, max|z|={max(zs) if zs else 0:.2f}")
