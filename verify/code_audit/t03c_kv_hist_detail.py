"""(3c) follow-up on the worst z-score of the KV histogram test: split cells by expected count."""
from common import *
from scipy.stats import chi2
kv = tl.load_kv()
k0 = [i for i in kv if i.name == "kv_v3e2_c0"][0]
kdet = k0.with_theta(tl.train_dp(k0)["theta"])
store = tl.ChannelStore(os.path.join(HERE, "channels_kv_test.pkl"))
rng = np.random.default_rng(2024)
N = 100000
for lam in (1.0, 2.0):
    chan = tl.Channel(kdet, store, lam); dem = tl.Dem(kdet, store, lam)
    zs_big, zs_small, chis, dofs = [], [], 0.0, 0
    worst = None
    for t in sorted(set(np.linspace(0, kdet.T - 1, 8).astype(int))):
        A = kdet.active[t]; m = len(A)
        for code in (kdet.code_a[t], kdet.code_b[t]):
            X = rng.integers(0, 2, size=(N, kdet.n), dtype=np.int8)
            for i, j in enumerate(A):
                X[:, j] = (code >> i) & 1
            Y = tl.noisy_step(kdet, chan, t, X, rng)
            yc = sum(Y[:, int(j)].astype(np.int64) << i for i, j in enumerate(A))
            cnt = np.bincount(yc, minlength=2 ** m)
            ref = dem.stay[t][code] if np.sin(kdet.theta[t]) ** 2 < 0.5 else dem.fire[t][code]
            e = ref * N
            z = (cnt - e) / np.sqrt(e * (1 - ref))
            big = e >= 20
            zs_big += list(np.abs(z[big])); zs_small += list(np.abs(z[~big]))
            chis += float((((cnt - e) ** 2) / e)[big].sum()); dofs += int(big.sum()) - 1
            # swapped-bit-order alternative (reverse the active positions): must be rejected
            rev = np.array([int(format(c, f"0{m}b")[::-1], 2) for c in range(2 ** m)])
            tv_ok = 0.5 * np.abs(cnt / N - ref).sum(); tv_rev = 0.5 * np.abs(cnt / N - ref[rev]).sum()
            if worst is None or tv_rev < worst[1]:
                worst = (tv_ok, tv_rev, t, code)
    print(f"lam={lam}: cells with expected count>=20: n={len(zs_big)}, max|z|={max(zs_big):.2f}; "
          f"cells <20: n={len(zs_small)}, max|z|={max(zs_small) if zs_small else 0:.2f}; "
          f"chi2={chis:.1f} dof={dofs} p={1-chi2.cdf(chis, dofs):.3f}; "
          f"TV(hist, Dem table)={worst[0]:.4f} vs TV(hist, bit-reversed table) >= {worst[1]:.3f}")
