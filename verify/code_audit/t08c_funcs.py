"""(8) independent mini re-implementation of the soft-pair chain + decoders (ml / em / bma / hbma),
compared with trajlib.run_chain on fresh seeds.  Only the raw store tables and the trained angles are shared."""
from common import *
import pickle
soft, _ = tl.load_soft()
store = tl.ChannelStore(STORE_SOFT)
raw = store.data          # {((0,1), theta10): {lam: {bytes(from,to): probs over code = from + 2*to}}}

def ro(p, pr):            # brute-force 2-bit readout
    q = np.zeros(4)
    for x in range(4):
        for y in range(4):
            d = bin(x ^ y).count("1"); q[y] += p[x] * pr ** d * (1 - pr) ** (2 - d)
    return q

def my_chain(inst, theta, lam, mode, S, rng, keep):
    n, chain = inst.n, inst.meta["chain"]
    pr = min(0.01 * lam, 0.5)
    stay = {r: ro(raw[((0, 1), 0.0)][lam][bytes(r)], pr) for r in ((1, 0), (0, 1))}
    fire = {r: ro(raw[((0, 1), round(float(np.pi / 2), 10))][lam][bytes(r)], pr) for r in ((1, 0), (0, 1))}
    X = np.tile(inst.seed_bits, (S, 1)).astype(int)
    ideal = inst.seed_bits.astype(int).copy()
    cnt = np.zeros(3)
    for t, (u, cf, ct) in enumerate(chain):
        i, j = 3 * u + cf, 3 * u + ct
        fires = np.sin(theta[t]) ** 2 > 0.5
        if fires and ideal[i] + ideal[j] == 1:
            ideal[i], ideal[j] = 1 - ideal[i], 1 - ideal[j]
        dev = raw[((0, 1), round(float(theta[t]), 10))][lam]
        Y = X.copy()
        for s in range(S):
            c = rng.choice(4, p=dev[bytes((int(X[s, i]), int(X[s, j])))])
            Y[s, i], Y[s, j] = c & 1, (c >> 1) & 1
        Y ^= (rng.random(Y.shape) < pr)
        live = np.flatnonzero(X[:, i] + X[:, j] == 1)
        Z = X.copy()
        if len(live):
            l0 = np.array([stay[(X[s, i], X[s, j])][Y[s, i] + 2 * Y[s, j]] for s in live])
            l1 = np.array([fire[(X[s, i], X[s, j])][Y[s, i] + 2 * Y[s, j]] for s in live])
            if mode == "ml":
                L = np.where(l1 == l0, rng.random(len(live)) < 0.5, l1 > l0)
            else:
                g = np.linspace(0, 1, 4001)
                LLg = np.log((1 - g)[None] * l0[:, None] + g[None] * l1[:, None]).sum(0)
                pi = g[LLg.argmax()]
                if mode in ("bma", "hbma"):
                    gm = (np.arange(200) + 0.5) / 200
                    LLm = np.log((1 - gm)[None] * l0[:, None] + gm[None] * l1[:, None]).sum(0)
                    ev = np.array([np.log(l0).sum(), np.log(l1).sum(), LLm.max() + np.log(np.mean(np.exp(LLm - LLm.max())))])
                    prior = np.ones(3) / 3 if mode == "bma" else (cnt + 1) / (cnt.sum() + 3)
                    lw = ev + np.log(prior)
                    if mode == "hbma":
                        w = np.exp(lw - lw.max()); cnt = cnt + w / w.sum()
                    h = int(lw.argmax())
                    pi = 0.0 if h == 0 else 1.0 if h == 1 else pi
                post = pi * l1 / (pi * l1 + (1 - pi) * l0)
                L = rng.random(len(live)) < post
            for s in live[L]:
                Z[s, i], Z[s, j] = 1 - Z[s, i], 1 - Z[s, j]
        X = Z if keep else Z[rng.integers(S, size=S)]
    return float((X == ideal[None, :]).all(axis=1).mean())

