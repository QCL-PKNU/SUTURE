"""Independent minimal simulator (numpy only, NO trajlib import) for the retrained
deterministic soft-edge chain of gcp_p24_s0 (72 qubits).

Arms: 'st_hbma' (seed-referenced, 3-hypothesis model selection, learned hypothesis prior)
      'suture_c' (history-free coset-uniform one-hot repair)

Inputs read from disk:
  theta_gcp_p24_s0.npy            deterministic angles (dumped once by get_theta.py)
  results/channels_soft.pkl       2-qubit channel tables
  third_party/.../scale_bundle.pkl  instance definition (v, K, edges, chain, seed colouring)
"""
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
NAME = "gcp_p24_s0"


# --------------------------------------------------------------------------- data
def load_problem():
    with open(os.path.join(ROOT, "third_party", "SUTURE", "suture", "packs", "scale_bundle.pkl"), "rb") as fh:
        b = pickle.load(fh)
    d = [x for x in b["instances"] if x["name"] == NAME][0]
    v, K = int(d["v"]), int(d["K"])
    chain = [(int(u), int(cf), int(ct)) for (u, cf, ct) in d["chain"]]
    edges = np.asarray(d["edges"], dtype=np.int64)
    seedcol = np.asarray(d["seed_coloring"], dtype=np.int64)
    theta = np.load(os.path.join(HERE, "theta_gcp_p24_s0.npy"))
    assert len(theta) == len(chain)
    assert (seedcol == 0).all(), "seed is expected to be all colour 0"
    return dict(v=v, K=K, n=v * K, chain=chain, edges=edges, seedcol=seedcol, theta=theta)


def load_tables(lam, lam_dec=None):
    """Returns (dev, stay, fire):
       dev[theta_key][in_code]  -> 4 probs (gate noise only), index = q0 + 2*q1
       stay/fire[in_code]       -> 4 probs INCLUDING readout on the two active bits (decoder)."""
    with open(os.path.join(ROOT, "results", "channels_soft.pkl"), "rb") as fh:
        store = pickle.load(fh)
    k0, k1 = ((0, 1), 0.0), ((0, 1), round(np.pi / 2, 10))
    dev = {}
    for key, tk in ((k0, 0), (k1, 1)):
        ent = store[key][float(lam)]
        dev[tk] = {rb[0] + 2 * rb[1]: np.asarray(p, dtype=float) for rb, p in ent.items()}
    ld = float(lam if lam_dec is None else lam_dec)
    p = min(0.01 * ld, 0.5)
    # 4x4 readout confusion on two bits, R[y, z] = P(read y | true z)
    R = np.empty((4, 4))
    for y in range(4):
        for z in range(4):
            nflip = bin(y ^ z).count("1")
            R[y, z] = p ** nflip * (1 - p) ** (2 - nflip)
    stay, fire = {}, {}
    for code in (1, 2):           # live inputs: (q0,q1)=(1,0) -> 1 ; (0,1) -> 2
        rb = bytes((code & 1, code >> 1))
        stay[code] = R @ np.asarray(store[k0][ld][rb], dtype=float)
        fire[code] = R @ np.asarray(store[k1][ld][rb], dtype=float)
    return dev, stay, fire


# --------------------------------------------------------------------------- ideal path
def ideal_states(pb):
    """Noise-free deterministic chain: state after every segment (T, n)."""
    x = np.zeros(pb["n"], dtype=np.uint8)
    K = pb["K"]
    x[np.arange(pb["v"]) * K + pb["seedcol"]] = 1
    path = []
    for (u, cf, ct), th in zip(pb["chain"], pb["theta"]):
        s2 = np.sin(th) ** 2
        assert s2 < 1e-12 or s2 > 1 - 1e-12
        i, j = u * K + cf, u * K + ct
        if s2 > 0.5 and x[i] != x[j]:          # live (pattern a or its complement) and fires
            x[i] ^= 1
            x[j] ^= 1
        path.append(x.copy())
    return np.array(path)


def conflicts(pb, X):
    col = X.reshape(len(X), pb["v"], pb["K"]).argmax(axis=2)
    e = pb["edges"]
    return (col[:, e[:, 0]] == col[:, e[:, 1]]).sum(axis=1)


# --------------------------------------------------------------------------- device
def measure(pb, dev, lam, t, X, rng):
    """Noisy segment: 2-qubit channel on the active pair, then readout flips on all n bits."""
    u, cf, ct = pb["chain"][t]
    K = pb["K"]
    i, j = u * K + cf, u * K + ct
    tk = 1 if np.sin(pb["theta"][t]) ** 2 > 0.5 else 0
    code = X[:, i].astype(np.int64) + 2 * X[:, j].astype(np.int64)
    cdf = np.stack([np.cumsum(dev[tk][c]) for c in range(4)])        # (4 in, 4 out)
    r = rng.random(len(X))
    out = (r[:, None] >= cdf[code][:, :3]).sum(axis=1)               # inverse-CDF sample
    Y = X.copy()
    Y[:, i] = out & 1
    Y[:, j] = out >> 1
    flips = rng.random(Y.shape) < min(0.01 * lam, 0.5)
    return Y ^ flips.astype(np.uint8)


# --------------------------------------------------------------------------- decoders
def pi_mle(l0, l1):
    """argmax_pi sum_i log((1-pi) l0_i + pi l1_i) on [0,1] -- concave; bisection on the score."""
    d = l1 - l0
    score = lambda q: np.sum(d / ((1 - q) * l0 + q * l1))
    if score(0.0) <= 0:
        return 0.0
    if score(1.0) >= 0:
        return 1.0
    a, b = 0.0, 1.0
    for _ in range(70):
        m = 0.5 * (a + b)
        if score(m) > 0:
            a = m
        else:
            b = m
    return 0.5 * (a + b)


def decode_hbma(pb, stay, fire, t, X, Y, rng, st, grid=200, use_prior=True, diag=None):
    u, cf, ct = pb["chain"][t]
    K = pb["K"]
    i, j = u * K + cf, u * K + ct
    xc = X[:, i].astype(np.int64) + 2 * X[:, j].astype(np.int64)
    yc = Y[:, i].astype(np.int64) + 2 * Y[:, j].astype(np.int64)
    live = (xc == 1) | (xc == 2)
    Z = X.copy()                                   # spectators + non-live shots pinned to the seed
    nl = int(live.sum())
    if nl == 0:
        return Z
    S0 = np.stack([np.zeros(4), stay[1], stay[2], np.zeros(4)])
    F0 = np.stack([np.zeros(4), fire[1], fire[2], np.zeros(4)])
    l0 = np.maximum(S0[xc[live], yc[live]], 1e-300)
    l1 = np.maximum(F0[xc[live], yc[live]], 1e-300)
    # evidences of the three hypotheses
    e0 = np.log(l0).sum()
    e1 = np.log(l1).sum()
    q = (np.arange(grid) + 0.5) / grid
    LL = np.log(np.outer(l0, 1 - q) + np.outer(l1, q)).sum(axis=0)
    e2 = LL.max() + np.log(np.mean(np.exp(LL - LL.max())))          # integral over pi ~ U(0,1)
    cnt = st.setdefault("cnt", np.zeros(3))
    prior = (cnt + 1.0) / (cnt.sum() + 3.0) if use_prior else np.full(3, 1 / 3)
    lw = np.array([e0, e1, e2]) + np.log(prior)
    w = np.exp(lw - lw.max())
    w /= w.sum()
    st["cnt"] = cnt + w
    h = int(np.argmax(lw))
    pi = 0.0 if h == 0 else 1.0 if h == 1 else pi_mle(l0, l1)
    post = pi * l1 / (pi * l1 + (1 - pi) * l0)
    L = rng.random(nl) < post
    idx = np.flatnonzero(live)[L]
    Z[idx, i] ^= 1
    Z[idx, j] ^= 1
    if diag is not None:
        diag.append((t, nl, h, pi, int(L.sum())))
    return Z


def decode_suture_c(pb, Y, rng):
    """Coset-uniform one-hot repair, block by block; history-free."""
    S = len(Y)
    v, K = pb["v"], pb["K"]
    B = Y.reshape(S, v, K).astype(np.int64)
    w = B.sum(axis=2)
    col = B.argmax(axis=2)                                          # correct when w == 1
    # weight 2: keep one of the two ones uniformly
    r2 = rng.integers(0, 2, size=(S, v))
    first = B.argmax(axis=2)
    last = K - 1 - B[:, :, ::-1].argmax(axis=2)
    pick2 = np.where(r2 == 0, first, last)
    # weight 0 or K: uniform colour
    r3 = rng.integers(0, K, size=(S, v))
    col = np.where(w == 2, pick2, col)
    col = np.where((w == 0) | (w == K), r3, col)
    Z = np.zeros((S, v, K), dtype=np.uint8)
    np.put_along_axis(Z, col[:, :, None], 1, axis=2)
    return Z.reshape(S, v * K)


# --------------------------------------------------------------------------- chain
def run(pb, path, lam, arm, seed, S=64, lam_dec=None, tabs=None, grid=200, use_prior=True,
        trace=False):
    rng = np.random.default_rng(seed)
    dev, stay, fire = tabs if tabs is not None else load_tables(lam, lam_dec)
    X = np.tile(path[0] * 0, (S, 1)).astype(np.uint8)
    X[:, np.arange(pb["v"]) * pb["K"] + pb["seedcol"]] = 1
    st, diag = {}, []
    T = len(pb["chain"])
    feas_frac = np.zeros(T)
    onp = np.zeros(T)
    for t in range(T):
        Y = measure(pb, dev, lam, t, X, rng)
        feas_frac[t] = (Y.reshape(S, pb["v"], pb["K"]).sum(axis=2) == 1).all(axis=1).mean()
        if arm == "st_hbma":
            Z = decode_hbma(pb, stay, fire, t, X, Y, rng, st, grid=grid, use_prior=use_prior, diag=diag)
        elif arm == "suture_c":
            Z = decode_suture_c(pb, Y, rng)
        else:
            raise ValueError(arm)
        X = Z[rng.integers(0, len(Z), size=S)]      # S draws with replacement from the decoded pool
        onp[t] = (X == path[t][None, :]).all(axis=1).mean()
    res = dict(on_path_final=float(onp[-1]), on_path_mean=float(onp.mean()),
               f_mean=float(feas_frac.mean()), f_min=float(feas_frac.min()),
               reg_cost=float(conflicts(pb, X).mean()),
               reg_opt_frac=float((conflicts(pb, X) == 0).mean()))
    if arm == "st_hbma":
        d = np.array(diag) if diag else np.zeros((0, 5))
        res["n_live_seg"] = int(len(d))
        res["n_h2"] = int((d[:, 2] == 2).sum())
        truth = np.array([1 if np.sin(pb["theta"][int(t)]) ** 2 > 0.5 else 0 for t in d[:, 0]])
        res["n_wrong_det"] = int(((d[:, 2] != 2) & (d[:, 2] != truth)).sum())
    if trace:
        res["trace"] = onp
        res["diag"] = diag
    return res


if __name__ == "__main__":
    pb = load_problem()
    path = ideal_states(pb)
    print("n", pb["n"], "T", len(pb["chain"]), "final conflicts (noise-free)", int(conflicts(pb, path[-1:])[0]),
          "n_fire", int((np.sin(pb["theta"]) ** 2 > 0.5).sum()))
    lams = [float(a) for a in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["2", "4"])]
    nseed = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    arms = sys.argv[3].split(",") if len(sys.argv) > 3 else ["st_hbma", "suture_c"]
    for lam in lams:
        tabs = load_tables(lam)
        for arm in arms:
            rs = [run(pb, path, lam, arm, 7_000_000 + 1000 * int(round(lam * 10)) + s, tabs=tabs)
                  for s in range(nseed)]
            op = np.array([r["on_path_final"] for r in rs])
            line = (f"lam={lam:g} arm={arm:9s} seeds={nseed} on_path_final: median={np.median(op):.4f} "
                    f"mean={op.mean():.4f} min={op.min():.4f} max={op.max():.4f} "
                    f"n(<1)={int((op < 1).sum())} n(<0.9)={int((op < 0.9).sum())} n(==0)={int((op == 0).sum())} "
                    f"| f_mean={np.mean([r['f_mean'] for r in rs]):.4f} reg_cost={np.mean([r['reg_cost'] for r in rs]):.3f} "
                    f"opt={np.mean([r['reg_opt_frac'] for r in rs]):.4f}")
            if arm == "st_hbma":
                line += (f" | live_seg/chain={np.mean([r['n_live_seg'] for r in rs]):.2f} "
                         f"H2 picks={sum(r['n_h2'] for r in rs)} wrong det picks={sum(r['n_wrong_det'] for r in rs)}")
            print(line, flush=True)
