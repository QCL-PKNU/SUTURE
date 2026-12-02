import pickle, numpy as np, itertools
b = pickle.load(open('third_party/SUTURE/suture/packs/scale_bundle.pkl','rb'))
rng = np.random.default_rng(12345)
for inst in b['instances']:
    v, K = inst['v'], inst['K']; E = [tuple(e) for e in inst['edges']]
    chain = inst['chain']; th = np.asarray(inst['params'], float)
    seed = np.asarray(inst['seed_coloring']).astype(int)
    assert len(chain) == len(th)
    # per-vertex colour marginals; vertices evolve independently (soft-edge: transition touches one one-hot block)
    P = np.zeros((v, K)); P[np.arange(v), seed] = 1.0
    for (u, cf, ct), t in zip(chain, th):
        s = np.sin(t)**2
        a, c = P[u, cf], P[u, ct]
        P[u, cf] = a*(1-s) + c*s
        P[u, ct] = c*(1-s) + a*s
    assert np.allclose(P.sum(1), 1)
    exp_conf = sum(float(P[i] @ P[j]) for i, j in E)
    seed_conf = sum(int(seed[i] == seed[j]) for i, j in E)
    # Monte Carlo cross-check of the same chain (independent path): sample 20000 shots
    S = 20000
    col = np.tile(seed, (S, 1))
    for (u, cf, ct), t in zip(chain, th):
        s = np.sin(t)**2
        fire = rng.random(S) < s
        cu = col[:, u]
        new = np.where(fire & (cu == cf), ct, np.where(fire & (cu == ct), cf, cu))
        col[:, u] = new
    mc = np.mean(sum((col[:, i] == col[:, j]).astype(float) for i, j in E))
    # min conflicts of support? fraction of proper colouring prob (independent => not product over edges; skip)
    s2 = np.sin(th)**2
    print(f"{inst['name']:12s} n={v*K:4d} |E|={len(E):3d} E/3={len(E)/3:7.3f} exact={exp_conf:8.4f} MC={mc:8.4f} seedconf={seed_conf:3d} "
          f"frac sin2 in[.45,.55]={np.mean(np.abs(s2-0.5)<0.05):.2f} sin2 min/med/max={s2.min():.3f}/{np.median(s2):.3f}/{s2.max():.3f} "
          f"maxdev P from 1/3={np.abs(P-1/3).max():.3f}")
