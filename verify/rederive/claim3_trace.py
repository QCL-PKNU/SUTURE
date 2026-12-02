import pickle, numpy as np, pandas as pd, sys
np.set_printoptions(linewidth=220, precision=6, suppress=True)
b = pickle.load(open('third_party/SUTURE/suture/packs/bench10_bundle.pkl','rb'))
kv = {p['name']: p for p in b['paper_kv']}
def tgt(x, u):
    xp = x + u
    if xp.min() >= 0 and xp.max() <= 1: return xp
    xm = x - u
    if xm.min() >= 0 and xm.max() <= 1: return xm
    return None
for name in sys.argv[1:]:
    p = kv[name]
    F = np.asarray(p['F_bits']).astype(int); Fc = np.asarray(p['F_costs'], float)
    V, K = p['V'], p['K']; cc = np.asarray(p['cost_color'], float)
    # objective re-derived from the runner's definition: sum of cost of colours used
    myc = np.array([cc @ (1 - np.prod(1 - f[:V*K].reshape(V, K), axis=0)) for f in F])
    assert np.allclose(myc, Fc), 'F_costs mismatch with colour-use objective'
    idx = {tuple(f): i for i, f in enumerate(F.tolist())}
    U = np.asarray(p['chain_vecs']).astype(int); th = np.asarray(p['params'], float)
    dist = {tuple(np.asarray(p['seed_bits']).astype(int)): 1.0}
    print(name, 'seed idx', idx[tuple(p['seed_bits'].astype(int))], 'cost', Fc[idx[tuple(p['seed_bits'].astype(int))]])
    for t, (u, a) in enumerate(zip(U, th)):
        s = np.sin(a)**2; nd = {}; applied = []
        for x, pr in dist.items():
            y = tgt(np.array(x), u)
            if y is None: nd[x] = nd.get(x, 0) + pr
            else:
                applied.append((idx[x], idx[tuple(y)], pr))
                nd[x] = nd.get(x, 0) + pr*(1-s); nd[tuple(y)] = nd.get(tuple(y), 0) + pr*s
        dist = nd
        if applied:
            print(f' t={t:3d} |A|={np.count_nonzero(u)} theta={a:8.4f} sin2={s:.5f} applies to (from->to, mass):', [(i, j, round(m, 5)) for i, j, m in applied])
            print('      dist:', {f'{idx[x]}(c={Fc[idx[x]]:.0f})': round(pr, 5) for x, pr in sorted(dist.items(), key=lambda kv_: -kv_[1]) if pr > 1e-7})
