import pickle, numpy as np, pandas as pd
np.set_printoptions(linewidth=220, precision=6, suppress=True)
b = pickle.load(open('third_party/SUTURE/suture/packs/bench10_bundle.pkl','rb'))
kv = {p['name']: p for p in b['paper_kv']}
d = pd.read_csv('third_party/SUTURE/suture/results/bench10_kv.csv')
def tgt(x, u):
    xp = x + u
    if xp.min() >= 0 and xp.max() <= 1: return xp
    xm = x - u
    if xm.min() >= 0 and xm.max() <= 1: return xm
    return None
def exact(p, f=lambda t: np.sin(t)**2):
    U = np.asarray(p['chain_vecs']).astype(int); th = np.asarray(p['params'], float)
    dist = {tuple(np.asarray(p['seed_bits']).astype(int)): 1.0}
    for u, t in zip(U, th):
        s = f(t); nd = {}
        for x, pr in dist.items():
            y = tgt(np.array(x), u)
            if y is None: nd[x] = nd.get(x, 0) + pr
            else:
                nd[x] = nd.get(x, 0) + pr*(1-s); nd[tuple(y)] = nd.get(tuple(y), 0) + pr*s
        dist = nd
    return dist
for name in ['kv_v4e3_c3','kv_v4e4_c5','kv_v4e3_c2','kv_v5e4_c8','kv_v4e3_c6','kv_v4e4_c7','kv_v4e4_c10']:
    p = kv[name]; cost = {tuple(f): c for f, c in zip(np.asarray(p['F_bits']).astype(int).tolist(), p['F_costs'])}
    best = min(cost.values())
    dist = exact(p)
    bycost = {}
    for x, pr in dist.items(): bycost[cost[x]] = bycost.get(cost[x], 0) + pr
    print(name, 'best', best, 'cost distribution (exact):', {k: round(v, 6) for k, v in sorted(bycost.items())})
    q = d[(d.instance==name)&(d.arm=='purify')&(d.lam==0.0)].sort_values('seed')
    Es = best*(1+q.ARG.values)
    print('   CSV per-seed mean cost:', np.round(Es, 4), ' mean', Es.mean().round(4), ' exact E', round(sum(pr*cost[x] for x,pr in dist.items()), 4))
    # which transitions actually applied with tiny prob?
    th = np.asarray(p['params'], float)
    print('   sin^2(theta):', np.round(np.sin(th)**2, 5))
