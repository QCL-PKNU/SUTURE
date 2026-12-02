import pickle, numpy as np, pandas as pd
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
b = pickle.load(open('third_party/SUTURE/suture/packs/bench10_bundle.pkl','rb'))
d = pd.read_csv('third_party/SUTURE/suture/results/bench10_kv.csv')
def tgt(x, u):
    xp = x + u
    if xp.min() >= 0 and xp.max() <= 1: return xp
    xm = x - u
    if xm.min() >= 0 and xm.max() <= 1: return xm
    return None
print('claim 2 cross-check vs CSV (purify, lam=0): min cost in my reachable set vs min best_cost_seen; optimum-hit seeds')
for p in b['paper_kv']:
    U = np.asarray(p['chain_vecs']).astype(int)
    cost = {tuple(f): c for f, c in zip(np.asarray(p['F_bits']).astype(int).tolist(), p['F_costs'])}
    reach = {tuple(np.asarray(p['seed_bits']).astype(int))}
    for u in U:
        reach |= {tuple(y) for x in reach for y in [tgt(np.array(x), u)] if y is not None}
    q = d[(d.instance == p['name']) & (d.arm == 'purify') & (d.lam == 0.0)]
    costs = sorted({cost[x] for x in reach})
    print(f"  {p['name']:12s} |reach|={len(reach):2d} reach costs={costs} best={min(p['F_costs'])}  CSV best_cost_seen min={q.best_cost_seen.min()} hit_opt seeds={int(q.hit_opt_seen.sum())}/12 "
          f"opt in reach={min(p['F_costs']) in costs}  consistent={(q.best_cost_seen.min() >= min(costs)) and ((q.hit_opt_seen.sum() > 0) == (min(p['F_costs']) in costs))}")
# claim 1 context: published soft ladder CSV
s = pd.read_csv('third_party/SUTURE/suture/results/scale_gcp.csv')
print(s.columns.tolist()); print(s.head(3).to_string())
for c in ['instance','lam','arm']:
    if c in s.columns: print(c, sorted(s[c].unique().tolist(), key=str))
