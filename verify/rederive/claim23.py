import pickle, numpy as np, pandas as pd
np.set_printoptions(linewidth=220, precision=4, suppress=True)
b = pickle.load(open('third_party/SUTURE/suture/packs/bench10_bundle.pkl','rb'))
kv = b['paper_kv']
d = pd.read_csv('third_party/SUTURE/suture/results/bench10_kv.csv')

def step_target(x, u):
    """return the partner state of x under transition vector u, or None if u does not apply."""
    xp = x + u
    if xp.min() >= 0 and xp.max() <= 1: return xp
    xm = x - u
    if xm.min() >= 0 and xm.max() <= 1: return xm
    return None

rows = []
for p in kv:
    U = np.asarray(p['chain_vecs']).astype(int); th = np.asarray(p['params'], float)
    seed = np.asarray(p['seed_bits']).astype(int)
    F = np.asarray(p['F_bits']).astype(int); Fc = np.asarray(p['F_costs'], float)
    C = np.asarray(p['constr']).astype(int)
    # sanity: constraints, C u = 0, F feasible, seed feasible, active sets = supp(u), both x+u and x-u never valid simultaneously
    A, bb = C[:, :-1], C[:, -1]
    assert (A @ U.T == 0).all(), 'C u != 0'
    assert (A @ F.T == bb[:, None]).all()
    assert (A @ seed == bb).all()
    assert all(sorted(np.flatnonzero(u).tolist()) == sorted(list(a)) for u, a in zip(U, p['active_sets']))
    cost = {tuple(f): c for f, c in zip(F.tolist(), Fc)}
    best = Fc.min()
    assert abs(best - p['best_cost']) < 1e-9
    # (a) structural reachability, one pass in chain order: every applicable transition may stay or move
    reach = {tuple(seed)}
    for u in U:
        new = set()
        for x in reach:
            y = step_target(np.array(x), u)
            if y is not None: new.add(tuple(y))
        reach |= new
    # (b) closure under repeated passes (order-free connectivity)
    clos = {tuple(seed)}; frontier = [tuple(seed)]
    while frontier:
        x = frontier.pop()
        for u in U:
            y = step_target(np.array(x), u)
            if y is not None and tuple(y) not in clos:
                clos.add(tuple(y)); frontier.append(tuple(y))
    # (c) exact distribution with the shipped angles
    dist = {tuple(seed): 1.0}
    for u, t in zip(U, th):
        s = np.sin(t)**2
        nd = {}
        for x, pr in dist.items():
            y = step_target(np.array(x), u)
            if y is None:
                nd[x] = nd.get(x, 0) + pr
            else:
                nd[x] = nd.get(x, 0) + pr*(1-s)
                nd[tuple(y)] = nd.get(tuple(y), 0) + pr*s
        dist = nd
    assert abs(sum(dist.values()) - 1) < 1e-12
    assert all(x in cost for x in reach), 'reachable state not in F_bits'
    assert all(x in cost for x in clos)
    supp = {x for x, pr in dist.items() if pr > 1e-9}
    E_ideal = sum(pr*cost[x] for x, pr in dist.items())
    P_opt = sum(pr for x, pr in dist.items() if cost[x] == best)
    arg_ideal = abs(E_ideal - best)/abs(best)
    arg_unif = abs(Fc.mean() - best)/abs(best)
    opt_in_reach = any(cost[x] == best for x in reach)
    opt_in_clos = any(cost[x] == best for x in clos)
    q = d[d.instance == p['name']]
    def med(arm, lam, col='ARG'):
        s = q[(q.arm == arm) & (q.lam == lam)]
        return s[col].median(), s[col].min(), s[col].max(), int(s.survived.sum()), len(s)
    pur0 = med('purify', 0.0); rep0 = med('repair', 0.0)
    rep2 = med('repair', 2.0); ru2 = med('rec_uniform', 2.0); pur2 = med('purify', 2.0)
    rows.append(dict(name=p['name'], n=p['n'], nF=len(F), nT=len(U), reach=len(reach), clos=len(clos), supp=len(supp),
                     opt_reach=opt_in_reach, opt_clos=opt_in_clos, P_opt=P_opt, best=best, seedcost=cost[tuple(seed)],
                     E_ideal=E_ideal, arg_ideal=arg_ideal,
                     pur0_med=pur0[0], pur0_min=pur0[1], pur0_max=pur0[2],
                     arg_unif=arg_unif, rep2_med=rep2[0], rep2_min=rep2[1], rep2_max=rep2[2], rep2_surv=rep2[3],
                     ru2_med=ru2[0], pur2_med=pur2[0], pur2_surv=pur2[3]))
r = pd.DataFrame(rows)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print('--- claim 2 ---')
print(r[['name','n','nF','nT','reach','clos','supp','opt_reach','opt_clos','P_opt','best','seedcost']].to_string(index=False))
print('--- claim 3a: purify lam=0 ---')
r['d_pur0'] = r.pur0_med - r.arg_ideal
print(r[['name','E_ideal','best','arg_ideal','pur0_med','pur0_min','pur0_max','d_pur0']].to_string(index=False))
print('--- claim 3b: repair lam=2 vs uniform over F ---')
r['rep2/unif'] = r.rep2_med / r.arg_unif
r['rep2/ru2'] = r.rep2_med / r.ru2_med
r['unif/ideal'] = r.arg_unif / r.arg_ideal.replace(0, np.nan)
print(r[['name','arg_unif','rep2_med','rep2_min','rep2_max','rep2_surv','ru2_med','rep2/unif','rep2/ru2','arg_ideal','pur2_med','pur2_surv']].to_string(index=False))
print('max |rep2/unif - 1| =', (r['rep2/unif']-1).abs().max(), ' max |rep2/ru2 - 1| =', (r['rep2/ru2']-1).abs().max())
r.to_csv('verify/rederive/claim23_table.csv', index=False)
