# Own re-simulation of the published lam=0 'purify' protocol on the ideal chain:
# 1024 shots, each segment = ideal transition (binomial firing per register state) then multinomial(1024) reallocation.
import pickle, numpy as np, pandas as pd
b = pickle.load(open('third_party/SUTURE/suture/packs/bench10_bundle.pkl','rb'))
d = pd.read_csv('third_party/SUTURE/suture/results/bench10_kv.csv')
rng = np.random.default_rng(20261202)
R, S = 1200, 1024
def tgt(x, u):
    xp = x + u
    if xp.min() >= 0 and xp.max() <= 1: return xp
    xm = x - u
    if xm.min() >= 0 and xm.max() <= 1: return xm
    return None
rows = []
for p in b['paper_kv']:
    U = np.asarray(p['chain_vecs']).astype(int); th = np.asarray(p['params'], float)
    F = np.asarray(p['F_bits']).astype(int); Fc = np.asarray(p['F_costs'], float); best = Fc.min()
    cost = {tuple(f): c for f, c in zip(F.tolist(), Fc)}
    seed = tuple(np.asarray(p['seed_bits']).astype(int))
    # closure state list
    states = [seed]; pos = {seed: 0}; i = 0
    while i < len(states):
        for u in U:
            y = tgt(np.array(states[i]), u)
            if y is not None and tuple(y) not in pos:
                pos[tuple(y)] = len(states); states.append(tuple(y))
        i += 1
    ns = len(states); c = np.array([cost[s] for s in states])
    cnt = np.zeros((R, ns), dtype=np.int64); cnt[:, 0] = S
    pex = np.zeros(ns); pex[0] = 1
    for u, a in zip(U, th):
        s = np.sin(a)**2
        pairs = [(i, pos[tuple(y)]) for i in range(ns) for y in [tgt(np.array(states[i]), u)] if y is not None]
        if pairs:
            new = cnt.copy(); npx = pex.copy()
            for i, j in pairs:
                f = rng.binomial(cnt[:, i], s)
                new[:, i] -= f; new[:, j] += f
                npx[i] -= pex[i]*s; npx[j] += pex[i]*s
            cnt = new; pex = npx
        # multinomial reallocation happens every segment in the published runner
        cnt = rng.multinomial(S, cnt / S)
    arg = np.abs((cnt @ c)/S - best)/best
    ideal = abs(pex @ c - best)/best
    # sampling distribution of median-of-12 and mean-of-12
    G = 4000
    idx = rng.integers(0, R, size=(G, 12))
    med12 = np.median(arg[idx], axis=1); mean12 = arg[idx].mean(axis=1)
    q = d[(d.instance == p['name']) & (d.arm == 'purify') & (d.lam == 0.0)]
    pm, pmean = q.ARG.median(), q.ARG.mean()
    pct_med = np.mean(med12 <= pm + 1e-12); pct_med_lo = np.mean(med12 < pm - 1e-12)
    pct_mean = np.mean(mean12 <= pmean + 1e-12); pct_mean_lo = np.mean(mean12 < pmean - 1e-12)
    rows.append(dict(name=p['name'], ideal=ideal, sim_mean=arg.mean(), sim_sd_run=arg.std(), sim_med12_lo=np.quantile(med12, .025), sim_med12_hi=np.quantile(med12, .975),
                     pub_med=pm, pctl_med=f'{pct_med_lo:.3f}-{pct_med:.3f}', pub_mean=pmean, sim_mean12_lo=np.quantile(mean12, .025), sim_mean12_hi=np.quantile(mean12, .975),
                     pctl_mean=f'{pct_mean_lo:.3f}-{pct_mean:.3f}', pub_sd_run=q.ARG.std(ddof=1)))
pd.set_option('display.width', 260); pd.set_option('display.max_columns', 40)
print(pd.DataFrame(rows).round(5).to_string(index=False))
