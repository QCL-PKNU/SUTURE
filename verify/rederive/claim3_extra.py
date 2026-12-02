import pickle, numpy as np, pandas as pd
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
b = pickle.load(open('third_party/SUTURE/suture/packs/bench10_bundle.pkl','rb'))
kv = {p['name']: p for p in b['paper_kv']}
d = pd.read_csv('third_party/SUTURE/suture/results/bench10_kv.csv')
r = pd.read_csv('verify/rederive/claim23_table.csv').set_index('name')
out = []
for name, p in kv.items():
    Fc = np.asarray(p['F_costs'], float); best = Fc.min()
    q = d[d.instance == name]
    a = q[(q.arm=='purify')&(q.lam==0.0)]
    m, se = a.ARG.mean(), a.ARG.std(ddof=1)/np.sqrt(len(a))
    z = (m - r.loc[name,'arg_ideal'])/se if se > 0 else np.nan
    rp = q[(q.arm=='repair')&(q.lam==2.0)]; ru = q[(q.arm=='rec_uniform')&(q.lam==2.0)]
    unif = r.loc[name,'arg_unif']
    popt_unif = 100*np.mean(Fc == best)
    out.append(dict(name=name, ideal=r.loc[name,'arg_ideal'], pur0_mean=m, pur0_se=se, z=z,
                    pur0_bestseen=a.best_cost_seen.min(), pur0_hit=int(a.hit_opt_seen.sum()), pur0_bsp=a.best_solution_probs.median(),
                    unif=unif, rep2_mean=rp.ARG.mean(), rep2_se=rp.ARG.std(ddof=1)/np.sqrt(12),
                    rep2_z_unif=(rp.ARG.mean()-unif)/(rp.ARG.std(ddof=1)/np.sqrt(12)),
                    n_above=int((rp.ARG>unif).sum()),
                    ru2_mean=ru.ARG.mean(), paired_rep_gt_ru=int((rp.sort_values('seed').ARG.values>ru.sort_values('seed').ARG.values).sum()),
                    popt_unif=popt_unif, rep2_bsp=rp.best_solution_probs.median(), ru2_bsp=ru.best_solution_probs.median(),
                    rep2_incon=rp.in_constraints_probs.median()))
o = pd.DataFrame(out)
print(o.round(4).to_string(index=False))
# context: ratio median(repair ARG)/uniform ARG at every lam
print('\nmedian repair ARG / uniform-over-F ARG by lam')
t = {}
for name in kv:
    q = d[(d.instance==name)&(d.arm=='repair')]
    t[name] = (q.groupby('lam').ARG.median()/r.loc[name,'arg_unif']).round(3)
print(pd.DataFrame(t).T.to_string())
print('\nmedian rec_uniform ARG / uniform-over-F ARG by lam')
t = {}
for name in kv:
    q = d[(d.instance==name)&(d.arm=='rec_uniform')]
    t[name] = (q.groupby('lam').ARG.median()/r.loc[name,'arg_unif']).round(3)
print(pd.DataFrame(t).T.to_string())
