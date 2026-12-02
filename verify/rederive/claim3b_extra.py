import pickle, numpy as np, pandas as pd
from scipy import stats
pd.set_option('display.width', 260); pd.set_option('display.max_columns', 40)
b = pickle.load(open('third_party/SUTURE/suture/packs/bench10_bundle.pkl','rb'))
d = pd.read_csv('third_party/SUTURE/suture/results/bench10_kv.csv')
rows = []
for p in b['paper_kv']:
    Fc = np.asarray(p['F_costs'], float); best = Fc.min()
    unif_arg = abs(Fc.mean()-best)/best; unif_popt = 100*np.mean(Fc == best)
    q = d[(d.instance == p['name']) & (d.lam == 2.0)]
    rp = q[q.arm == 'repair'].sort_values('seed'); ru = q[q.arm == 'rec_uniform'].sort_values('seed')
    t_arg = stats.ttest_1samp(rp.ARG.values, unif_arg)
    w = stats.wilcoxon(rp.ARG.values - ru.ARG.values)
    rows.append(dict(name=p['name'], nF=len(Fc), unif_arg=unif_arg, rep_med=rp.ARG.median(), rep_mean=rp.ARG.mean(),
                     dev_med_pct=100*(rp.ARG.median()/unif_arg-1), seed_dev_min=100*(rp.ARG.min()/unif_arg-1), seed_dev_max=100*(rp.ARG.max()/unif_arg-1),
                     p_t_vs_unif=t_arg.pvalue, ru_med=ru.ARG.median(), dev_vs_ru_pct=100*(rp.ARG.median()/ru.ARG.median()-1), p_wilc_rep_vs_ru=w.pvalue,
                     unif_popt=unif_popt, rep_popt_mean=rp.best_solution_probs.mean(), ru_popt_mean=ru.best_solution_probs.mean()))
o = pd.DataFrame(rows)
print(o.round(4).to_string(index=False))
print('packs with |median dev| > 5%:', o.name[o.dev_med_pct.abs() > 5].tolist())
print('packs where t-test vs uniform p<0.05/16:', o.name[o.p_t_vs_unif < 0.05/16].tolist())
print('packs where paired wilcoxon repair vs rec_uniform p<0.05/16:', o.name[o.p_wilc_rep_vs_ru < 0.05/16].tolist())
print('number of per-seed repair ARGs deviating >10% from uniform:', int(sum(((d[(d.instance==p['name'])&(d.lam==2.0)&(d.arm=='repair')].ARG/ (abs(np.mean(p['F_costs'])-min(p['F_costs']))/min(p['F_costs'])) - 1).abs() > 0.10).sum() for p in b['paper_kv'])), 'of', 16*12)
