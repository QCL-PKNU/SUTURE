import pandas as pd, numpy as np
pd.set_option('display.width', 250)
s = pd.read_csv('third_party/SUTURE/suture/results/scale_gcp.csv')
q = s[s.instance.isin(['gcp_p24_s0','gcp_p32_s0','gcp_p40_s0']) & (s.lam == 0.5)]
print(q.groupby(['instance','arm']).agg(n=('seed','size'), surv=('survived','sum'), reg_mean=('reg_mean_conflicts','median'), reg_min=('reg_min_conflicts','median')).round(3).to_string())
