import pandas as pd
d = pd.read_csv('third_party/SUTURE/suture/results/bench10_kv.csv')
print(d.shape); print(d.dtypes)
for c in ['family','instance','scale','n','lam','seed','arm','shots','survived']:
    print(c, sorted(d[c].unique().tolist(), key=str))
print(d.groupby(['arm','lam']).size().unstack())
print(d.groupby(['arm','lam']).survived.mean().unstack())
