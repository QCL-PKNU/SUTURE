import pickle, numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
b = pickle.load(open('third_party/SUTURE/suture/packs/bench10_bundle.pkl','rb'))
kv = b['paper_kv']
p = kv[0]
for k, v in p.items():
    if isinstance(v, np.ndarray): print(k, 'ndarray', v.shape, v.dtype); print(v if v.size < 400 else v.ravel()[:60])
    elif isinstance(v, (list, tuple)): print(k, type(v).__name__, len(v), (type(v[0]).__name__, np.shape(v[0])) if len(v) else ''); print(v[:6] if len(repr(v[:6]))<1500 else repr(v[:2])[:1500])
    elif isinstance(v, dict): print(k, 'dict', list(v.keys())[:10])
    else: print(k, type(v).__name__, repr(v)[:300])
print()
for p in kv:
    print(p['name'], 'n',p['n'],'V',p['V'],'K',p['K'], 'nvec',len(p['chain_vecs']),'nparams',np.shape(p['params']), 'keys', [k for k in p.keys() if k not in ('name','scale','case','n','V','K')])
