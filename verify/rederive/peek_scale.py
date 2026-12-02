import pickle, numpy as np
b = pickle.load(open('third_party/SUTURE/suture/packs/scale_bundle.pkl','rb'))
print(b['lams'])
for inst in b['instances']:
    ch = inst['chain']; pr = inst['params']
    print(inst['name'], 'v',inst['v'],'K',inst['K'],'E',len(inst['edges']),'chain',type(ch).__name__,len(ch),'params',type(pr).__name__, np.shape(pr), 'seed',type(inst['seed_coloring']).__name__, np.shape(inst['seed_coloring']), 'channels', type(inst['channels']).__name__, (list(inst['channels'].keys())[:5] if isinstance(inst['channels'],dict) else len(inst['channels'])))
i0 = b['instances'][0]
print(i0['edges']); print(i0['chain'][:12]); print(np.asarray(i0['params'])[:12]); print(i0['seed_coloring'])
c = i0['channels']
if isinstance(c, dict):
    k = list(c.keys())[0]; print(k, type(c[k]))
    v = c[k]
    if isinstance(v, dict): print(list(v.keys())[:6]); 
    elif isinstance(v,(list,tuple)): print(len(v), type(v[0]), np.shape(v[0]))
    else: print(np.shape(v))
