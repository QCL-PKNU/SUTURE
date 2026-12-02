import pickle, numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
b = pickle.load(open('third_party/SUTURE/suture/packs/hard_ladder_bundle.pkl','rb'))
for inst in b['instances']:
    print('=====', inst['name'], 'keys', list(inst.keys()))
    for k, v in inst.items():
        if k in ('channels',): 
            ch = v[0.0]
            print('  channels[0.0]:', type(ch).__name__, (list(ch.keys())[:6] if isinstance(ch, dict) else len(ch)))
            if isinstance(ch, dict):
                k0 = list(ch.keys())[0]; print('    first key', k0, type(ch[k0]).__name__, (np.shape(ch[k0]) if not isinstance(ch[k0], (dict,tuple,list)) else (len(ch[k0]), [type(z).__name__ for z in ch[k0]][:4])))
            continue
        if isinstance(v, np.ndarray): print(' ', k, 'ndarray', v.shape, v.tolist() if v.size <= 80 else '...')
        elif isinstance(v, (list, tuple)): print(' ', k, type(v).__name__, len(v), v if len(repr(v)) < 600 else repr(v[:6]) + '...')
        elif isinstance(v, dict): print(' ', k, 'dict', len(v), list(v.keys())[:8])
        else: print(' ', k, repr(v)[:200])
