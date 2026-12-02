import pickle, numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
b = pickle.load(open('third_party/SUTURE/suture/packs/hard_ladder_bundle.pkl','rb'))
print(type(b), list(b.keys()) if isinstance(b, dict) else len(b))
def show(o, name, depth=0):
    ind = '  '*depth
    if isinstance(o, dict):
        ks = list(o.keys())
        print(f'{ind}{name}: dict[{len(o)}] keys={ks[:10]}')
        if depth < 3:
            for k in ks[:14]: show(o[k], repr(k), depth+1)
    elif isinstance(o, np.ndarray):
        print(f'{ind}{name}: ndarray{o.shape} {o.dtype}', o if o.size <= 60 else o.ravel()[:20])
    elif isinstance(o, (list, tuple)):
        print(f'{ind}{name}: {type(o).__name__}[{len(o)}]', o[:8] if len(repr(o[:8])) < 300 else (type(o[0]).__name__))
        if depth < 3 and len(o) and isinstance(o[0], (dict,)): show(o[0], '[0]', depth+1)
    else:
        print(f'{ind}{name}: {type(o).__name__} {repr(o)[:200]}')
show(b, 'bundle')
