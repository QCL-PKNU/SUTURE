import pickle, sys, numpy as np
def desc(o, depth=0, maxd=4, name=''):
    ind = '  '*depth
    if isinstance(o, dict):
        print(f"{ind}{name} dict[{len(o)}] keys={list(o.keys())[:12]}")
        if depth < maxd:
            for i,(k,v) in enumerate(o.items()):
                if i >= 4: print(ind+'  ...'); break
                desc(v, depth+1, maxd, repr(k))
    elif isinstance(o, (list, tuple)):
        print(f"{ind}{name} {type(o).__name__}[{len(o)}]", (o[:3] if len(o) and not isinstance(o[0], (dict, list, tuple, np.ndarray)) else ''))
        if depth < maxd and len(o) and isinstance(o[0], (dict, list, tuple, np.ndarray)):
            desc(o[0], depth+1, maxd, '[0]')
    elif isinstance(o, np.ndarray):
        print(f"{ind}{name} ndarray{o.shape} {o.dtype}", o.ravel()[:8] if o.size else '')
    else:
        s = repr(o)
        print(f"{ind}{name} {type(o).__name__} {s[:120]}")
p = sys.argv[1]
with open(p,'rb') as f:
    b = pickle.load(f)
desc(b, maxd=int(sys.argv[2]) if len(sys.argv)>2 else 4)
