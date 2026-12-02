import pickle, numpy as np, itertools
b = pickle.load(open('third_party/SUTURE/suture/packs/hard_ladder_bundle.pkl','rb'))

def proper(col, adj):
    return all(col[u] != col[w] for u in range(len(col)) for w in adj[u])

def move(col, adj, u, cf, ct):
    """colour-level rule: vertex u moves cf<->ct iff it holds one of them and no neighbour holds the target."""
    c = col[u]
    if c == cf: tgt = ct
    elif c == ct: tgt = cf
    else: return None
    if any(col[w] == tgt for w in adj[u]): return None
    n = list(col); n[u] = tgt
    return tuple(n)

def one_pass(seed, adj, chain):
    reach = {seed}
    for (u, cf, ct) in chain:
        new = {m for x in reach for m in [move(x, adj, u, cf, ct)] if m is not None}
        reach |= new
    return reach

def closure(seed, adj, moves):
    seen = {seed}; fr = [seed]
    while fr:
        x = fr.pop()
        for (u, cf, ct) in moves:
            m = move(x, adj, u, cf, ct)
            if m is not None and m not in seen: seen.add(m); fr.append(m)
    return seen

def encode(col, v, K, edges):
    x = np.zeros(v*K + len(edges)*K, dtype=np.int8)
    for u, c in enumerate(col): x[u*K + c] = 1
    for e, (a, w) in enumerate(edges):
        for c in range(K):
            x[v*K + e*K + c] = 1 - (col[a] == c) - (col[w] == c)
    return x

for inst in b['instances']:
    v, K = inst['v'], inst['K']; edges = [tuple(e) for e in inst['edges']]
    adj = [[] for _ in range(v)]
    for a, w in edges: adj[a].append(w); adj[w].append(a)
    seed = tuple(int(c) for c in inst['seed_coloring']); chain = [tuple(t) for t in inst['chain']]
    assert proper(seed, adj)
    # own enumeration of proper colourings vs the bundle's list (v<=14: 3^14 = 4.8M, enumerate by DFS)
    cnt = 0; stack = [()]
    while stack:
        p = stack.pop()
        if len(p) == v: cnt += 1; continue
        u = len(p)
        for c in range(K):
            if all(p[w] != c for w in adj[u] if w < u): stack.append(p + (c,))
    assert cnt == len(inst['proper']), (cnt, len(inst['proper']))
    assert all(set(t[1:]) <= {0, 1, 2} and (t[1], t[2]) in [(0, 1), (0, 2)] for t in chain)
    r1 = one_pass(seed, adj, chain)
    rc = closure(seed, adj, chain)
    all3 = chain + [(u, 1, 2) for u in range(v)]
    rc3 = closure(seed, adj, all3)
    # also: one pass with the (u,1,2) move inserted after each vertex's two transitions
    chain3 = [m for u in range(v) for m in [(u, 0, 1), (u, 0, 2), (u, 1, 2)]]
    r13 = one_pass(seed, adj, chain3)
    # frozen-vertex diagnostic for the seed: how many single-vertex recolourings of the seed are proper at all
    free = [(u, c) for u in range(v) for c in range(K) if c != seed[u] and all(seed[w] != c for w in adj[u])]
    # cost
    W = np.asarray(inst['W']); cost = lambda col: int(sum(W[u, c] for u, c in enumerate(col)))
    xs = tuple(inst['x_star'])
    # --- independent path: support of the shipped lam=0 channel tables on the bit register ---
    ch0 = inst['channels'][0.0]; act = [np.asarray(a) for a in inst['active_sets']]
    n = inst['n']; assert n == v*K + len(edges)*K
    x0 = encode(seed, v, K, edges)
    dist = {x0.tobytes(): 1.0}; missing = 0
    for t in range(len(chain)):
        A = act[t]; nd = {}
        for kb, pr in dist.items():
            x = np.frombuffer(kb, dtype=np.int8)
            ent = ch0.get((t, bytes(x[A].tolist())))
            if ent is None:
                missing += 1; nd[kb] = nd.get(kb, 0) + pr; continue
            codes, probs = ent
            for code, q in zip(codes, probs):
                if q < 1e-9: continue
                y = x.copy()
                for i in range(len(A)): y[A[i]] = (int(code) >> i) & 1
                nd[y.tobytes()] = nd.get(y.tobytes(), 0) + pr*q
        dist = nd
    supp_bits = {kb: pr for kb, pr in dist.items() if pr > 1e-6}
    enc_reach = {encode(c, v, K, edges).tobytes() for c in r1}
    same = set(supp_bits) == enc_reach
    # exact probabilities from my rule with the shipped angles
    th = np.asarray(inst['params'], float)
    d2 = {seed: 1.0}
    for (u, cf, ct), a in zip(chain, th):
        s = np.sin(a)**2; nd = {}
        for x, pr in d2.items():
            m = move(x, adj, u, cf, ct)
            if m is None: nd[x] = nd.get(x, 0) + pr
            else: nd[x] = nd.get(x, 0) + pr*(1-s); nd[m] = nd.get(m, 0) + pr*s
        d2 = nd
    pmax_diff = max(abs(supp_bits.get(encode(c, v, K, edges).tobytes(), 0) - pr) for c, pr in d2.items())
    print(f"{inst['name']}: v={v} |E|={len(edges)} n={n} #proper={cnt} seed cost={cost(seed)} e_trained={inst['e_trained']} x*cost={cost(xs)} e_star={inst['e_star']}")
    print(f"   one-pass reach={len(r1)}  closure(0-1,0-2)={len(rc)}  closure(+1-2)={len(rc3)}  one-pass(+1-2)={len(r13)}  proper single-vertex recolourings of seed={len(free)} {free}")
    print(f"   lam=0 channel-table support={len(supp_bits)} (missing restrictions hit: {missing})  matches rule-based reach: {same}  max |P_table - P_rule| = {pmax_diff:.2e}")
    print(f"   reach states (colouring, cost, P_rule):", [(''.join(map(str, c)), cost(c), round(pr, 4)) for c, pr in sorted(d2.items(), key=lambda z: -z[1])])
    print(f"   optimum x* in one-pass reach: {xs in r1}; in closure: {xs in rc}; in closure(+1-2): {xs in rc3}; E_ideal cost = {sum(pr*cost(c) for c, pr in d2.items()):.4f}")
