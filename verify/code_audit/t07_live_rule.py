"""(7) ideal_step / ideal_path / train_dp / coverage_chain against the definition (x+u or x-u binary)."""
from common import *
from itertools import product
kv = tl.load_kv()
rng = np.random.default_rng(3)

def is_bin(v):
    return bool(((v == 0) | (v == 1)).all())

tot = 0
for inst in kv:
    F = inst.meta["F_bits"]
    A_, b_ = inst.C[:, :-1], inst.C[:, -1]
    # sanity of the pack: F feasible, C u = 0, cost(F) == F_costs, best == min
    assert (F.astype(int) @ A_.T == b_).all()
    assert (inst.vecs.astype(int) @ A_.T == 0).all(), "C u != 0"
    assert np.allclose(inst.cost(F), inst.meta["F_costs"]), inst.name
    assert abs(inst.meta["F_costs"].min() - inst.meta["best_cost"]) < 1e-9
    Fset = {f.tobytes() for f in F}
    idx = rng.integers(len(F), size=min(len(F), 400))
    X = F[idx].copy()
    nlive = 0
    for t in range(inst.T):
        u = inst.vecs[t].astype(int)
        plus = np.array([is_bin(x + u) for x in X.astype(int)])
        minus = np.array([is_bin(x - u) for x in X.astype(int)])
        assert not (plus & minus).any()
        la, lb = tl.live_mask(inst, t, X)
        assert np.array_equal(la, plus) and np.array_equal(lb, minus), (inst.name, t)
        nlive += int((plus | minus).sum())
        # theta = pi/2 -> every live shot moves to x+u / x-u ; theta = 0 -> nothing moves
        i1 = inst.with_theta(np.full(inst.T, np.pi / 2)); i0 = inst.with_theta(np.zeros(inst.T))
        Z1 = tl.ideal_step(i1, t, X, rng); Z0 = tl.ideal_step(i0, t, X, rng)
        want = X.astype(int).copy()
        want[plus] += u; want[minus] -= u
        assert np.array_equal(Z1.astype(int), want) and np.array_equal(Z0, X)
        assert all(z.tobytes() in Fset for z in Z1), "fired state left F"
        tot += len(X)
    # firing frequency = sin^2(theta) on live shots
    t = int(np.argmax([(tl.live_mask(inst, t, F)[0] | tl.live_mask(inst, t, F)[1]).sum() for t in range(inst.T)]))
    la, lb = tl.live_mask(inst, t, F); live = la | lb
    Xl = np.repeat(F[live][:1], 200000, axis=0)
    th = 0.83; it = inst.with_theta(np.full(inst.T, th))
    fr = (tl.ideal_step(it, t, Xl, rng) != Xl).any(axis=1).mean()
    assert abs(fr - np.sin(th) ** 2) < 5 * np.sqrt(0.25 / 200000)
    # ideal_path for a random deterministic firing pattern vs manual application of the definition
    d = rng.random(inst.T) < 0.5
    idet = inst.with_theta(np.where(d, np.pi / 2, 0.0))
    path = tl.ideal_path(idet)
    x = inst.seed_bits.astype(int).copy()
    for t in range(inst.T):
        u = inst.vecs[t].astype(int)
        if d[t]:
            if is_bin(x + u): x = x + u
            elif is_bin(x - u): x = x - u
        assert np.array_equal(path[t].astype(int), x), (inst.name, t)
    print(f"{inst.name}: live rule == definition on {len(X)} random feasible states x T={inst.T} ({nlive} live cases); "
          f"fire/stay moves, feasibility, sin^2 rate ({fr:.4f} vs {np.sin(th)**2:.4f}), ideal_path OK")

# train_dp vs brute force over all firing patterns on truncated chains, and vs an independent BFS
def bfs_min(inst):
    R = {tuple(inst.seed_bits.astype(int))}
    for t in range(inst.T):
        u = inst.vecs[t].astype(int); new = set()
        for s in R:
            x = np.array(s)
            if is_bin(x + u): new.add(tuple(x + u))
            elif is_bin(x - u): new.add(tuple(x - u))
        R |= new
    Xr = np.array(sorted(R), dtype=np.int8)
    return float(inst.cost(Xr).min()), len(R)

for inst in kv[:11]:
    dp = tl.train_dp(inst)
    mn, nr = bfs_min(inst)
    idet = inst.with_theta(dp["theta"])
    end = tl.ideal_path(idet)[-1]
    c_end = float(inst.cost(end[None, :])[0])
    ok = abs(dp["end_cost"] - mn) < 1e-9 and nr == dp["reachable"] and abs(c_end - dp["end_cost"]) < 1e-9
    # brute force on a truncated chain
    Tt = 12
    tr = tl.Instance(inst.name + "_tr", inst.family, inst.n, inst.C, inst.seed_bits, inst.vecs[:Tt], inst.theta[:Tt], dict(inst.meta))
    dpt = tl.train_dp(tr)
    best = np.inf
    for bits in product((0, 1), repeat=Tt):
        x = inst.seed_bits.astype(int).copy()
        for t in range(Tt):
            if bits[t]:
                u = inst.vecs[t].astype(int)
                if is_bin(x + u): x = x + u
                elif is_bin(x - u): x = x - u
        best = min(best, float(inst.cost(x.astype(np.int8)[None, :])[0]))
    ok2 = abs(best - dpt["end_cost"]) < 1e-9
    print(f"{inst.name}: train_dp end_cost={dp['end_cost']} == BFS min {mn} (reachable {dp['reachable']} == {nr}); "
          f"path of returned theta ends at cost {c_end}; best_cost={inst.meta['best_cost']}; "
          f"truncated T=12 brute force over 4096 patterns == dp: {ok2}  -> {'OK' if ok and ok2 else 'FAIL'}")
    assert ok and ok2

# coverage_chain vs an independent implementation using x +/- u
def my_cov(inst, max_len=400):
    seen, base = set(), []
    for v in inst.vecs:
        if v.tobytes() not in seen:
            seen.add(v.tobytes()); base.append(v.astype(int))
    R = {tuple(inst.seed_bits.astype(int))}; picked = []
    while len(picked) < max_len:
        grew = False
        for i, u in enumerate(base):
            new = set()
            for s in R:
                x = np.array(s)
                if is_bin(x + u): new.add(tuple(x + u))
                elif is_bin(x - u): new.add(tuple(x - u))
            new -= R
            if new:
                R |= new; picked.append(i); grew = True
                if len(picked) >= max_len: break
        if not grew: break
    return [base[i] for i in picked], R
for inst in kv[:11]:
    cc = tl.coverage_chain(inst)
    vecs, R = my_cov(inst)
    Fset = {tuple(f.astype(int)) for f in inst.meta["F_bits"]}
    ok = len(vecs) == cc.T and all(np.array_equal(a, b.astype(int)) for a, b in zip(vecs, cc.vecs)) and cc.meta["coverage"] == len(R)
    print(f"{inst.name}: coverage_chain T={cc.T} coverage={cc.meta['coverage']} (|F|={len(Fset)}, reachable subset of F: {R <= Fset}) "
          f"== independent implementation: {ok}; theta all zero: {bool((cc.theta == 0).all())}")
    assert ok and R <= Fset
print("checked", tot, "state-segment pairs")
