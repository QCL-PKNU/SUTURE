"""(1) theta-blindness of Dem and st_decode (all modes), incl. a poisoned-theta / poisoned-cost run
and a run_chain-level replay test."""
from common import *
import ast, inspect, copy

soft, _ = tl.load_soft()
store = tl.ChannelStore(STORE_SOFT)
rng0 = np.random.default_rng(7)
MODES = sorted(set(tl.ST_MODES.values()))
print("modes tested:", MODES)

# ---- static: which attributes of `inst` do the decoder paths touch? ---------------------------
def attrs_of(fn, var="inst"):
    src = inspect.getsource(fn)
    import textwrap
    tree = ast.parse(textwrap.dedent(src))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == var:
            out.add(node.attr)
    return out
print("st_decode reads inst.:", sorted(attrs_of(tl.st_decode)))
print("live_mask reads inst.:", sorted(attrs_of(tl.live_mask)))
print("Dem.__init__ reads inst.:", sorted(attrs_of(tl.Dem.__init__)))
print("Instance.codes reads self.:", sorted(attrs_of(tl.Instance.codes, "self")))
print("mle_pi source mentions theta/cost:", any(w in inspect.getsource(tl.mle_pi) for w in ("theta", "cost", "best")))
for fn in (tl.st_decode, tl.live_mask, tl.Dem.__init__, tl.mle_pi, tl.Instance.codes, cb.apply_readout):
    s = inspect.getsource(fn)
    code_only = "\n".join(l.split("#")[0] for l in s.split("\n"))
    # strip the docstring crudely
    print(f"  {fn.__qualname__}: 'theta' in code text: {'.theta' in code_only}; 'cost' : {'cost' in code_only}; 'meta': {'meta' in code_only}")

n_cmp = 0
for inst in (soft[0], soft[1], soft[7]):
    for lam in (1.0, 4.0, 16.0):
        dem_ref = tl.Dem(inst, store, lam)
        # same instance with random angles and with a poisoned theta / cost / meta
        inst_rand = inst.with_theta(rng0.uniform(-10, 10, size=inst.T))
        inst_poi = inst.with_theta(inst.theta.copy())
        inst_poi.theta = Poison()
        inst_poi.cost = Poison()
        inst_poi.colors = Poison()
        inst_poi.seed_bits = Poison()
        inst_poi.C = Poison(); inst_poi.Amat = Poison(); inst_poi.bvec = Poison()
        inst_poi.feasible = Poison()
        tm = TrapMeta(inst.meta); inst_poi.meta = tm
        dem_rand = tl.Dem(inst_rand, store, lam)
        dem_poi = tl.Dem(inst_poi, store, lam)
        for t in range(inst.T):
            for d in (dem_rand, dem_poi):
                for k in dem_ref.stay[t]:
                    assert np.array_equal(dem_ref.stay[t][k], d.stay[t][k])
                    assert np.array_equal(dem_ref.fire[t][k], d.fire[t][k])
        # registers: random walk on the support under random firing so that both live patterns occur
        chan = tl.Channel(inst, store, lam)
        S = 64
        X = np.tile(inst.seed_bits, (S, 1))
        states = {m: ({}, {}, {}) for m in MODES}
        for t in range(inst.T):
            Y = tl.noisy_step(inst, chan, t, X, rng0)          # genuine device (paper angles)
            Yj = rng0.integers(0, 2, size=Y.shape, dtype=np.int8)  # junk
            for Yuse in (Y, Yj):
                for mode in MODES:
                    outs = []
                    for which, (ii, dd) in enumerate(((inst, dem_ref), (inst_rand, dem_rand), (inst_poi, dem_poi))):
                        info = {}
                        st = copy.deepcopy(states[mode][which])
                        Z = tl.st_decode(ii, dd, t, X, Yuse, np.random.default_rng(1000 + t), mode, info, st)
                        outs.append((Z, info, st))
                        if Yuse is Y:
                            states[mode][which].clear(); states[mode][which].update(st)
                    for Z, info, st in outs[1:]:
                        assert np.array_equal(outs[0][0], Z), (inst.name, lam, t, mode)
                        assert set(info) == set(outs[0][1])
                        for k in info:
                            assert np.array_equal(np.asarray(info[k]), np.asarray(outs[0][1][k]), equal_nan=True)
                        assert set(st) == set(outs[0][2])
                        for k in st:
                            assert np.array_equal(st[k], outs[0][2][k])
                        n_cmp += 1
            # advance the register with a coin-flip walk (so both a and abar patterns appear)
            la, lb = tl.live_mask(inst, t, X)
            fire = (la | lb) & (rng0.random(S) < 0.5)
            X = X.copy(); X[np.ix_(np.flatnonzero(fire), inst.active[t])] ^= 1
        print(f"{inst.name} lam={lam}: identical Z/info/state for ref vs random-theta vs poisoned inst; meta keys read by Dem+st_decode: {sorted(set(tm.read))}")
print("comparisons passed:", n_cmp)

# ---- run_chain level: replay recorded device output, change theta -> identical registers --------
inst = soft[1]
det = inst.with_theta(tl.train_deterministic(inst, seed=0)["theta"])
lam = 4.0
chan = tl.Channel(det, store, lam); dem = tl.Dem(det, store, lam)
orig = tl.noisy_step
for arm in ("st_pin", "st_ml", "st_em", "st_emq", "st_emmap", "st_bma", "st_bmaq", "st_bms", "st_hbma"):
    rec = []
    def recorder(i, c, t, X, rng):
        Y = orig(i, c, t, X, rng); rec.append(Y.copy()); return Y
    tl.noisy_step = recorder
    o1, t1 = tl.run_chain(det, chan, arm, 64, np.random.default_rng(5), dem=dem, record=True)
    res = []
    for variant in ("ref", "rand"):
        it = iter(rec)
        def replay(i, c, t, X, rng):
            return next(it).copy()
        tl.noisy_step = replay
        ii = det if variant == "ref" else det.with_theta(np.random.default_rng(3).uniform(-5, 5, det.T))
        o, tr = tl.run_chain(ii, chan, arm, 64, np.random.default_rng(99), dem=dem, record=True)
        res.append(np.array(tr["snaps"]))
    tl.noisy_step = orig
    same = np.array_equal(res[0], res[1])
    print(f"run_chain replay {arm}: register trajectory identical under random theta: {same}")
    assert same
print("ALL THETA-BLINDNESS TESTS PASSED")
