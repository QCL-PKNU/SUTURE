"""(6) hbma: the hypothesis-prior state uses data from segments <= t only."""
from common import *
import copy
soft, _ = tl.load_soft()
store = tl.ChannelStore(STORE_SOFT)
inst0 = soft[1]
det = inst0.with_theta(tl.train_deterministic(inst0, seed=0)["theta"])
S = 64
for lam in (2.0, 8.0):
    chan = tl.Channel(det, store, lam); dem = tl.Dem(det, store, lam)
    # one fixed sequence of (X_t, Y_t): follow the hbma chain itself
    rng = np.random.default_rng(42)
    X = np.tile(det.seed_bits, (S, 1)); seq = []; state = {}
    states_after, infos, Zs = [], [], []
    for t in range(det.T):
        Y = tl.noisy_step(det, chan, t, X, rng)
        before = copy.deepcopy(state)
        info = {}
        Z = tl.st_decode(det, dem, t, X, Y, np.random.default_rng(500 + t), "hbma", info, state)
        seq.append((X.copy(), Y.copy())); states_after.append(copy.deepcopy(state)); infos.append(info); Zs.append(Z.copy())
        # (a) independent recomputation of the update from segment-t data and the PREVIOUS counts only
        la, lb = tl.live_mask(det, t, X); live = la | lb
        if live.any():
            idx = np.flatnonzero(live)
            yc = det.codes(t, Y)[idx]; xc = det.codes(t, X)[idx]
            l0 = np.array([dem.stay[t][int(c)][int(y)] for c, y in zip(xc, yc)])
            l1 = np.array([dem.fire[t][int(c)][int(y)] for c, y in zip(xc, yc)])
            g = (np.arange(200) + 0.5) / 200
            LL = np.array([np.log((1 - gg) * l0 + gg * l1).sum() for gg in g])
            llc = np.log(np.mean(np.exp(LL - LL.max()))) + LL.max()
            cnt = before.get("hyp_counts", np.zeros(3))
            prior = (cnt + 1) / (cnt.sum() + 3)
            lw = np.array([np.log(l0).sum(), np.log(l1).sum(), llc]) + np.log(prior)
            pw = np.exp(lw - lw.max()); pw /= pw.sum()
            assert np.allclose(info["logev"], lw, rtol=1e-10, atol=1e-8), (t, info["logev"], lw)
            assert np.allclose(state["hyp_counts"], cnt + pw, atol=1e-10)
            assert info["hyp"] == int(np.argmax(lw))
        else:
            assert before.keys() == state.keys() and all(np.array_equal(before[k], state[k]) for k in state)
        X = Z[rng.integers(S, size=S)]
    # (b) causality: scramble all data AFTER segment k (X and Y) -> decisions and state up to k unchanged
    ok = True
    for k in (0, 5, 17, det.T - 2):
        state2 = {}
        rj = np.random.default_rng(9)
        for t in range(det.T):
            Xt, Yt = seq[t]
            if t > k:
                Yt = rj.integers(0, 2, size=Yt.shape, dtype=np.int8)
            info = {}
            Z = tl.st_decode(det, dem, t, Xt, Yt, np.random.default_rng(500 + t), "hbma", info, state2)
            if t <= k:
                ok &= np.array_equal(Z, Zs[t]) and np.allclose(state2["hyp_counts"], states_after[t]["hyp_counts"])
            if t == k:
                snap = state2["hyp_counts"].copy()
        # state after k does not depend on the future by construction; also check the state keys
        ok &= set(state2.keys()) == {"hyp_counts"}
    print(f"lam={lam}: update formula reproduced from (previous counts, segment-t data) at every segment; "
          f"causality under future scrambling: {ok}; final counts [H0,H1,H2] = {np.round(states_after[-1]['hyp_counts'], 2)}; "
          f"segments with ideal fire: {int((np.sin(det.theta)**2 > 0.5).sum())}/{det.T}")
    assert ok
# (c) state is per-chain: run_chain creates a fresh dict; two consecutive chains with the same rng seed are identical
chan = tl.Channel(det, store, 4.0); dem = tl.Dem(det, store, 4.0)
o1, t1 = tl.run_chain(det, chan, "st_hbma", S, np.random.default_rng(1), dem=dem)
o2, t2 = tl.run_chain(det, chan, "st_hbma", S, np.random.default_rng(1), dem=dem)
print("two identical-seed st_hbma chains give identical registers (no state carried across chains):", np.array_equal(t1["final"], t2["final"]))
# (d) what the carried prior looks like on junk input
st = {}
rng = np.random.default_rng(0); X = np.tile(det.seed_bits, (S, 1))
for t in range(det.T):
    Z = tl.st_decode(det, dem, t, X, rng.integers(0, 2, size=X.shape, dtype=np.int8), rng, "hbma", {}, st)
    X = Z
print("junk-fed hbma final counts [H0,H1,H2]:", np.round(st["hyp_counts"], 2))
# (e) non-hbma modes never touch the state dict
for mode in ("pin", "ml", "em", "emq", "emmap", "bma", "bmaq", "bms"):
    st = {}
    tl.st_decode(det, dem, 0, np.tile(det.seed_bits, (S, 1)), seq[0][1], np.random.default_rng(0), mode, {}, st)
    assert st == {}, mode
print("other modes leave the state dict empty: True")
