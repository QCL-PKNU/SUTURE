"""(2) junk arms: is the device output hidden from the decoder?  Are measured-level endpoints
computed from genuine device output only?"""
from common import *

soft, _ = tl.load_soft()
store = tl.ChannelStore(STORE_SOFT)
inst0 = soft[1]
det = inst0.with_theta(tl.train_deterministic(inst0, seed=0)["theta"])
path = tl.ideal_path(det)
lam = 2.0
chan = tl.Channel(det, store, lam); dem = tl.Dem(det, store, lam)
orig_noisy, orig_st, orig_hf = tl.noisy_step, tl.st_decode, tl.hf_decode
S = 64

def run(arm, seed, device_transform=None, inst=det, ch=chan, dm=dem, pth=path):
    genuine, fed, regs = [], [], []
    def noisy(i, c, t, X, rng):
        Y = orig_noisy(i, c, t, X, rng)            # same rng consumption in every variant
        if device_transform is not None:
            Y = device_transform(Y, X)
        genuine.append(Y.copy()); regs.append(X.copy()); return Y
    def st(i, d, t, X, Y, rng, mode, info=None, state=None):
        fed.append(Y.copy()); return orig_st(i, d, t, X, Y, rng, mode, info, state)
    def hf(i, a, Y, rng):
        fed.append(Y.copy()); return orig_hf(i, a, Y, rng)
    tl.noisy_step, tl.st_decode, tl.hf_decode = noisy, st, hf
    try:
        out, tr = tl.run_chain(inst, ch, arm, S, np.random.default_rng(seed), dem=dm, record=True, path=pth)
    finally:
        tl.noisy_step, tl.st_decode, tl.hf_decode = orig_noisy, orig_st, orig_hf
    return out, tr, genuine, fed, regs

def recompute(inst, genuine, regs):
    bc = inst.meta["best_cost"]
    nf, best, hit, innov = 0, np.inf, False, False
    for Y, X in zip(genuine, regs):
        A, b = inst.C[:, :-1], inst.C[:, -1]
        feas = np.array([np.array_equal(A @ y.astype(np.int64), b) for y in Y])
        nf += int(feas.sum())
        for y, x in zip(Y[feas], X[feas]):
            c = float(inst.cost(y[None, :])[0])
            best = min(best, c)
            if c <= bc + 1e-9:
                hit = True
                if not np.array_equal(y, x):
                    innov = True
    return nf, (best if np.isfinite(best) else np.nan), hit, innov

flip_dev = lambda Y, X: (1 - Y).astype(np.int8)
zero_dev = lambda Y, X: np.zeros_like(Y)
print("arm | decoder input == genuine Y (segments) | agreement(fed, genuine) | endpoints recomputed from genuine Y match | "
      "register trajectory unchanged when the DEVICE output is bit-flipped / zeroed")
for arm in ("st_ml", "st_bma", "st_hbma", "st_emq", "suture_c", "suture_g", "purify_last",
            "junk_st_ml", "junk_st_pin", "junk_st_em", "junk_st_emq", "junk_st_bma", "junk_st_bmaq", "junk_st_bms",
            "junk_st_hbma", "junk_suture_c", "junk_suture_g", "junk_purify_last"):
    out, tr, gen, fed, regs = run(arm, 11)
    same = [np.array_equal(g, f) for g, f in zip(gen, fed)]
    agree = np.mean([(g == f).mean() for g, f in zip(gen, fed)])
    nf, best, hit, innov = recompute(det, gen, regs)
    ep_ok = (nf == out["n_feasible_meas"] and hit == out["hit_opt_seen"] and innov == out["hit_opt_innov"]
             and (np.isnan(best) and np.isnan(out["best_seen"]) or best == out["best_seen"]))
    out2, tr2, gen2, fed2, regs2 = run(arm, 11, flip_dev)
    out3, tr3, gen3, fed3, regs3 = run(arm, 11, zero_dev)
    k = min(len(tr["snaps"]), len(tr2["snaps"]), len(tr3["snaps"]))
    unchanged_flip = len(tr["snaps"]) == len(tr2["snaps"]) and np.array_equal(np.array(tr["snaps"]), np.array(tr2["snaps"]))
    unchanged_zero = len(tr["snaps"]) == len(tr3["snaps"]) and np.array_equal(np.array(tr["snaps"]), np.array(tr3["snaps"]))
    print(f"{arm:18s} | {sum(same):3d}/{len(same):3d} | {agree:.3f} | {ep_ok} | flip:{unchanged_flip} zero:{unchanged_zero}"
          f" | surv={out['survived']} on_path_final={out.get('on_path_final'):.3f} hit={out['hit_opt_seen']} innov={out['hit_opt_innov']}"
          f" ; with zeroed device: hit={out3['hit_opt_seen']} n_feas={out3['n_feasible_meas']}")
    if arm.startswith("junk_"):
        assert sum(same) == 0 and abs(agree - 0.5) < 0.02 and unchanged_flip and unchanged_zero, arm
    else:
        assert all(same), arm
    assert ep_ok, arm

# twin: no device at all
out, tr, gen, fed, regs = run("twin", 3)
print("twin: device calls", len(gen), "decoder calls", len(fed), "hit_opt_seen", out["hit_opt_seen"], "best_seen", out["best_seen"],
      "n_feasible_meas", out["n_feasible_meas"])

# on-path metric is computed on the post-resampling register (snaps are X after the redraw)
for arm in ("st_bma", "purify", "suture_g", "junk_st_bma"):
    out, tr, gen, fed, regs = run(arm, 21)
    snaps = tr["snaps"]
    mine = np.array([(sn == path[t][None, :]).all(axis=1).mean() for t, sn in enumerate(snaps)])
    ok = np.allclose(mine, tr["on_path"][:len(snaps)])
    # the register fed to the device at segment t+1 must be exactly the snapshot scored at segment t
    ok2 = all(np.array_equal(regs[t + 1], snaps[t]) for t in range(len(snaps) - 1))
    print(f"{arm}: on_path recomputed from post-resampling snapshots matches: {ok}; scored register == next seed register: {ok2};"
          f" final==last snap: {np.array_equal(tr['final'], snaps[-1])}")
    assert ok and ok2
print("DONE")
