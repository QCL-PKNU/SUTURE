"""(2, continued) can measured-level endpoints be earned by a decoder that never saw the device,
or by a classically prepared optimum?  Quantify echo contamination of hit_opt_seen / hit_opt_innov."""
from common import *
soft, _ = tl.load_soft()
store = tl.ChannelStore(STORE_SOFT)
NS = 24
for inst0 in (soft[0], soft[1]):
    det = inst0.with_theta(tl.train_deterministic(inst0, seed=0)["theta"])
    path = tl.ideal_path(det)
    for lam in (1.0, 4.0):
        chan = tl.Channel(det, store, lam); dem = tl.Dem(det, store, lam)
        print(f"\n{det.name} det chain, lam={lam}, S=64, {NS} seeds: mean[hit_opt_seen] / mean[hit_opt_innov] / median on_path_final")
        for arm in ("st_bma", "st_hold", "coin", "twin_dev", "junk_st_bma", "junk_suture_c", "junk_suture_g", "suture_g", "purify"):
            hs, hi, op = [], [], []
            for s in range(NS):
                out, tr = tl.run_chain(det, chan, arm, 64, np.random.default_rng([s, 17]), dem=dem, path=path)
                hs.append(out["hit_opt_seen"]); hi.append(out["hit_opt_innov"]); op.append(out["on_path_final"])
            print(f"   {arm:14s} seen={np.mean(hs):.2f} innov={np.mean(hi):.2f} on_path={np.median(op):.2f}")

# classically prepared optimum as the seed, device never asked to fire (theta = 0 everywhere), decoder = hold
inst0 = soft[1]
tr0 = tl.train_deterministic(inst0, seed=0)
det = inst0.with_theta(tr0["theta"])
opt_bits = tl.ideal_path(det)[-1]
assert det.cost(opt_bits[None, :])[0] == 0
planted = tl.Instance("planted", "soft", inst0.n, inst0.C, opt_bits, inst0.vecs, np.zeros(inst0.T), dict(inst0.meta))
for lam in (1.0, 4.0, 8.0):
    chan = tl.Channel(planted, store, lam)
    hs, hi = [], []
    for s in range(NS):
        out, tr = tl.run_chain(planted, chan, "st_hold", 64, np.random.default_rng([s, 5]))
        hs.append(out["hit_opt_seen"]); hi.append(out["hit_opt_innov"])
    print(f"planted optimum seed, theta=0, st_hold (no decoding, no trained firing), lam={lam}: "
          f"hit_opt_seen={np.mean(hs):.2f} hit_opt_innov={np.mean(hi):.2f}")
