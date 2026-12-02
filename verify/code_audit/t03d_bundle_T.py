"""(3d) device tables used by noisy_step vs the T-matrices shipped in SUTURE's scale_bundle (paper angles),
and: on deterministic chains the decoder's DEM table IS the device table (perfectly specified model)."""
from common import *
soft, lams = tl.load_soft()
store = tl.ChannelStore(STORE_SOFT)
worst = 0.0; n = 0
for inst in soft[:6]:
    for lam in (0.5, 1.0, 4.0, 16.0):
        chan = tl.Channel(inst, store, lam)
        Tb = inst.meta["bundle_T"][lam]
        for t, (u, cf, ct) in enumerate(inst.meta["chain"]):
            A = list(inst.active[t]); i_from, i_to = 3 * u + cf, 3 * u + ct
            for b_in in range(4):
                xf, xt = (b_in >> 1) & 1, b_in & 1
                x = {i_from: xf, i_to: xt}
                code = sum(x[int(j)] << k for k, j in enumerate(A))
                p = chan.tables[t][code]
                Tm = np.zeros(4)
                for c in range(4):
                    y = {int(A[k]): (c >> k) & 1 for k in range(2)}
                    Tm[(y[i_from] << 1) | y[i_to]] += p[c]
                worst = max(worst, np.abs(Tm - Tb[t][b_in]).max()); n += 1
print(f"max |trajlib device table - bundle T| over {n} (instance, lam, segment, input) cells: {worst:.2e}")
inst0 = soft[1]
det = inst0.with_theta(tl.train_deterministic(inst0, seed=0)["theta"])
for lam in (1.0, 8.0):
    chan = tl.Channel(det, store, lam); dem = tl.Dem(det, store, lam)
    d = 0.0
    for t in range(det.T):
        for code in (det.code_a[t], det.code_b[t]):
            ref = dem.stay[t][code] if np.sin(det.theta[t]) ** 2 < 0.5 else dem.fire[t][code]
            d = max(d, np.abs(cb.apply_readout(chan.tables[t][code], 2, chan.p_ro) - ref).max())
    print(f"det chain lam={lam}: max |device table (+readout) - the DEM table of the true class| = {d:.1e}  (0 => decoder model exact)")
live_fire = live_stay = nonlive = 0
x = det.seed_bits.copy()[None, :]
path = tl.ideal_path(det)
for t in range(det.T):
    la, lb = tl.live_mask(det, t, x)
    if (la | lb)[0]:
        if np.sin(det.theta[t]) ** 2 > 0.5: live_fire += 1
        else: live_stay += 1
    else: nonlive += 1
    x = path[t][None, :]
print(f"{det.name} deterministic path: live&fire={live_fire} live&stay={live_stay} non-live={nonlive} of T={det.T}; "
      f"last firing segment index = {max(t for t in range(det.T) if np.sin(det.theta[t])**2 > 0.5)}")
