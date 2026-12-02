"""(3e) chanbuild.build_channel + Instance.hdi/active conventions for |A| = 6 and 8 against the channels
PUBLISHED in SUTURE's hard_ladder_bundle.pkl (codes little-endian over active_sets[t])."""
from common import *
import time
hard, _ = tl.load_hard()
inst = hard[0]
bc = inst.meta["bundle_channels"]
done = {}
t0 = time.time()
for t in range(inst.T):
    m = len(inst.active[t])
    assert list(inst.active[t]) == list(inst.meta["bundle_active"][t]), "active set order differs from the bundle"
    if done.get(m, 0) >= 2:
        continue
    lam = 1.0
    keys = [k for k in bc[lam] if k[0] == t]
    live = [bytes(int(b) for b in inst.pat_a[t]), bytes(int(1 - b) for b in inst.pat_a[t])]
    pick = [k for k in keys if k[1] in live][:1] + [k for k in keys if k[1] not in live][:1]
    for (tt, rb) in pick:
        codes, probs = bc[lam][(tt, rb)]
        dense = np.zeros(2 ** m); dense[np.asarray(codes)] = probs
        mine = cb.build_channel(inst.hdi[t], float(inst.theta[t]), [tuple(rb)], [lam])[lam][rb]
        # the restriction list of trajlib must contain every restriction the bundle has for this segment
        print(f"t={t} |A|={m} theta={inst.theta[t]:.4f} input={tuple(rb)} live={rb in live}: "
              f"max|chanbuild - published| = {np.abs(mine - dense).max():.2e}; TV = {0.5*np.abs(mine-dense).sum():.2e}; "
              f"argmax mine/published = {int(mine.argmax())}/{int(dense.argmax())}")
    R = {bytes(r) for r in tl.restrictions_for(inst, t)}
    B = {k[1] for k in keys}
    print(f"   restrictions_for: {len(R)} patterns, bundle has {len(B)}; bundle subset of trajlib: {B <= R}; trajlib subset of bundle: {R <= B}")
    done[m] = done.get(m, 0) + 1
print(f"({time.time()-t0:.0f}s)")
