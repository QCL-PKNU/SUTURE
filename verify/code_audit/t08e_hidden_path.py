"""(8) attribution spot-check: the decoder is given a chain whose 'trained' angles say path P, while the
DEVICE silently runs a different deterministic path Q.  A device-driven, theta-blind decoder must end on Q."""
from common import *
import pandas as pd
soft, _ = tl.load_soft()
store = tl.ChannelStore(STORE_SOFT)
inst0 = soft[4]                                    # gcp_p16_s0, 48 qubits
P = inst0.with_theta(tl.train_deterministic(inst0, seed=0)["theta"])
rng = np.random.default_rng(0)
thq = np.where(rng.random(P.T) < 0.3, np.pi / 2, 0.0)
Q = inst0.with_theta(thq)
pathP, pathQ = tl.ideal_path(P), tl.ideal_path(Q)
print("paths P and Q end in different states:", not np.array_equal(pathP[-1], pathQ[-1]))
for lam in (2.0, 8.0):
    chanQ = tl.Channel(Q, store, lam)              # the device follows Q
    demP = tl.Dem(P, store, lam)                   # everything the decoder is handed comes from P
    for arm in ("st_bma", "st_hbma", "st_em", "junk_st_hbma", "st_hold"):
        onP, onQ = [], []
        for s in range(12):
            out, tr = tl.run_chain(P, chanQ, arm, 64, np.random.default_rng([s, 4]), dem=demP, path=pathQ, resample="keep")
            onQ.append(out["on_path_final"]); onP.append(float((tr["final"] == pathP[-1][None, :]).all(axis=1).mean()))
        print(f"lam={lam} {arm:13s}: mean share on the DEVICE path Q = {np.mean(onQ):.3f}; on the instance's own (trained) path P = {np.mean(onP):.3f}")
# purify: how much of on_path=0 is death?
df = pd.read_csv(os.path.join(ROOT, "results/e7_soft_det_confirm_keep.csv"))
g = df[df.arm.isin(["purify", "suture_c", "suture_g", "st_ml"])].groupby(["arm", "n", "lam"]).agg(
    survived=("survived", "mean"), on_path_mean=("on_path_final", "mean")).round(3)
print(g.loc[(["purify"], [24, 72, 120]), :].unstack("lam").to_string())
