"""(8) do the stored CSV rows come out of the audited code?  Re-run a few cells with the grid's seed rule."""
from common import *
import zlib, pandas as pd
soft, _ = tl.load_soft()
store = tl.ChannelStore(STORE_SOFT)
by = {i.name: i for i in soft}
checks = [("results/e7_soft_det_confirm_keep.csv", "keep"), ("results/e7_soft_det_confirm_multi.csv", "multinomial")]
for f, resample in checks:
    df = pd.read_csv(os.path.join(ROOT, f))
    nok = ntot = 0
    for name in ("gcp_v8", "gcp_p12_s1"):
        inst = by[name].with_theta(tl.train_deterministic(by[name], seed=0)["theta"])
        path = tl.ideal_path(inst)
        for lam in (2.0, 8.0):
            chan = tl.Channel(inst, store, lam); dem = tl.Dem(inst, store, lam)
            for seed in (500, 507):
                for arm in sorted(df.arm.unique()):
                    S = 64
                    hit = None
                    for salt in ("",):
                        rng = np.random.default_rng(zlib.crc32(f"{name}|{lam}|{seed}|{arm}|{S}|{salt}".encode()))
                        out, tr = tl.run_chain(inst, chan, arm, S, rng, dem=dem, path=path, resample=resample)
                        row = df[(df.instance == name) & (df.lam == lam) & (df.seed == seed) & (df.arm == arm) & (df.shots == S)].iloc[0]
                        same = all(
                            (np.isnan(out[k]) and np.isnan(row[k])) or abs(float(out[k]) - float(row[k])) < 1e-9
                            for k in ("on_path_final", "on_path_mean", "n_feasible_meas", "f_min", "reg_cost", "reg_opt_frac")
                        ) and bool(out["hit_opt_seen"]) == bool(row["hit_opt_seen"]) and bool(out["hit_opt_innov"]) == bool(row["hit_opt_innov"])
                    ntot += 1; nok += int(same)
                    if not same:
                        print("   differs:", name, lam, seed, arm, {k: (out[k], row[k]) for k in ("on_path_final", "n_feasible_meas", "reg_cost")})
    print(f"{f}: {nok}/{ntot} re-run rows bit-identical to the stored CSV (salt='', resample={resample})")
    # seed collisions across the grid
    seeds = {}
    dup = 0
    for r in df[["instance", "lam", "seed", "arm", "shots"]].itertuples(index=False):
        s = zlib.crc32(f"{r.instance}|{r.lam}|{r.seed}|{r.arm}|{r.shots}|".encode())
        dup += s in seeds; seeds[s] = 1
    print(f"   crc32 seed collisions among {len(df)} rows: {dup}")
