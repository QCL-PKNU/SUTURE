"""Generic grid runner: instances x lam x seeds x arms -> CSV (+ per-segment traces, <out>.traces.pkl).

  python experiments/run_grid.py --family soft --chain det --out results/e2_soft_det
"""
import argparse, os, sys, time, zlib, pickle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from multiprocessing import Pool
import trajlib as tl

_G = {}


def prepare(args):
    """Load instances, apply the chain mode, return {name: Instance}."""
    if args.family == "soft":
        insts, _ = tl.load_soft()
    elif args.family == "fam":
        insts = tl.load_family()
    elif args.family == "hard":
        insts, _ = tl.load_hard()
    else:
        insts = tl.load_kv()
    if args.instances:
        keep = set(args.instances.split(","))
        insts = [i for i in insts if i.name in keep or any(i.name.startswith(k) for k in keep)]
    out = {}
    for inst in insts:
        if args.chain == "det":
            trained = tl.train_deterministic(inst, seed=args.train_seed)
            inst = inst.with_theta(trained["theta"])
            inst.meta["train"] = {k: v for k, v in trained.items() if k != "theta"}
        elif args.chain.startswith("cov"):
            # coverage chain (objective-independent) + exact DP training; "covmix<eps>" softens it
            inst = tl.coverage_chain(inst)
            trained = tl.train_dp(inst)
            th = trained["theta"]
            if args.chain.startswith("covmix"):
                eps = float(args.chain[6:])
                th = np.arcsin(np.sqrt(np.where(np.sin(th) ** 2 > 0.5, 1 - eps, eps)))
            inst = inst.with_theta(th)
            inst.meta["train"] = {k: v for k, v in trained.items() if k != "theta"}
            inst.meta["train"]["coverage"] = inst.meta.get("coverage")
        elif args.chain == "dp":
            trained = tl.train_dp(inst)
            inst = inst.with_theta(trained["theta"])
            inst.meta["train"] = {k: v for k, v in trained.items() if k != "theta"}
        elif args.chain.startswith("dpmix"):
            # exactly-trained path softened to sin^2 in {eps, 1-eps}
            eps = float(args.chain[5:])
            trained = tl.train_dp(inst)
            s2 = np.where(np.sin(trained["theta"]) ** 2 > 0.5, 1 - eps, eps)
            inst = inst.with_theta(np.arcsin(np.sqrt(s2)))
            inst.meta["train"] = {k: v for k, v in trained.items() if k != "theta"}
        elif args.chain.startswith("mix"):
            # deterministic path softened to sin^2 in {eps, 1-eps}: stochastic but far from 1/2
            eps = float(args.chain[3:])
            trained = tl.train_deterministic(inst, seed=args.train_seed)
            s2 = np.where(np.sin(trained["theta"]) ** 2 > 0.5, 1 - eps, eps)
            inst = inst.with_theta(np.arcsin(np.sqrt(s2)))
        out[inst.name] = inst
    return out


def init(args):
    _G["args"] = args
    _G["insts"] = prepare(args)
    _G["store"] = tl.ChannelStore(args.store)
    _G["cache"] = {}


def cell(job):
    name, lam, seed = job
    args = _G["args"]
    inst = _G["insts"][name]
    store = _G["store"]
    ck = (name, lam)
    if ck not in _G["cache"]:
        chan = tl.Channel(inst, store, lam)
        chan.ro_asym = args.ro_asym
        dems = {f: tl.Dem(inst, store, lam * f) for f in args.dem_factors}
        _G["cache"][ck] = (chan, dems)
    chan, dems = _G["cache"][ck]
    dems = dict(dems)
    if ("ref", name) not in _G["cache"]:
        det = tl.is_deterministic(inst)
        _G["cache"][("ref", name)] = (tl.ideal_path(inst) if det else None,
                                      tl.ideal_reference(inst, N=args.ref_shots))
    path, ref = _G["cache"][("ref", name)]
    rows, traces = [], {}
    for ncal in args.dem_cal:
        # model-free DEM from n_cal calibration shots per reference circuit (fresh per seed)
        crng = np.random.default_rng(zlib.crc32(f"cal|{name}|{lam}|{seed}|{ncal}".encode()))
        dems[("cal", ncal)] = tl.DemEmpirical(inst, store, lam, ncal, crng, args.ro_asym)
    for arm in args.arms:
        is_st = ("st_" in arm and arm.split("st_")[1] != "pin")
        variants = list(args.dem_factors) + ([("cal", n) for n in args.dem_cal] if is_st else [])
        for f in (variants if is_st else [1.0]):
            for S in args.shots:
                tag = arm if f == 1.0 else (f"{arm}@cal{f[1]}" if isinstance(f, tuple) else f"{arm}@dem{f:g}")
                rng = np.random.default_rng(zlib.crc32(f"{name}|{lam}|{seed}|{tag}|{S}|{args.salt}".encode()))
                out, tr = tl.run_chain(inst, chan, arm, S, rng, dem=dems[f], path=path,
                                       resample=args.resample)
                if out["survived"]:
                    out["mtv_final"] = tl.marginal_tv(inst, tr["marg"][-1], ref["marg"][-1])
                else:
                    out["mtv_final"] = np.nan
                rows.append(dict(instance=name, family=inst.family, n=inst.n, lam=lam, seed=seed,
                                 arm=tag, shots=S, T=inst.T,
                                 ideal_cost=float(ref["cost_mean"][-1]),
                                 ideal_opt=float(ref["opt_frac"][-1]), **out))
                traces[(name, lam, seed, tag, S)] = dict(
                    on_path=tr["on_path"].astype(np.float32), reg_cost=tr["reg_cost"].astype(np.float32),
                    f_seg=tr["f_seg"].astype(np.float32), pis=tr["pis"].astype(np.float32),
                    marg_final=tr["marg"][-1].copy(), ideal_marg=ref["marg"][-1].astype(np.float32),
                    marg=tr["marg"] if args.save_marg else None)
    return rows, traces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="soft")
    ap.add_argument("--chain", default="paper", help="paper | det | dp | dpmix<eps> | cov | covmix<eps> | mix<eps>")
    ap.add_argument("--instances", default="")
    ap.add_argument("--lams", default="0.5,1,2,4,8,16")
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--shots", default="64")
    ap.add_argument("--arms", default="purify,suture_c,suture_g,st_pin,st_ml,st_em,st_emq,junk_st_emq,twin")
    ap.add_argument("--dem-factors", default="1")
    ap.add_argument("--resample", default="multinomial")
    ap.add_argument("--store", default="results/channels.pkl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--build-workers", type=int, default=10)
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--ref-shots", type=int, default=20000)
    ap.add_argument("--salt", default="")
    ap.add_argument("--save-marg", action="store_true")
    ap.add_argument("--ro-asym", type=float, default=0.0)
    ap.add_argument("--dem-cal", default="", help="comma list of calibration shot counts for a model-free DEM")
    args = ap.parse_args()
    args.lams = [float(x) for x in args.lams.split(",")]
    args.shots = [int(x) for x in args.shots.split(",")]
    args.arms = args.arms.split(",")
    args.dem_factors = [float(x) for x in args.dem_factors.split(",")]
    args.dem_cal = [int(x) for x in args.dem_cal.split(",")] if args.dem_cal else []

    insts = prepare(args)
    store = tl.ChannelStore(args.store)
    dem_lams = sorted({l * f for l in args.lams for f in args.dem_factors})
    reqs = []
    for inst in insts.values():
        reqs += tl.channel_requests(inst, args.lams, with_dem=False)
        reqs += tl.dem_requests(inst, dem_lams)
        tr = inst.meta.get("train")
        print(f"{inst.name}: n={inst.n} T={inst.T} deterministic={tl.is_deterministic(inst)}"
              + (f" train={tr}" if tr else ""), flush=True)
    t0 = time.time()
    nb = store.ensure(reqs, workers=args.build_workers)
    print(f"channels: built {nb} tables in {time.time()-t0:.0f}s", flush=True)

    jobs = [(nm, lam, s) for nm in insts for lam in args.lams
            for s in range(args.seed0, args.seed0 + args.seeds)]
    # big instances first so the pool balances
    jobs.sort(key=lambda j: -insts[j[0]].n * insts[j[0]].T)
    rows, traces = [], {}
    t0 = time.time()
    with Pool(args.workers, initializer=init, initargs=(args,)) as pool:
        for i, (r, tr) in enumerate(pool.imap_unordered(cell, jobs, chunksize=1)):
            rows += r; traces.update(tr)
            if (i + 1) % 100 == 0:
                print(f"[{time.time()-t0:5.0f}s] {i+1}/{len(jobs)}", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out + ".csv", index=False)
    with open(args.out + ".traces.pkl", "wb") as fh:
        pickle.dump(traces, fh, protocol=4)
    print(f"wrote {args.out}.csv ({len(df)} rows) in {time.time()-t0:.0f}s")
    cols = dict(surv=("survived", "mean"), on_path=("on_path_final", "median"),
                opt=("reg_opt_frac", "median"), cost=("reg_cost", "mean"),
                meas_opt=("hit_opt_seen", "mean"), fmin=("f_min", "median"))
    cols = {k: v for k, v in cols.items() if v[0] in df.columns}
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 2000)
    print(df.groupby(["n", "lam", "arm"]).agg(**cols).round(3).unstack("arm").to_string())


if __name__ == "__main__":
    main()
