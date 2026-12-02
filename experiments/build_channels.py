"""Build (or extend) a channel store for a family/chain mode.  Safe to re-run (resumes)."""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import trajlib as tl
import run_grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--chain", default="paper")
    ap.add_argument("--instances", default="")
    ap.add_argument("--lams", required=True)
    ap.add_argument("--dem-lams", default="")
    ap.add_argument("--store", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--max-m", type=int, default=99)
    a = ap.parse_args()
    lams = [float(x) for x in a.lams.split(",")]
    dem_lams = [float(x) for x in a.dem_lams.split(",")] if a.dem_lams else lams
    insts = run_grid.prepare(a)
    store = tl.ChannelStore(a.store)
    reqs = []
    for inst in insts.values():
        ms = sorted({len(A) for A in inst.active})
        if max(ms) > a.max_m:
            print(f"skip {inst.name} (active sizes {ms})"); continue
        r1 = tl.channel_requests(inst, lams, with_dem=False)
        r2 = tl.dem_requests(inst, dem_lams)
        reqs += r1 + r2
        print(f"{inst.name}: n={inst.n} T={inst.T} active={ms} thetas={len({round(float(t),10) for t in inst.theta})} "
              f"train={inst.meta.get('train')}", flush=True)
    t0 = time.time()
    nb = store.ensure(reqs, workers=a.workers, threads=a.threads)
    print(f"built {nb} tables in {time.time()-t0:.0f}s -> {a.store} ({os.path.getsize(a.store)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
