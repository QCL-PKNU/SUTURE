"""Sensitivity of st_hbma to readings of the spec that a re-implementer could plausibly take."""
import os, sys, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim
pb = sim.load_problem(); path = sim.ideal_states(pb)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 800
def summ(tag, rs):
    op = np.array([r["on_path_final"] for r in rs])
    print(f"  {tag:46s} median={np.median(op):.3f} mean={op.mean():.4f} P(<1)={np.mean(op<1):.4f} P(<0.9)={np.mean(op<0.9):.4f} P(==0)={np.mean(op==0):.4f} "
          f"H2/chain={np.mean([r['n_h2'] for r in rs]):.3f} wrongH0H1={sum(r['n_wrong_det'] for r in rs)}", flush=True)
for lam in (2.0, 4.0):
    print("lam", lam)
    tabs = sim.load_tables(lam)
    base = 31_000_000 + int(lam) * 1_000_000
    summ("spec (grid 200, learned prior, readout in DEM)", [sim.run(pb, path, lam, "st_hbma", base + s, tabs=tabs) for s in range(N)])
    summ("H2 evidence on a 2000-point grid", [sim.run(pb, path, lam, "st_hbma", base + s, tabs=tabs, grid=2000) for s in range(N)])
    summ("flat 1/3 hypothesis prior (= st_bma)", [sim.run(pb, path, lam, "st_hbma", base + s, tabs=tabs, use_prior=False) for s in range(N)])
    # decoder tables WITHOUT readout on the active bits (violates the spec; shows how much it matters)
    dev, _, _ = tabs
    store = pickle.load(open(os.path.join(sim.ROOT, "results", "channels_soft.pkl"), "rb"))
    k0, k1 = ((0, 1), 0.0), ((0, 1), round(np.pi / 2, 10))
    stay = {c: np.asarray(store[k0][lam][bytes((c & 1, c >> 1))]) for c in (1, 2)}
    fire = {c: np.asarray(store[k1][lam][bytes((c & 1, c >> 1))]) for c in (1, 2)}
    summ("DEM tables without readout (off-spec)", [sim.run(pb, path, lam, "st_hbma", base + s, tabs=(dev, stay, fire)) for s in range(N)])
    # decoder DEM built at the wrong noise scale (lam/2 and 2*lam), device at lam
    for f in (0.5, 2.0):
        _, st2, fi2 = sim.load_tables(lam, lam_dec=lam * f)
        summ(f"DEM at {f:g} x lam", [sim.run(pb, path, lam, "st_hbma", base + s, tabs=(dev, st2, fi2)) for s in range(N)])
# suture_c: how fast does it leave the path?
for lam in (2.0, 4.0):
    tabs = sim.load_tables(lam)
    first0, om = [], []
    for s in range(48):
        r = sim.run(pb, path, lam, "suture_c", 77_000_000 + int(lam) * 1000 + s, tabs=tabs, trace=True)
        z = np.flatnonzero(r["trace"] == 0); first0.append(int(z[0]) if len(z) else 96); om.append(r["on_path_mean"])
    print(f"suture_c lam={lam:g}: first segment (0-based) with on-path fraction 0: median={np.median(first0):.0f} max={max(first0)}; mean on-path over the chain={np.mean(om):.4f}")
