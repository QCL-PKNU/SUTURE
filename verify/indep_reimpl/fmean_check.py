"""Exact expected feasible-measurement fraction for an ON-PATH register (analytic, from the
channel tables + readout model) vs the published f_mean of every arm that stays on-path or not."""
import os, sys, csv, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim
pb = sim.load_problem(); path = sim.ideal_states(pb); K = pb["K"]
seed = np.zeros(pb["n"], dtype=np.uint8); seed[np.arange(pb["v"]) * K] = 1
def exact_f(lam):
    dev, _, _ = sim.load_tables(lam); p = min(0.01 * lam, 0.5)
    spect = (1 - p) ** 3 + 2 * p * p * (1 - p)          # one-hot block read as SOME one-hot block
    fs = []
    for t, (u, cf, ct) in enumerate(pb["chain"]):
        x = seed if t == 0 else path[t - 1]
        blk = x[u * K:(u + 1) * K].astype(int)
        code = blk[cf] + 2 * blk[ct]
        tk = 1 if np.sin(pb["theta"][t]) ** 2 > 0.5 else 0
        tot = 0.0
        for o in range(4):
            b = blk.copy(); b[cf] = o & 1; b[ct] = o >> 1
            for fl in itertools.product((0, 1), repeat=3):
                y = b ^ np.array(fl)
                if y.sum() == 1:
                    tot += dev[tk][code][o] * np.prod([p if f else 1 - p for f in fl])
        fs.append(tot * spect ** (pb["v"] - 1))
    return float(np.mean(fs))
pub = {}
for fn in ("e2_soft_det_iter1.csv", "e2_soft_det_iter2.csv", "e2_soft_det_iter3.csv"):
    with open(os.path.join(sim.ROOT, "results", fn)) as fh:
        for r in csv.DictReader(fh):
            if r["instance"] == "gcp_p24_s0" and r["shots"] == "64" and r["arm"] != "twin":
                pub.setdefault((float(r["lam"]), r["arm"]), []).append(float(r["f_mean"]))
T, S = len(pb["chain"]), 64
for lam in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
    ex = exact_f(lam)
    hb = np.array(pub[(lam, "st_hbma")]); sc = np.array(pub[(lam, "suture_c")])
    allv = np.concatenate([np.array(v) for (l, a), v in pub.items() if l == lam])
    se = lambda n: np.sqrt(ex * (1 - ex) / (n * T * S))
    print(f"lam={lam:4g} exact on-path f={ex:.5f} | CSV st_hbma {hb.mean():.5f} (z={(hb.mean()-ex)/se(len(hb)):+.2f}) "
          f"| CSV suture_c {sc.mean():.5f} (z={(sc.mean()-ex)/se(len(sc)):+.2f}) | CSV all device arms n={len(allv)} {allv.mean():.5f} (z={(allv.mean()-ex)/se(len(allv)):+.2f})")
