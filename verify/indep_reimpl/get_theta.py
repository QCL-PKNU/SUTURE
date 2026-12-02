"""The ONLY use of trajlib in this verification: one call to train_deterministic
for gcp_p24_s0 (default train seed 0, as experiments/run_grid.py uses).  The
angle vector is dumped to theta_gcp_p24_s0.npy; the simulator never imports trajlib."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import trajlib as tl

insts, lams = tl.load_soft()
inst = [i for i in insts if i.name == "gcp_p24_s0"][0]
out = tl.train_deterministic(inst, seed=0)          # the single permitted call
theta = np.asarray(out["theta"], dtype=float)
np.save(os.path.join(HERE, "theta_gcp_p24_s0.npy"), theta)
print("n", inst.n, "T", inst.T, "conflicts reported", out.get("conflicts"))
print("distinct theta", np.unique(np.round(theta, 10)), "n_fire", int((theta > 1).sum()))
