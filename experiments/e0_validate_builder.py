"""E0: my channel builder vs the T-matrices shipped in scale_bundle.pkl, and a first look
at the DEM reference channels (theta=0 / pi/2) and the mixture approximation."""
import sys, pickle, time
import numpy as np
sys.path.insert(0, "src")
from chanbuild import build_channel, gate_counts, apply_readout, live_patterns, code_of
np.set_printoptions(precision=4, suppress=True, linewidth=160)

b = pickle.load(open("third_party/SUTURE/suture/packs/scale_bundle.pkl", "rb"))
d = b["instances"][0]
lams = [0.5, 1.0, 4.0, 16.0]
R = [(0, 0), (0, 1), (1, 0), (1, 1)]
print("gate counts m=2:", gate_counts([0, 1]))
t0 = time.time()
maxdev = 0.0
for t in (0, 3):
    th = float(d["params"][t])
    ch = build_channel([0, 1], th, R, lams)
    for lam in lams:
        T = np.zeros((4, 4))
        for b_in in range(4):
            r = ((b_in >> 1) & 1, b_in & 1)          # (from, to) = (q0, q1)
            p = ch[lam][bytes(r)]
            for c in range(4):
                b_out = ((c & 1) << 1) | ((c >> 1) & 1)
                T[b_in, b_out] += p[c]
        dev = np.abs(T - d["channels"][lam]["T"][t]).max()
        maxdev = max(maxdev, dev)
print(f"max |T_mine - T_bundle| over 2 segs x {len(lams)} lams: {maxdev:.2e}  ({time.time()-t0:.1f}s)")

# DEM reference channels for the soft pair
a, abar = live_patterns([0, 1])
print("live patterns a, abar:", a, abar)
ref0 = build_channel([0, 1], 0.0, R, lams)
ref1 = build_channel([0, 1], np.pi / 2, R, lams)
for lam in lams:
    print(f"lam={lam}: input a={a}; codes: 0=(0,0) 1=(q0=1,q1=0) 2=(q0=0,q1=1) 3=(1,1)")
    print("   stay  P(y|theta=0)   :", ref0[lam][bytes(a)])
    print("   fire  P(y|theta=pi/2):", ref1[lam][bytes(a)])
# mixture validity at intermediate angles
print("\nmixture check: TV( T(theta) , (1-pi) N0 + pi N1 ) minimised over pi, input a")
for lam in (1.0, 4.0, 16.0):
    for th in (0.3, np.pi / 4, 1.2854):
        pt = build_channel([0, 1], th, [a], [lam])[lam][bytes(a)]
        n0, n1 = ref0[lam][bytes(a)], ref1[lam][bytes(a)]
        grid = np.linspace(0, 1, 2001)
        tv = np.array([0.5 * np.abs(pt - ((1 - g) * n0 + g * n1)).sum() for g in grid])
        print(f"   lam={lam:5.1f} theta={th:.3f} sin2={np.sin(th)**2:.3f} best pi={grid[tv.argmin()]:.3f} TV={tv.min():.2e}")
for m, hdi in ((4, [0, 1, 1, 0]), (6, [0, 1, 1, 0, 1, 0]), (8, [0, 1, 1, 0, 1, 0, 1, 0])):
    print(f"gate counts m={m}:", gate_counts(hdi))
