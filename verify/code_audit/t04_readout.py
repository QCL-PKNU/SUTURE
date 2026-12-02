"""(4) apply_readout vs brute force (m=3 and others), incl. Monte-Carlo sampling of actual flips."""
from common import *
rng = np.random.default_rng(0)
def brute(p, m, pr):
    q = np.zeros(2 ** m)
    for x in range(2 ** m):
        xb = [(x >> i) & 1 for i in range(m)]            # little-endian: position i -> bit i
        for y in range(2 ** m):
            yb = [(y >> i) & 1 for i in range(m)]
            w = 1.0
            for i in range(m):
                w *= pr if xb[i] != yb[i] else (1 - pr)
            q[y] += p[x] * w
    return q
worst = 0.0
for m in (1, 2, 3, 4, 5):
    for pr in (0.0, 1e-3, 0.01, 0.16, 0.37, 0.5):
        for _ in range(50 if m == 3 else 10):
            p = rng.dirichlet(np.ones(2 ** m) * rng.choice([0.05, 1.0]))
            q = cb.apply_readout(p, m, pr)
            b = brute(p, m, pr)
            worst = max(worst, np.abs(q - b).max())
            assert abs(q.sum() - 1) < 1e-12
            assert q is not p
print("max |apply_readout - brute force| over m=1..5, 6 p_ro values (300 random p for m=3):", worst)
# delta inputs for m=3: full 8x8 response matrix
pr = 0.07
R = np.array([cb.apply_readout(np.eye(8)[x], 3, pr) for x in range(8)])
Rb = np.array([[pr ** bin(x ^ y).count("1") * (1 - pr) ** (3 - bin(x ^ y).count("1")) for y in range(8)] for x in range(8)])
print("m=3 response matrix max dev:", np.abs(R - Rb).max(), " p_ro=0.5 -> uniform:", np.allclose(cb.apply_readout(np.eye(8)[5], 3, 0.5), 1 / 8))
# Monte Carlo: the sampling-side readout in noisy_step is `Y ^ (rand < p_ro)` -- same model
p = rng.dirichlet(np.ones(8)); N = 2_000_000
x = rng.choice(8, size=N, p=p)
bits = ((x[:, None] >> np.arange(3)) & 1) ^ (rng.random((N, 3)) < pr)
h = np.bincount(bits @ (1 << np.arange(3)), minlength=8) / N
e = cb.apply_readout(p, 3, pr)
print("MC check m=3: max z =", (np.abs(h - e) / np.sqrt(e * (1 - e) / N)).max())
# side effects: p_ro<=0 returns a copy; input not modified
p0 = p.copy(); q = cb.apply_readout(p, 3, 0.0); q[0] = 9
print("p_ro=0 returns independent copy:", np.array_equal(p, p0), "| p_ro_of(16)=", cb.p_ro_of(16), "p_ro_of(80)=", cb.p_ro_of(80))
