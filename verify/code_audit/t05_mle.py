"""(5) mle_pi vs dense grid search + boundary cases."""
from common import *
rng = np.random.default_rng(1)
def ll(pi, l0, l1):
    return np.log(np.maximum((1 - pi) * l0 + pi * l1, 1e-300)).sum()
def grid_mle(l0, l1):
    g = np.linspace(0, 1, 20001)
    L = np.log(np.maximum((1 - g)[None, :] * l0[:, None] + g[None, :] * l1[:, None], 1e-300)).sum(axis=0)
    j = int(L.argmax())
    lo, hi = g[max(j - 1, 0)], g[min(j + 1, len(g) - 1)]
    g2 = np.linspace(lo, hi, 20001)
    L2 = np.log(np.maximum((1 - g2)[None, :] * l0[:, None] + g2[None, :] * l1[:, None], 1e-300)).sum(axis=0)
    k = int(L2.argmax())
    return g2[k], L2[k]
worst_pi, worst_ll, n = 0.0, 0.0, 0
cases = {"interior": 0, "at0": 0, "at1": 0}
for trial in range(600):
    nn = int(rng.choice([1, 2, 3, 5, 16, 64, 256]))
    kind = trial % 6
    if kind == 0:   # generic
        l0, l1 = rng.random(nn), rng.random(nn)
    elif kind == 1:  # realistic: two-table mixture samples with true pi
        pi = rng.choice([0.0, 0.02, 0.1, 0.5, 0.9, 1.0]); m = 4
        s = rng.dirichlet(np.ones(m) * 0.3); f = rng.dirichlet(np.ones(m) * 0.3)
        y = rng.choice(m, size=nn, p=(1 - pi) * s + pi * f)
        l0, l1 = s[y], f[y]
    elif kind == 2:  # extreme dynamic range
        l0, l1 = 10.0 ** rng.uniform(-12, 0, nn), 10.0 ** rng.uniform(-12, 0, nn)
    elif kind == 3:  # l1 >= l0 everywhere -> 1
        l0 = rng.random(nn); l1 = l0 + rng.random(nn) * 0.5
    elif kind == 4:  # l1 <= l0 everywhere -> 0
        l1 = rng.random(nn); l0 = l1 + rng.random(nn) * 0.5
    else:            # exact zeros clamped as in st_decode
        l0, l1 = rng.random(nn), rng.random(nn)
        l0[rng.random(nn) < 0.3] = 1e-300; l1[rng.random(nn) < 0.3] = 1e-300
    p = tl.mle_pi(l0, l1)
    gp, gl = grid_mle(l0, l1)
    dll = gl - ll(p, l0, l1)                # >0 would mean the grid found a better point
    worst_ll = max(worst_ll, dll); n += 1
    if dll > 1e-7:
        print("  MISMATCH", kind, nn, p, gp, dll)
    # compare pi only when the likelihood is not flat around the optimum
    if abs(ll(gp, l0, l1) - ll(p, l0, l1)) < 1e-12 and abs(gp - p) > 1e-4:
        pass
    else:
        worst_pi = max(worst_pi, abs(gp - p))
    cases["at0" if p == 0.0 else "at1" if p == 1.0 else "interior"] += 1
    if kind == 3: assert p == 1.0
    if kind == 4: assert p == 0.0
print(f"{n} random cases: max (grid loglik - mle_pi loglik) = {worst_ll:.2e}; max |pi_grid - pi_mle| (non-flat) = {worst_pi:.2e}; outcomes {cases}")
# boundary / degenerate cases
print("flat likelihood (l0 == l1):", tl.mle_pi(np.full(10, 0.3), np.full(10, 0.3)), " <- tie resolved to pi=0 ('stay')")
print("single shot l1>l0:", tl.mle_pi(np.array([0.2]), np.array([0.7])), " single shot l1<l0:", tl.mle_pi(np.array([0.7]), np.array([0.2])))
print("two opposite certain shots:", tl.mle_pi(np.array([1.0, 1e-300]), np.array([1e-300, 1.0])))
print("empty input:", tl.mle_pi(np.array([]), np.array([])))
print("both zero in one shot (raw zeros):", tl.mle_pi(np.array([0.0, 0.5]), np.array([0.0, 0.2])))
x = tl.mle_pi(np.array([0.5, 0.0]), np.array([0.0, 0.5])); print("raw zeros, opposite:", x)
# symmetric-swap property: mle(l1, l0) = 1 - mle(l0, l1)
d = 0.0
for _ in range(200):
    l0, l1 = rng.random(20), rng.random(20)
    d = max(d, abs(tl.mle_pi(l0, l1) + tl.mle_pi(l1, l0) - 1))
print("max |mle(l0,l1) + mle(l1,l0) - 1| =", d)
