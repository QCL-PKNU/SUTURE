from common import *
hard, _ = tl.load_hard()
for inst in hard:
    v = inst.meta["v"]; col = np.asarray(inst.meta["x_star"]); edges = inst.meta["edges"]
    x = np.zeros(inst.n, dtype=np.int8)
    for u in range(v): x[3 * u + int(col[u])] = 1
    for i, (a, w) in enumerate(edges):
        for c in range(3): x[3 * v + 3 * i + c] = 1 - x[3 * a + c] - x[3 * w + c]
    live_frac = np.mean([(tl.live_mask(inst, t, inst.seed_bits[None, :])[0] | tl.live_mask(inst, t, inst.seed_bits[None, :])[1])[0] for t in range(inst.T)])
    print(inst.name, "n", inst.n, "T", inst.T, "|A| sizes", sorted({len(A) for A in inst.active}),
          "x_star feasible:", bool(inst.feasible(x[None, :])[0]), "cost(x_star) == e_star:", abs(inst.cost(x[None, :])[0] - inst.meta["best_cost"]) < 1e-9,
          "| share of segments live at the seed: %.2f" % live_frac)
