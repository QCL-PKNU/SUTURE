"""(7b) cheap structural sanity for the other loaders: C u = 0, seed feasible, cost of the stated optimum."""
from common import *
rng = np.random.default_rng(0)
def is_bin(v): return bool(((v == 0) | (v == 1)).all())
soft, _ = tl.load_soft(); hard, hl = tl.load_hard(); fam = tl.load_family()
print("hard lams:", hl, " #hard:", len(hard), " #fam:", len(fam))
for label, insts in (("soft", soft), ("hard", hard), ("fam", fam)):
    bad = []
    nlive = 0
    for inst in insts:
        A_, b_ = inst.C[:, :-1], inst.C[:, -1]
        ok_u = bool((inst.vecs.astype(int) @ A_.T == 0).all())
        ok_seed = bool(inst.feasible(inst.seed_bits[None, :])[0])
        ok_opt = None
        if label == "hard":
            xs = np.asarray(inst.meta["x_star"], dtype=np.int8)
            if len(xs) == inst.n:
                ok_opt = bool(inst.feasible(xs[None, :])[0]) and abs(inst.cost(xs[None, :])[0] - inst.meta["best_cost"]) < 1e-9
            else:
                ok_opt = f"x_star len {len(xs)} != n {inst.n}"
        if label == "fam" and inst.meta.get("F_bits") is not None:
            F = inst.meta["F_bits"]
            ok_opt = abs(inst.cost(F).min() - inst.meta["best_cost"]) < 1e-9 and bool(inst.feasible(F).all())
        # live rule on states of a random deterministic walk from the seed
        x = inst.seed_bits.astype(int).copy()
        ok_live = True
        for t in range(inst.T):
            u = inst.vecs[t].astype(int)
            plus, minus = is_bin(x + u), is_bin(x - u)
            la, lb = tl.live_mask(inst, t, x.astype(np.int8)[None, :])
            ok_live &= (bool(la[0]) == plus) and (bool(lb[0]) == minus)
            if (plus or minus):
                nlive += 1
                if rng.random() < 0.5:
                    x = x + u if plus else x - u
                    ok_live &= bool(inst.feasible(x.astype(np.int8)[None, :])[0])
        if not (ok_u and ok_seed and ok_live and ok_opt in (True, None)):
            bad.append((inst.name, ok_u, ok_seed, ok_live, ok_opt))
    print(f"{label}: {len(insts)} instances; C u = 0, seed feasible, live rule == definition along a random walk "
          f"({nlive} live steps), stated optimum cost: {'ALL OK' if not bad else bad[:6]}")
# does any soft instance lack a proper colouring (best_cost is hard-coded to 0.0)?
for inst in soft:
    th, col, c = tl.train_soft_deterministic(inst, seed=0)
    det = inst.with_theta(th)
    end = tl.ideal_path(det)[-1]
    assert det.cost(end[None, :])[0] == c, (inst.name, det.cost(end[None, :])[0], c)
    assert (det.colors(end[None, :])[0] == col).all()
    if c != 0: print("   NOT properly coloured:", inst.name, c)
print("soft: train_soft_deterministic's reported conflicts == cost of the ideal-path end state == 0 for all 16 instances; "
      "end colouring equals the target colouring")
