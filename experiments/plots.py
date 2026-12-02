"""Figures.  python experiments/plots.py <figure-name> [args]"""
import sys, os, pickle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
# fixed entity -> colour (validated categorical order: blue, orange, aqua, yellow, magenta)
STYLE = {
    "ours":     dict(color="#2a78d6", marker="o", label="DEM consensus (ours)"),
    "suture_g": dict(color="#eb6834", marker="^", label="SUTURE_G (paper)"),
    "suture_c": dict(color="#1baf7a", marker="v", label="SUTURE_C (paper)"),
    "purify":   dict(color="#eda100", marker="D", label="Purify (Rasengan)"),
    "st_em":    dict(color="#e87ba4", marker="s", label="DEM, batch MLE only"),
    "junk":     dict(color="#8a8984", marker="X", label="A0: junk-fed decoder"),
    "ideal":    dict(color="#52514e", marker=None, label="noise-free chain"),
}
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "grid.linestyle": "-", "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6.5,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "font.family": "DejaVu Sans",
})


def line(ax, x, y, key, **kw):
    st = STYLE[key]
    return ax.plot(x, y, color=st["color"], marker=st["marker"], markeredgecolor=SURF,
                   markeredgewidth=1.5, label=st["label"], **kw)[0]


def end_label(ax, x, y, text, dy=0.0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center",
                fontsize=8, color=INK2, clip_on=False)


def arm_map(ours):
    return {ours: "ours", "junk_" + ours: "junk", "suture_g": "suture_g", "suture_c": "suture_c",
            "purify": "purify", "st_em": "st_em"}


def fig_diagnosis():
    import trajlib as tl
    e1 = pd.read_csv("results/e1_baseline_soft.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax = axes[0]
    insts, _ = tl.load_soft()
    E = {i.n: len(i.meta["edges"]) for i in insts}
    d = e1[e1.lam == 1.0]
    g = d.groupby(["n", "arm"]).reg_cost.mean().unstack("arm")
    ideal = d.groupby("n").ideal_cost.mean()
    ns = list(g.index)
    ax.plot(ns, [ideal[n] / E[n] for n in ns], color=STYLE["ideal"]["color"], lw=2, label="noise-free chain (exact)")
    for arm in ("purify", "suture_c", "suture_g"):
        line(ax, ns, [g.loc[n, arm] / E[n] for n in ns], arm)
    ax.axhline(1 / 3, color=GRID, lw=1)
    ax.text(ns[-1], 0.375, "grey line: uniformly random colouring (1/3)", fontsize=8, color=INK2, ha="right")
    ax.set_ylim(0, 0.42); ax.set_xticks(ns)
    ax.set_xlabel("problem size (qubits)"); ax.set_ylabel("conflicting edges / all edges, final register")
    ax.set_title("a  Soft-edge ladder, shipped angles, noise scale 1")
    ax.legend(loc="lower left", fontsize=8)
    ax = axes[1]
    pub = pd.read_csv("third_party/SUTURE/suture/results/bench10_kv.csv")
    xs, yr, y0 = [], [], []
    for inst in tl.load_kv():
        Fc = inst.meta["F_costs"]; best = inst.meta["best_cost"]
        p = pub[pub.instance == inst.name]
        rep = p[(p.lam == 2.0) & (p.arm == "repair")].ARG.median()
        l0 = p[(p.lam == 0.0) & (p.arm == "purify")].ARG.median()
        xs.append(abs(Fc.mean() - best) / best); yr.append(rep); y0.append(l0)
    lim = max(max(xs), max(yr), max(y0)) * 1.08
    ax.plot([0, lim], [0, lim], color=GRID, lw=1)
    ax.scatter(xs, y0, s=46, color=STYLE["ideal"]["color"], marker="s", edgecolor=SURF, linewidth=1.5,
               label="published chain at noise 0 (noise-free)", zorder=3)
    ax.scatter(xs, yr, s=52, color=STYLE["suture_c"]["color"], marker="v", edgecolor=SURF, linewidth=1.5,
               label="published SUTURE_C at noise scale 2", zorder=4)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("ARG of the uniform distribution over the feasible set")
    ax.set_ylabel("ARG of the final register")
    ax.set_title("b  KV suite: repair lands on the uniform cost")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig("figs/fig1_diagnosis.png", dpi=170)
    print("wrote figs/fig1_diagnosis.png")


def fig_soft_det(prefix_main, ours, prefix_base=None):
    """On-trajectory fraction and measured optimum vs size; baselines may come from another run."""
    df = pd.read_csv(prefix_main + ".csv")
    if prefix_base:
        b = pd.read_csv(prefix_base + ".csv")
        df = pd.concat([df, b[~b.arm.isin(set(df.arm))]], ignore_index=True)
    amap = arm_map(ours)
    lams = [1.0, 4.0, 8.0]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2), sharex=True, sharey="row")
    order = ["purify", "suture_c", "suture_g", "st_em", "junk_" + ours, ours]
    for j, lam in enumerate(lams):
        d = df[df.lam == lam]
        for i, (metric, how, ylab) in enumerate((("on_path_final", "mean", "register on the noise-free path\n(mean over runs)"),
                                                 ("hit_opt_seen", "mean", "runs that MEASURE a proper colouring\n(raw device output only)"))):
            ax = axes[i, j]
            g = d.groupby(["n", "arm"])[metric].agg(how).unstack("arm")
            if metric == "on_path_final":
                q1 = d.groupby(["n", "arm"])[metric].quantile(0.25).unstack("arm")
                q3 = d.groupby(["n", "arm"])[metric].quantile(0.75).unstack("arm")
            ns = list(g.index)
            for arm in order:
                if arm not in g.columns or (metric == "hit_opt_seen" and arm.startswith("junk")):
                    continue
                key = amap[arm]
                line(ax, ns, g[arm].values, key, zorder=5 if key == "ours" else 3)
            ax.set_ylim(-0.04, 1.04); ax.set_xticks(ns)
            if i == 0:
                ax.set_title(f"noise scale {lam:g}")
            if j == 0:
                ax.set_ylabel(ylab)
            if i == 1:
                ax.set_xlabel("problem size (qubits)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig("figs/fig2_soft_trained.png", dpi=170)
    print("wrote figs/fig2_soft_trained.png")


def fig_trace(prefix_main, ours, prefix_base, n=120, lams=(2.0, 4.0)):
    fig, axes = plt.subplots(1, len(lams), figsize=(10.5, 3.8), sharey=True)
    amap = arm_map(ours)
    order = ["purify", "suture_c", "suture_g", "st_em", "junk_" + ours, ours]
    acc = {}
    same = prefix_base == prefix_main
    for prefix in ((prefix_main,) if same else (prefix_base, prefix_main)):
        df = pd.read_csv(prefix + ".csv")
        names = set(df[df.n == n].instance)
        tr = pickle.load(open(prefix + ".traces.pkl", "rb"))
        for (name, lam, seed, arm, S), d in tr.items():
            if name in names and lam in lams and arm in order:
                if (not same) and prefix == prefix_base and arm in (ours, "junk_" + ours, "st_em"):
                    continue
                acc.setdefault((lam, arm), []).append(np.nan_to_num(d["on_path"], nan=0.0))
    for ax, lam in zip(axes, lams):
        for arm in order:
            if (lam, arm) not in acc:
                continue
            y = np.mean(acc[(lam, arm)], axis=0)
            st = STYLE[amap[arm]]
            ax.plot(np.arange(1, len(y) + 1), y, color=st["color"], label=st["label"], lw=2,
                    zorder=5 if amap[arm] == "ours" else 3)
        ax.set_title(f"{n} qubits, noise scale {lam:g}")
        ax.set_xlabel("segment"); ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("share of register on the noise-free path\n(mean over 36 runs)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig("figs/fig3_trace.png", dpi=170)
    print("wrote figs/fig3_trace.png")


def fig_attribution(ours="st_hbma"):
    """(a) hidden-angle dose-response; (b) stochastic chains: drift of the register cost."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax = axes[0]
    df = pd.read_pickle("results/dose_response.pkl")
    df["bin"] = (df.sin2 * 20).round() / 20
    ax.plot([0, 1], [0, 1], color=GRID, lw=1)
    for lam, alpha in ((1.0, 1.0), (8.0, 0.55)):
        for arm, key in (("st_em", "ours"), ("junk_st_em", "junk")):
            g = df[(df.lam == lam) & (df.arm == arm)].groupby("bin").pi_hat.mean()
            st = STYLE[key]
            ax.plot(g.index, g.values, color=st["color"], marker=st["marker"], markeredgecolor=SURF,
                    markeredgewidth=1.5, alpha=alpha, lw=2,
                    label=f"{'device data' if key == 'ours' else 'junk-fed (A0)'}, noise scale {lam:g}")
    ax.set_xlabel(r"hidden firing probability $\sin^2\theta_t$ of the transition")
    ax.set_ylabel("decoder's batch estimate (mean)")
    ax.set_title(r"a  The decoder never reads $\theta_t$, yet recovers it")
    ax.legend(fontsize=8, loc="upper left"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax = axes[1]
    d = pd.read_csv("results/e3_soft_mix0.1.csv")
    d2 = pd.read_csv("results/e3_soft_mix0.1_iter3.csv")
    d = pd.concat([d[~d.arm.isin(set(d2.arm))], d2], ignore_index=True)
    d = d[d.n == 120].assign(rel=lambda x: (x.reg_cost - x.ideal_cost) / x.ideal_cost)
    amap = arm_map(ours)
    g = d.groupby(["lam", "arm"]).rel.mean().unstack("arm")
    ax.axhline(0, color=STYLE["ideal"]["color"], lw=1.5)
    for arm in ("purify", "suture_c", "suture_g", "st_em", "junk_" + ours, ours):
        if arm in g.columns:
            y = g[arm].dropna()
            line(ax, y.index, y.values, amap[arm], zorder=5 if amap[arm] == "ours" else 3)
    ax.set_xscale("log", base=2); ax.set_xticks([0.5, 1, 2, 4, 8]); ax.set_xticklabels(["0.5", "1", "2", "4", "8"])
    ax.set_xlabel("noise scale"); ax.set_ylabel("(register cost - noise-free cost) / noise-free cost")
    ax.set_title(r"b  Stochastic chain ($\sin^2\theta_t \in \{0.1, 0.9\}$), 120 qubits")
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout(); fig.savefig("figs/fig4_attribution.png", dpi=170); print("wrote figs/fig4_attribution.png")


def fig_families(prefix="results/e6_fam_s1024_keep", ours="st_hbmas", S=1024):
    """Paper-trained FLP/KPP/SCP chains: register optimum fraction vs the noise-free value."""
    df = pd.read_csv(prefix + ".csv")
    df = df[df.shots == S]
    lams = [l for l in (1.0, 2.0, 4.0) if l in set(df.lam)]
    fig, axes = plt.subplots(1, len(lams), figsize=(4.0 * len(lams), 4.1), sharey=True)
    amap = arm_map(ours)
    for ax, lam in zip(np.atleast_1d(axes), lams):
        d = df[df.lam == lam]
        ideal = d.groupby("instance").ideal_opt.first()
        ax.plot([0, 1], [0, 1], color=GRID, lw=1)
        pub = pd.read_csv("third_party/SUTURE/suture/results/families_eval_sweep.csv")
        pub = pub[(pub.lam == lam) & (pub.arm == "repair")].groupby("instance").best_solution_probs.mean() / 100.0
        for arm in ("purify", "suture_c", "junk_" + ours, ours):
            if arm == "suture_c" and S == 1024:
                y = pub.reindex(ideal.index)          # published SUTURE_C campaign, same packs, S=1024
            elif arm not in set(d.arm):
                continue
            else:
                y = d[d.arm == arm].groupby("instance").reg_opt_frac.mean().reindex(ideal.index)
            st = STYLE[amap[arm]]
            ax.scatter(ideal.values, y.values, s=44, color=st["color"], marker=st["marker"], edgecolor=SURF,
                       linewidth=1.3, label=st["label"], zorder=5 if amap[arm] == "ours" else 3)
        ax.set_title(f"noise scale {lam:g}")
        ax.set_xlabel("P(optimum), noise-free chain")
        ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
    np.atleast_1d(axes)[0].set_ylabel(f"share of final register at the optimum (S={S})")
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig("figs/fig5_families.png", dpi=170); print("wrote figs/fig5_families.png")


def fig_limits(prefix="results/e5_soft_det_shots_mismatch", ours="st_hbma", n=120):
    df = pd.read_csv(prefix + ".csv")
    df = df[df.n == n]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    blues = {16: "#86b6ef", 64: "#2a78d6", 256: "#104281"}
    ax = axes[0]
    for S, col in blues.items():
        g = df[(df.arm == ours) & (df.shots == S)].groupby("lam").on_path_final.mean()
        ax.plot(g.index, g.values, color=col, marker="o", markeredgecolor=SURF, markeredgewidth=1.5, label=f"S = {S} shots")
        end_label(ax, g.index[-1], g.values[-1], f"S={S}")
    ax.set_title(f"a  Shot budget ({n} qubits, matched DEM)")
    ax = axes[1]
    for f, col in ((0.5, "#86b6ef"), (1.0, "#2a78d6"), (2.0, "#104281")):
        arm = ours if f == 1.0 else f"{ours}@dem{f:g}"
        g = df[(df.arm == arm) & (df.shots == 64)].groupby("lam").on_path_final.mean()
        ax.plot(g.index, g.values, color=col, marker="o", markeredgecolor=SURF, markeredgewidth=1.5,
                label=f"decoder assumes {f:g}x the true noise")
    ax.set_title("b  Wrong noise scale in the decoder's DEM (S = 64)")
    for ax in axes:
        ax.set_xscale("log", base=2); ax.set_xticks([0.5, 1, 2, 4, 8, 16]); ax.set_xticklabels(["0.5", "1", "2", "4", "8", "16"])
        ax.set_xlabel("true noise scale"); ax.set_ylim(-0.03, 1.03); ax.legend(fontsize=8, loc="lower left")
    axes[0].set_ylabel("register on the noise-free path (mean over seeds)")
    fig.tight_layout(); fig.savefig("figs/fig6_limits.png", dpi=170); print("wrote figs/fig6_limits.png")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: plots.py diagnosis | soft_det <prefix> <arm> [base_prefix] | trace <prefix> <arm> <base_prefix> | "
                 "attribution | families <prefix> <arm> [S] | limits [prefix arm n]   (run from the repository root)")
    name = sys.argv[1]
    os.makedirs("figs", exist_ok=True)
    if name == "diagnosis":
        fig_diagnosis()
    elif name == "soft_det":
        fig_soft_det(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    elif name == "trace":
        fig_trace(sys.argv[2], sys.argv[3], sys.argv[4])
    elif name == "attribution":
        fig_attribution()
    elif name == "families":
        a = sys.argv[2:]
        fig_families(a[0], a[1], int(a[2]) if len(a) > 2 else 1024)
    elif name == "limits":
        a = sys.argv[2:]
        fig_limits(*a[:2], *([int(a[2])] if len(a) > 2 else []))
    else:
        sys.exit(f"unknown figure: {name}")
