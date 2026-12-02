"""Trajectory-preserving boundary decoding for segmented feasibility-preserving chains.

Everything here is numpy; the only quantum simulation is the offline channel /
DEM build (chanbuild.py).  One transition per segment, full measurement after
each segment (the SUTURE paper's simulation protocol, App. B).

Notation
  X  (S, n) int8   register = the classical seeds the runtime prepared
  Y  (S, n) int8   measured bitstrings of this segment
  Z                decoded next-register candidates
  u_t, A_t         transition vector (0/+-1) and its active set
  a_t              the pattern of x on A_t for which x+u_t is binary; the
                   transition is "live" for a shot iff x_A in {a, 1-a}; the
                   ideal output is x (stay) or x XOR 1_A (fire).
"""
from __future__ import annotations

import os
import pickle
import sys
from dataclasses import dataclass, field
from multiprocessing import Pool

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_SUT = os.path.join(_ROOT, "third_party", "SUTURE", "suture")
for p in (_HERE, os.path.join(_SUT, "experiments", "remote"), os.path.join(_SUT, "experiments")):
    if p not in sys.path:
        sys.path.insert(0, p)

from chanbuild import apply_readout, p_ro_of  # noqa: E402

PACKS = os.path.join(_SUT, "packs")


# ---------------------------------------------------------------------------
# Channel store: exact active-set channels keyed by (hdi, theta, lam)
# ---------------------------------------------------------------------------

def _tkey(theta: float) -> float:
    return round(float(theta), 10)


def _build_job(args):
    hdi, theta, restrs, lams, threads = args
    from chanbuild import build_channel
    return (hdi, _tkey(theta)), build_channel(list(hdi), theta, restrs, lams, threads=threads)


class ChannelStore:
    """Disk-backed cache {(hdi, theta): {lam: {restr_bytes: dense probs}}}."""

    def __init__(self, path: str):
        self.path = path
        self.data: dict = {}
        if os.path.exists(path):
            with open(path, "rb") as fh:
                self.data = pickle.load(fh)

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "wb") as fh:
            pickle.dump(self.data, fh, protocol=4)
        os.replace(tmp, self.path)

    def missing(self, hdi, theta, restrs, lams):
        key = (tuple(hdi), _tkey(theta))
        ent = self.data.get(key, {})
        need_l = [l for l in lams if float(l) not in ent
                  or any(bytes(r) not in ent[float(l)] for r in restrs)]
        return need_l

    def ensure(self, requests, workers: int = 1, threads: int = 1, verbose: bool = True):
        """requests: iterable of (hdi, theta, restrs, lams)."""
        merged: dict = {}
        for hdi, theta, restrs, lams in requests:
            key = (tuple(hdi), _tkey(theta))
            need_l = self.missing(hdi, theta, restrs, lams)
            if not need_l:
                continue
            m = merged.setdefault(key, [set(), set(), float(theta)])
            m[0].update(tuple(int(b) for b in r) for r in restrs)
            m[1].update(float(l) for l in need_l)
        jobs = [(k[0], v[2], sorted(v[0]), sorted(v[1]), threads) for k, v in merged.items()]
        if not jobs:
            return 0
        # largest active sets first
        jobs.sort(key=lambda j: -len(j[0]))
        if verbose:
            print(f"[channels] building {len(jobs)} (hdi,theta) tables, workers={workers}", flush=True)
        if workers <= 1:
            results = map(_build_job, jobs)
        else:
            pool = Pool(workers, maxtasksperchild=4)
            results = pool.imap_unordered(_build_job, jobs, chunksize=1)
        done = 0
        for key, out in results:
            ent = self.data.setdefault(key, {})
            for lam, d in out.items():
                ent.setdefault(lam, {}).update(d)
            done += 1
            if verbose and (done % 20 == 0 or done == len(jobs)):
                print(f"[channels] {done}/{len(jobs)}", flush=True)
                self.save()
        if workers > 1:
            pool.close(); pool.join()
        self.save()
        return len(jobs)

    def get(self, hdi, theta, lam):
        return self.data[(tuple(hdi), _tkey(theta))][float(lam)]


# ---------------------------------------------------------------------------
# Instances
# ---------------------------------------------------------------------------

@dataclass
class Instance:
    name: str
    family: str                 # 'soft' | 'hard' | 'kv'
    n: int
    C: np.ndarray               # (rows, n+1) int64, [A | b]
    seed_bits: np.ndarray
    vecs: np.ndarray            # (T, n) int8
    theta: np.ndarray           # (T,)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.T = len(self.vecs)
        self.active = [np.flatnonzero(v) for v in self.vecs]
        self.pat_a = [(self.vecs[t][A] == -1).astype(np.int8) for t, A in enumerate(self.active)]
        self.hdi = [tuple(0 if x == -1 else 1 for x in self.vecs[t][A])
                    for t, A in enumerate(self.active)]
        self.pow2 = [1 << np.arange(len(A), dtype=np.int64) for A in self.active]
        self.code_a = [int(self.pat_a[t] @ self.pow2[t]) for t in range(self.T)]
        self.code_b = [int((1 - self.pat_a[t]) @ self.pow2[t]) for t in range(self.T)]
        self.Amat = self.C[:, :-1].astype(np.int64)
        self.bvec = self.C[:, -1].astype(np.int64)

    # -- feasibility / live ---------------------------------------------------
    def feasible(self, Y: np.ndarray) -> np.ndarray:
        return (Y.astype(np.int64) @ self.Amat.T == self.bvec[None, :]).all(axis=1)

    def codes(self, t: int, X: np.ndarray) -> np.ndarray:
        return X[:, self.active[t]].astype(np.int64) @ self.pow2[t]

    def with_theta(self, theta, name=None):
        return Instance(name or self.name, self.family, self.n, self.C, self.seed_bits,
                        self.vecs, np.asarray(theta, dtype=float), dict(self.meta))

    # -- scoring (vectorised) ------------------------------------------------
    def colors(self, X: np.ndarray) -> np.ndarray:
        v, K = self.meta["v"], self.meta["K"]
        return X[:, :v * K].reshape(len(X), v, K).argmax(axis=2)

    def cost(self, X: np.ndarray) -> np.ndarray:
        fam = self.family
        if fam == "soft":
            col = self.colors(X)
            e = self.meta["edges_arr"]
            return (col[:, e[:, 0]] == col[:, e[:, 1]]).sum(axis=1).astype(float)
        if fam == "hard":
            col = self.colors(X)
            W = self.meta["W"]
            return W[np.arange(self.meta["v"])[None, :], col].sum(axis=1).astype(float)
        if fam == "kv":
            V, K = self.meta["V"], self.meta["K"]
            x = X[:, :V * K].reshape(len(X), V, K)
            used = 1 - np.prod(1 - x, axis=1)
            return (used @ np.asarray(self.meta["cost_color"], dtype=float)).astype(float)
        if fam == "fam":
            spec = self.meta["obj_spec"]
            if spec[0] == "linear":
                return X.astype(float) @ np.asarray(spec[1], dtype=float)
            if spec[0] == "kpp":
                _, pairs, V, K = spec
                blk = X[:, :V * K].reshape(len(X), V, K).argmax(axis=2)
                out = np.zeros(len(X))
                for (a, b), w in pairs:
                    out += w * (blk[:, a] == blk[:, b])
                return out
        raise ValueError(fam)


def _onehot_C(v, K=3):
    C = np.zeros((v, v * K + 1), dtype=np.int64)
    for u in range(v):
        C[u, u * K:(u + 1) * K] = 1
        C[u, -1] = 1
    return C


def load_soft(bundle_path=None):
    """Soft-edge K=3 GCP scale ladder (paper Fig. 6c / hardware instances)."""
    with open(bundle_path or os.path.join(PACKS, "scale_bundle.pkl"), "rb") as fh:
        b = pickle.load(fh)
    out = []
    for d in b["instances"]:
        v, K = d["v"], d["K"]
        n = v * K
        vecs = np.zeros((len(d["chain"]), n), dtype=np.int8)
        for t, (u, cf, ct) in enumerate(d["chain"]):
            vecs[t, u * K + cf], vecs[t, u * K + ct] = -1, 1
        seed = np.zeros(n, dtype=np.int8)
        for u, c in enumerate(d["seed_coloring"]):
            seed[u * K + int(c)] = 1
        adj = [[] for _ in range(v)]
        for a, w in d["edges"]:
            adj[a].append(w); adj[w].append(a)
        meta = dict(v=v, K=K, edges=list(d["edges"]), edges_arr=np.asarray(d["edges"], dtype=np.int64),
                    adj=adj, chain=list(d["chain"]), best_cost=0.0,
                    bundle_T={lam: d["channels"][lam]["T"] for lam in d["channels"]})
        out.append(Instance(d["name"], "soft", n, _onehot_C(v, K), seed, vecs,
                            np.asarray(d["params"], dtype=float), meta))
    return out, list(b["lams"])


def load_hard(bundle_path=None):
    """Hard-edge K=3 GCP ladder (objective-blind attribution experiment)."""
    with open(bundle_path or os.path.join(PACKS, "hard_ladder_bundle.pkl"), "rb") as fh:
        b = pickle.load(fh)
    out = []
    for d in b["instances"]:
        v, edges, n = d["v"], [tuple(e) for e in d["edges"]], d["n"]
        E = len(edges)
        rows = []
        for u in range(v):
            r = np.zeros(n + 1, dtype=np.int64); r[3 * u:3 * u + 3] = 1; r[-1] = 1; rows.append(r)
        for i, (a, w) in enumerate(edges):
            for c in range(3):
                r = np.zeros(n + 1, dtype=np.int64)
                r[3 * a + c] = 1; r[3 * w + c] = 1; r[3 * v + 3 * i + c] = 1; r[-1] = 1
                rows.append(r)
        C = np.array(rows)
        adj = [[] for _ in range(v)]
        eidx = {}
        for i, (a, w) in enumerate(edges):
            adj[a].append(w); adj[w].append(a); eidx[(a, w)] = i
        vecs = np.zeros((len(d["chain"]), n), dtype=np.int8)
        for t, (u, cf, ct) in enumerate(d["chain"]):
            vecs[t, 3 * u + cf], vecs[t, 3 * u + ct] = -1, 1
            for w in adj[u]:
                i = eidx[(min(u, w), max(u, w))]
                vecs[t, 3 * v + 3 * i + cf] = 1
                vecs[t, 3 * v + 3 * i + ct] = -1
        col = np.asarray(d["seed_coloring"])
        seed = np.zeros(n, dtype=np.int8)
        for u in range(v):
            seed[3 * u + int(col[u])] = 1
        for i, (a, w) in enumerate(edges):
            for c in range(3):
                seed[3 * v + 3 * i + c] = 1 - seed[3 * a + c] - seed[3 * w + c]
        meta = dict(v=v, K=3, edges=edges, edges_arr=np.asarray(edges, dtype=np.int64), adj=adj,
                    W=np.asarray(d["W"]), chain=list(d["chain"]), best_cost=float(d["e_star"]),
                    x_star=tuple(d["x_star"]), bundle_channels=d["channels"],
                    bundle_active=[np.asarray(a) for a in d["active_sets"]], rec=d)
        out.append(Instance(d["name"], "hard", n, C, seed, vecs,
                            np.asarray(d["params"], dtype=float), meta))
    return out, list(b["lams"])


def load_kv(bundle_path=None):
    with open(bundle_path or os.path.join(PACKS, "bench10_bundle.pkl"), "rb") as fh:
        b = pickle.load(fh)
    out = []
    for d in b["paper_kv"]:
        meta = dict(V=d["V"], K=d["K"], cost_color=list(d["cost_color"]),
                    best_cost=float(d["best_cost"]), F_bits=np.asarray(d["F_bits"], dtype=np.int8),
                    F_costs=np.asarray(d["F_costs"], dtype=float), scale=d["scale"])
        out.append(Instance(d["name"], "kv", d["n"], np.asarray(d["constr"], dtype=np.int64),
                            np.asarray(d["seed_bits"], dtype=np.int8),
                            np.asarray(d["chain_vecs"], dtype=np.int8),
                            np.asarray(d["params"], dtype=float), meta))
    return out


def load_family(bundle_path=None):
    """Rasengan-trained FLP / KPP / SCP packs of the cross-family evaluation."""
    with open(bundle_path or os.path.join(PACKS, "families_eval_bundle.pkl"), "rb") as fh:
        b = pickle.load(fh)
    out = []
    for d in b["paper_kv"]:
        meta = dict(obj_spec=d["obj_spec"], best_cost=float(d["best_cost"]), fam=d["family"],
                    restr_map={tuple(k): v for k, v in d["restr_map"].items()},
                    e_trained=float(d["e_trained"]),
                    F_bits=(np.asarray(d["F_bits"], dtype=np.int8) if d.get("F_bits") is not None else None))
        out.append(Instance(d["name"], "fam", d["n"], np.asarray(d["constr"], dtype=np.int64),
                            np.asarray(d["seed_bits"], dtype=np.int8),
                            np.asarray(d["chain_vecs"], dtype=np.int8),
                            np.asarray(d["params"], dtype=float), meta))
    return out


# ---------------------------------------------------------------------------
# Restrictions needed for channel builds
# ---------------------------------------------------------------------------

def restrictions_for(inst: Instance, t: int):
    """Active-set input patterns that a FEASIBLE register can present at segment t."""
    A = inst.active[t]
    m = len(A)
    if inst.family == "soft" or m <= 4:
        return [tuple((c >> i) & 1 for i in range(m)) for c in range(2 ** m)]
    if inst.family == "fam":
        return [tuple(int(b) for b in r) for r in inst.meta["restr_map"][tuple(int(j) for j in A)]]
    if inst.family == "kv":
        F = inst.meta["F_bits"]
        return sorted({tuple(int(b) for b in fb[A]) for fb in F})
    if inst.family == "hard":
        # local enumeration: colour of u in {0,1,2}, each neighbour any colour != colour(u)
        v = inst.meta["v"]
        u, cf, ct = inst.meta["chain"][t]
        nb = inst.meta["adj"][u]
        edges = inst.meta["edges"]
        eidx = {e: i for i, e in enumerate(edges)}
        from itertools import product
        res = set()
        for cu in range(3):
            for cols in product(range(3), repeat=len(nb)):
                if any(c == cu for c in cols):
                    continue
                x = {3 * u + c: int(c == cu) for c in range(3)}
                for w, cw in zip(nb, cols):
                    i = eidx[(min(u, w), max(u, w))]
                    for c in range(3):
                        x[3 * v + 3 * i + c] = 1 - int(c == cu) - int(c == cw)
                res.add(tuple(x[int(j)] for j in A))
        return sorted(res)
    raise ValueError(inst.family)


def channel_requests(inst: Instance, lams, with_dem=True):
    reqs = []
    for t in range(inst.T):
        R = restrictions_for(inst, t)
        reqs.append((inst.hdi[t], float(inst.theta[t]), R, lams))
        if with_dem:
            live = [tuple(int(b) for b in inst.pat_a[t]), tuple(int(1 - b) for b in inst.pat_a[t])]
            reqs.append((inst.hdi[t], 0.0, live, lams))
            reqs.append((inst.hdi[t], np.pi / 2, live, lams))
    return reqs


def dem_requests(inst: Instance, lams):
    reqs = []
    for t in range(inst.T):
        live = [tuple(int(b) for b in inst.pat_a[t]), tuple(int(1 - b) for b in inst.pat_a[t])]
        reqs.append((inst.hdi[t], 0.0, live, lams))
        reqs.append((inst.hdi[t], np.pi / 2, live, lams))
    return reqs


class Channel:
    """Per-instance, per-lam view of the store: tables[t][code] -> dense probs (gate noise only)."""

    def __init__(self, inst: Instance, store: ChannelStore, lam: float):
        self.lam = float(lam)
        self.p_ro = p_ro_of(lam)
        self.tables = []
        for t in range(inst.T):
            if lam <= 0 and (tuple(inst.hdi[t]), _tkey(inst.theta[t])) not in store.data:
                self.tables.append(None)       # analytic ideal step is used instead
                continue
            d = store.get(inst.hdi[t], inst.theta[t], lam)
            m = len(inst.active[t])
            tab = {}
            for rb, p in d.items():
                code = sum(int(b) << i for i, b in enumerate(rb))
                tab[code] = p[: 2 ** m] if len(p) == 2 ** m else p
            self.tables.append(tab)


class Dem:
    """Detector-error-model lookup for the space-time decoders.

    For every segment and each live input pattern r in {a, abar}:
      stay[t][r][y] = P(observe y_A = y | ideal output = r)          (theta = 0 reference)
      fire[t][r][y] = P(observe y_A = y | ideal output = complement) (theta = pi/2 reference)
    both pushed through the readout model at the DECODER's assumed noise scale.
    Nothing here depends on the trained angle or on the objective.
    """

    def __init__(self, inst: Instance, store: ChannelStore, lam_dec: float, p_ro=None):
        self.lam = float(lam_dec)
        pr = p_ro_of(lam_dec) if p_ro is None else p_ro
        self.stay, self.fire = [], []
        cache = {}
        for t in range(inst.T):
            key = inst.hdi[t]
            if key not in cache:
                m = len(key)
                d0 = store.get(key, 0.0, lam_dec)
                d1 = store.get(key, np.pi / 2, lam_dec)
                s, f = {}, {}
                for r in (tuple(int(b) for b in inst.pat_a[t]),
                          tuple(int(1 - b) for b in inst.pat_a[t])):
                    code = sum(int(b) << i for i, b in enumerate(r))
                    s[code] = apply_readout(d0[bytes(r)], m, pr)
                    f[code] = apply_readout(d1[bytes(r)], m, pr)
                cache[key] = (s, f)
            self.stay.append(cache[key][0]); self.fire.append(cache[key][1])


class DemEmpirical(Dem):
    """Model-free DEM: the two reference tables are HISTOGRAMS of n_cal calibration shots per
    reference circuit (theta=0 and theta=pi/2 for each live input pattern), drawn from the true
    device channel including its true readout.  This is what a hardware run would do with
    known-answer reference segments; no noise model is assumed by the decoder."""

    def __init__(self, inst: Instance, store: ChannelStore, lam_true: float, n_cal: int, rng,
                 ro_asym: float = 0.0):
        self.lam = float(lam_true)
        pr = p_ro_of(lam_true)
        self.stay, self.fire = [], []
        cache = {}

        def sample_table(p_gate, m):
            out = rng.choice(len(p_gate), size=n_cal, p=p_gate)
            bits = ((out[:, None] >> np.arange(m)[None, :]) & 1).astype(np.int8)
            pf = np.where(bits == 1, pr * (1 + ro_asym), pr * (1 - ro_asym))
            bits = bits ^ (rng.random(bits.shape) < pf).astype(np.int8)
            codes = bits.astype(np.int64) @ (1 << np.arange(m, dtype=np.int64))
            cnt = np.bincount(codes, minlength=2 ** m).astype(float) + 0.5
            return cnt / cnt.sum()

        for t in range(inst.T):
            key = inst.hdi[t]
            if key not in cache:
                m = len(key)
                d0 = store.get(key, 0.0, lam_true)
                d1 = store.get(key, np.pi / 2, lam_true)
                st, fr = {}, {}
                for r in (tuple(int(b) for b in inst.pat_a[t]),
                          tuple(int(1 - b) for b in inst.pat_a[t])):
                    code = sum(int(b) << i for i, b in enumerate(r))
                    st[code] = sample_table(d0[bytes(r)], m)
                    fr[code] = sample_table(d1[bytes(r)], m)
                cache[key] = (st, fr)
            self.stay.append(cache[key][0]); self.fire.append(cache[key][1])


# ---------------------------------------------------------------------------
# Segment physics
# ---------------------------------------------------------------------------

def live_mask(inst: Instance, t: int, X: np.ndarray):
    c = inst.codes(t, X)
    return c == inst.code_a[t], c == inst.code_b[t]


def ideal_step(inst: Instance, t: int, X: np.ndarray, rng) -> np.ndarray:
    """Noise-free transition on classical seeds (exact two-level mixing)."""
    la, lb = live_mask(inst, t, X)
    live = la | lb
    fire = live & (rng.random(len(X)) < np.sin(inst.theta[t]) ** 2)
    Z = X.copy()
    if fire.any():
        Z[np.ix_(np.flatnonzero(fire), inst.active[t])] ^= 1
    return Z


def noisy_step(inst: Instance, chan: Channel, t: int, X: np.ndarray, rng) -> np.ndarray:
    """Sample measured bitstrings: exact active-set channel + independent readout flips."""
    if chan.tables[t] is None:
        Y = ideal_step(inst, t, X, rng)
    else:
        A = inst.active[t]
        m = len(A)
        codes = inst.codes(t, X)
        Y = X.copy()
        tab = chan.tables[t]
        for c in np.unique(codes):
            p = tab.get(int(c))
            if p is None:
                continue                      # unseen restriction -> identity (as upstream)
            idx = np.flatnonzero(codes == c)
            out = rng.choice(len(p), size=len(idx), p=p)
            Y[np.ix_(idx, A)] = ((out[:, None] >> np.arange(m)[None, :]) & 1).astype(np.int8)
    if chan.p_ro > 0:
        a = getattr(chan, "ro_asym", 0.0)
        if a:
            # model-mismatch stress test: state-dependent readout (1->0 more likely than 0->1)
            pf = np.where(Y == 1, chan.p_ro * (1 + a), chan.p_ro * (1 - a))
            Y = Y ^ (rng.random(Y.shape) < pf).astype(np.int8)
        else:
            Y = Y ^ (rng.random(Y.shape) < chan.p_ro).astype(np.int8)
    return Y


# ---------------------------------------------------------------------------
# History-free baselines (paper decoders, imported verbatim where possible)
# ---------------------------------------------------------------------------

class _SoftPackShim:
    def __init__(self, inst):
        self.v, self.K, self.n = inst.meta["v"], inst.meta["K"], inst.n
        self.adj = inst.meta["adj"]

    def bits_to_blocks(self, bits):
        return bits.reshape(self.v, self.K)


def _soft_decoders():
    import remote_scale_campaign as rsc
    return rsc.decode_nearest, rsc.decode_synd


def _col_to_bits(col, v, K):
    out = np.zeros(v * K, dtype=np.int8)
    out[np.arange(v) * K + np.asarray(col, dtype=np.int64)] = 1
    return out


def hf_decode(inst: Instance, arm: str, Y: np.ndarray, rng):
    """History-free policies.  Returns (Z_valid, n_feasible_measured)."""
    feas = inst.feasible(Y)
    nf = int(feas.sum())
    valid = {"soft": ("purify", "suture_c", "suture_g"), "hard": ("purify", "suture_c", "coset"),
             "kv": ("purify", "suture_c"), "fam": ("purify", "suture_c")}[inst.family]
    if arm not in valid:
        raise ValueError(f"unknown history-free arm {arm!r} for family {inst.family}")
    if arm == "purify":
        return Y[feas], nf
    keep = [Y[feas]]
    bad = Y[~feas]
    rows = []
    if inst.family == "soft":
        dn, ds = _soft_decoders()
        shim = inst.meta.setdefault("_shim", _SoftPackShim(inst))
        fn = dn if arm == "suture_c" else ds
        for y in bad:
            col = fn(shim, y, rng)
            if col is not None:
                rows.append(_col_to_bits(col, shim.v, shim.K))
    elif inst.family == "hard":
        import run_hard_ladder as rhl
        rec = inst.meta["rec"]
        if "adj" not in rec:
            rec["adj"] = inst.meta["adj"]
        prune = arm == "suture_c"           # 'coset' = coset-uniform ablation
        for y in bad:
            col = rhl.decode(y, rec, rng, prune=prune)
            if col is None or rhl.conflicts(col, rec["edges"]) != 0:
                continue
            rows.append(rhl.canon_bits(col, rec))
    elif inst.family in ("kv", "fam"):
        import remote_bench10 as rb
        for y in bad:
            z = rb.repair(inst.C, y, rng)
            if z is not None:
                rows.append(z)
    if rows:
        keep.append(np.array(rows, dtype=np.int8))
    return np.concatenate(keep, axis=0), nf


# ---------------------------------------------------------------------------
# Space-time (seed-referenced) decoders
# ---------------------------------------------------------------------------

def mle_pi(l0: np.ndarray, l1: np.ndarray) -> float:
    """Exact MLE of the mixture weight pi in  prod_i [(1-pi) l0_i + pi l1_i]  (concave)."""
    d = l1 - l0

    def g(pi):
        return float(np.sum(d / np.maximum((1 - pi) * l0 + pi * l1, 1e-300)))

    if g(0.0) <= 0:
        return 0.0
    if g(1.0) >= 0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if g(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def st_decode(inst: Instance, dem: Dem | None, t: int, X: np.ndarray, Y: np.ndarray, rng,
              mode: str, info: dict | None = None, state: dict | None = None) -> np.ndarray:
    """Seed-referenced decoding.  Spectators and non-live shots are pinned to the seed; for
    live shots one logical bit L (fired?) is decoded from the active-set measurement.

    mode: 'pin'  no DEM: L = 1 if y_A == complement, 0 if y_A == x_A, else coin flip
          'ml'   per-shot maximum likelihood with the DEM, flat prior
          'em'   batch MLE of pi (empirical Bayes) + posterior sampling
          'emq'  batch MLE of pi + quota: fire the round(pi*n) shots with largest posterior
          'emmap' batch MLE of pi + per-shot MAP
    """
    S = len(X)
    la, lb = live_mask(inst, t, X)
    live = la | lb
    Z = X.copy()
    nl = int(live.sum())
    if info is not None:
        info["n_live"] = nl
    if nl == 0:
        return Z
    A = inst.active[t]
    yc = inst.codes(t, Y)
    xc = inst.codes(t, X)
    full = (1 << len(A)) - 1
    L = np.zeros(S, dtype=bool)
    idx = np.flatnonzero(live)
    if mode == "pin":
        same = yc[idx] == xc[idx]
        comp = yc[idx] == (xc[idx] ^ full)
        coin = rng.random(nl) < 0.5
        L[idx] = np.where(comp, True, np.where(same, False, coin))
    else:
        l0 = np.empty(nl); l1 = np.empty(nl)
        for msk, code in ((la[idx], inst.code_a[t]), (lb[idx], inst.code_b[t])):
            if msk.any():
                l0[msk] = dem.stay[t][code][yc[idx][msk]]
                l1[msk] = dem.fire[t][code][yc[idx][msk]]
        l0 = np.maximum(l0, 1e-300); l1 = np.maximum(l1, 1e-300)
        if mode == "ml":
            tie = np.isclose(l0, l1, rtol=1e-9, atol=0)
            L[idx] = np.where(tie, rng.random(nl) < 0.5, l1 > l0)
        else:
            pi = mle_pi(l0, l1)
            hyp = 2
            if mode in ("bma", "bmaq", "bms", "hbma", "hbmas"):
                # Bayesian model selection between three hypotheses with equal prior weight:
                #   H0: pi = 0 (transition never fires)   H1: pi = 1 (always fires)
                #   H2: pi ~ Uniform(0,1) (stochastic transition)
                # Evidence for H2 is the likelihood integrated over pi (Occam factor), so a
                # leak-level excess of "fired-looking" shots does not overturn H0/H1.
                ll0 = float(np.log(l0).sum()); ll1 = float(np.log(l1).sum())
                g = (np.arange(BMA_GRID) + 0.5) / BMA_GRID
                LL = np.log((1 - g)[None, :] * l0[:, None] + g[None, :] * l1[:, None]).sum(axis=0)
                mx = float(LL.max())
                llc = mx + float(np.log(np.mean(np.exp(LL - mx))))
                prior_w = np.asarray(BMA_W, dtype=float)
                if mode in ("hbma", "hbmas"):
                    # hierarchical (empirical-Bayes) hypothesis prior: soft counts of how often
                    # earlier segments of THIS chain looked deterministic vs stochastic.
                    # 'hbmas' pools the two deterministic hypotheses, so the prior can favour
                    # "deterministic" over "stochastic" but never "stay" over "fire".
                    if state is None:
                        state = {}
                    cnt = state.setdefault("hyp_counts", np.zeros(3))
                    if mode == "hbmas":
                        det = 0.5 * (cnt[0] + cnt[1])
                        prior_w = np.array([det + 1.0, det + 1.0, cnt[2] + 1.0])
                        prior_w = prior_w / prior_w.sum()
                    else:
                        prior_w = (cnt + 1.0) / (cnt.sum() + 3.0)
                lw = np.array([ll0, ll1, llc]) + np.log(prior_w)
                if mode in ("hbma", "hbmas"):
                    pw = np.exp(lw - lw.max()); pw /= pw.sum()
                    state["hyp_counts"] = state["hyp_counts"] + pw
                if mode == "bms":
                    # full posterior sampling: draw the hypothesis, then pi | H2 from its posterior
                    w = np.exp(lw - lw.max()); w /= w.sum()
                    hyp = int(rng.choice(3, p=w))
                    if hyp == 2:
                        wg = np.exp(LL - mx); wg /= wg.sum()
                        pi = float(g[rng.choice(BMA_GRID, p=wg)])
                else:
                    hyp = int(np.argmax(lw))
                if hyp == 0:
                    pi = 0.0
                elif hyp == 1:
                    pi = 1.0
                if info is not None:
                    info["logev"] = lw
                mode = "emq" if mode == "bmaq" else "em"
            post = pi * l1 / (pi * l1 + (1 - pi) * l0)
            if info is not None:
                info["pi_hat"] = pi
                info["hyp"] = hyp
            if mode == "em":
                L[idx] = rng.random(nl) < post
            elif mode == "emmap":
                tie = np.isclose(post, 0.5, rtol=0, atol=1e-12)
                L[idx] = np.where(tie, rng.random(nl) < 0.5, post > 0.5)
            elif mode == "emq":
                tot = float(post.sum())
                k = int(np.floor(tot)) + int(rng.random() < tot - np.floor(tot))
                order = np.lexsort((rng.random(nl), -post))      # highest posterior first, random ties
                sel = np.zeros(nl, dtype=bool); sel[order[:k]] = True
                L[idx] = sel
            else:
                raise ValueError(mode)
    if L.any():
        Z[np.ix_(np.flatnonzero(L), A)] ^= 1
    return Z


# ---------------------------------------------------------------------------
# Chain runner
# ---------------------------------------------------------------------------

HF_ARMS = ("purify", "purify_last", "purify_restart", "suture_c", "suture_g", "coset")
ST_MODES = {"st_pin": "pin", "st_ml": "ml", "st_em": "em", "st_emq": "emq", "st_emmap": "emmap",
            "st_bma": "bma", "st_bmaq": "bmaq", "st_bms": "bms", "st_hbma": "hbma",
            "st_hbmas": "hbmas"}
BMA_GRID = 200
BMA_W = (1 / 3, 1 / 3, 1 / 3)


def run_chain(inst: Instance, chan: Channel, arm: str, S: int, rng, dem: Dem | None = None,
              record: bool = False, resample: str = "multinomial", path: np.ndarray | None = None):
    """One chain.  arm in HF_ARMS, ST_MODES, 'junk_<arm>', 'twin'.

    Protocol (paper): register of S seeds; each segment measures S shots, the boundary policy
    returns a pool of feasible bitstrings, the next register is S draws with replacement from
    the pool.  resample='keep' skips the redraw when the policy returns exactly S rows
    (every shot keeps its own decoded state) -- an optional low-variance protocol.
    """
    junk = arm.startswith("junk_")
    base = arm[5:] if junk else arm
    X = np.tile(inst.seed_bits.astype(np.int8), (S, 1))
    T = inst.T
    best_cost = inst.meta.get("best_cost")
    out = dict(survived=True, death_segment=-1, substitutions=0, f_min=1.0,
               best_seen=np.inf, hit_opt_seen=False, hit_opt_innov=False, n_feasible_meas=0)
    reg_cost = np.full(T, np.nan)
    f_seg = np.full(T, np.nan)
    pis = np.full(T, np.nan)
    on_path = np.full(T, np.nan)
    hdist = np.full(T, np.nan)
    marg = np.full((T, inst.n), np.nan, dtype=np.float32)
    snaps = [] if record else None
    dec_state: dict = {}
    for t in range(T):
        if base == "twin":
            Y = None
            Z = ideal_step(inst, t, X, rng)
            f_seg[t] = 1.0
        else:
            Y = noisy_step(inst, chan, t, X, rng)
            # measurement-level endpoints always use the genuine device output
            feas = inst.feasible(Y)
            f_seg[t] = feas.mean()
            if feas.any():
                c = inst.cost(Y[feas])
                out["n_feasible_meas"] += int(feas.sum())
                out["best_seen"] = min(out["best_seen"], float(c.min()))
                if best_cost is not None and (c <= best_cost + 1e-9).any():
                    out["hit_opt_seen"] = True
                    # innovation-level: the optimum was measured from a seed that was NOT
                    # already that string (excludes echoes of a classically prepared optimum)
                    fi = np.flatnonzero(feas)[c <= best_cost + 1e-9]
                    if (Y[fi] != X[fi]).any(axis=1).any():
                        out["hit_opt_innov"] = True
            Yd = rng.integers(0, 2, size=Y.shape, dtype=np.int8) if junk else Y
            if base in ("coin", "st_hold", "twin_dev"):
                # no-device controls: the device is run and scored, its output is ignored
                if base == "st_hold":
                    Z = X.copy()
                elif base == "twin_dev":
                    Z = ideal_step(inst, t, X, rng)
                else:
                    la, lb = live_mask(inst, t, X)
                    fire = (la | lb) & (rng.random(S) < 0.5)
                    Z = X.copy()
                    if fire.any():
                        Z[np.ix_(np.flatnonzero(fire), inst.active[t])] ^= 1
            elif base in ST_MODES:
                info = {}
                Z = st_decode(inst, dem, t, X, Yd, rng, ST_MODES[base], info, dec_state)
                pis[t] = info.get("pi_hat", np.nan)
            else:
                hf = "purify" if base.startswith("purify") else base
                Z, _ = hf_decode(inst, hf, Yd, rng)
                if len(Z) == 0:
                    if base == "purify_last":
                        Z = X.copy(); out["substitutions"] += 1
                    elif base == "purify_restart":
                        Z = np.tile(inst.seed_bits.astype(np.int8), (S, 1)); out["substitutions"] += 1
                    else:
                        out["survived"] = False
                        out["death_segment"] = t
                        break
        if resample == "keep" and len(Z) == S:
            X = Z
        else:
            X = Z[rng.integers(len(Z), size=S)]
        reg_cost[t] = inst.cost(X).mean()
        marg[t] = X.mean(axis=0)
        if path is not None:
            diff = (X != path[t][None, :])
            on_path[t] = (~diff.any(axis=1)).mean()
            hdist[t] = diff.sum(axis=1).mean()
        if record:
            snaps.append(X.copy())
    out["f_min"] = float(np.nanmin(f_seg)) if np.isfinite(f_seg).any() else np.nan
    out["f_mean"] = float(np.nanmean(f_seg)) if np.isfinite(f_seg).any() else np.nan
    if out["survived"]:
        c = inst.cost(X)
        out["reg_cost"] = float(c.mean())
        out["reg_best"] = float(c.min())
        if best_cost is not None:
            out["reg_opt_frac"] = float((c <= best_cost + 1e-9).mean())
            out["ARG"] = abs((c.mean() - best_cost) / (best_cost if best_cost else 1.0))
    else:
        out.update(reg_cost=np.nan, reg_best=np.nan, reg_opt_frac=0.0, ARG=np.nan)
    if not np.isfinite(out["best_seen"]):
        out["best_seen"] = np.nan
    if path is not None:
        out["on_path_final"] = float(on_path[T - 1]) if out["survived"] else 0.0
        out["on_path_mean"] = float(np.nansum(on_path) / T)
    return out, dict(reg_cost=reg_cost, f_seg=f_seg, pis=pis, snaps=snaps, final=X,
                     on_path=on_path, hdist=hdist, marg=marg)


# ---------------------------------------------------------------------------
# Ideal reference and trajectory metrics
# ---------------------------------------------------------------------------

def ideal_reference(inst: Instance, N: int = 20000, seed: int = 12345):
    """Monte-Carlo estimate of the noise-free register distribution at every boundary
    (independent ideal shots; no resampling).  Returns per-segment summaries."""
    rng = np.random.default_rng(seed)
    X = np.tile(inst.seed_bits.astype(np.int8), (N, 1))
    ref = dict(cost_mean=np.zeros(inst.T), opt_frac=np.zeros(inst.T), marg=[], snaps=[])
    bc = inst.meta.get("best_cost")
    for t in range(inst.T):
        X = ideal_step(inst, t, X, rng)
        c = inst.cost(X)
        ref["cost_mean"][t] = c.mean()
        if bc is not None:
            ref["opt_frac"][t] = (c <= bc + 1e-9).mean()
        ref["marg"].append(block_marginals(inst, X))
    ref["final"] = X
    ref["final_cost"] = inst.cost(X)
    return ref


def block_marginals(inst: Instance, X: np.ndarray) -> np.ndarray:
    """Per-variable mean (n,) -- for one-hot blocks this is the per-vertex colour marginal."""
    return X.mean(axis=0)


def marginal_tv(inst: Instance, margs_run: np.ndarray, margs_ref: np.ndarray) -> float:
    """Mean over decision blocks of the TV distance between colour marginals (soft/hard),
    or mean absolute bit-marginal difference (kv)."""
    if inst.family in ("soft", "hard"):
        v, K = inst.meta["v"], inst.meta["K"]
        a = margs_run[: v * K].reshape(v, K); b = margs_ref[: v * K].reshape(v, K)
        return float(0.5 * np.abs(a - b).sum(axis=1).mean())
    return float(np.abs(margs_run - margs_ref).mean())


def is_deterministic(inst: Instance, tol=1e-9) -> bool:
    s2 = np.sin(inst.theta) ** 2
    return bool(np.all((s2 < tol) | (s2 > 1 - tol)))


def ideal_path(inst: Instance):
    """For a deterministic chain: the single ideal state after each segment."""
    rng = np.random.default_rng(0)
    X = inst.seed_bits.astype(np.int8)[None, :].copy()
    path = []
    for t in range(inst.T):
        X = ideal_step(inst, t, X, rng)
        path.append(X[0].copy())
    return np.array(path)


# ---------------------------------------------------------------------------
# Training on the noise-free chain (classical, shared by every arm)
# ---------------------------------------------------------------------------

def train_soft_deterministic(inst: Instance, restarts: int = 200, seed: int = 0):
    """Exact coordinate descent on expected conflicts for the soft-edge chain.

    Expected cost is multilinear in p_t = sin^2(theta_t), so every coordinate optimum is at
    0 or 1 and the result is a deterministic chain.  For the per-vertex chain design
    [(u,0,1),(u,0,2)] x rounds the reachable final colourings are all K^v, so this is a
    min-conflicts search over target colourings followed by reading off the angles.
    """
    rng = np.random.default_rng(seed)
    v = inst.meta["v"]
    adj = inst.meta["adj"]
    e = inst.meta["edges_arr"]
    best_col, best_c = None, np.inf
    for _ in range(restarts):
        # min-conflicts with sideways moves (Minton et al.): pick a conflicted vertex at
        # random, move it to a colour with the fewest neighbour conflicts (random ties)
        col = rng.integers(0, 3, size=v)
        for _step in range(200 * v):
            bad = np.flatnonzero((col[e[:, 0]] == col[e[:, 1]]))
            if len(bad) == 0:
                break
            a, w = e[bad[rng.integers(len(bad))]]
            u = int(a if rng.random() < 0.5 else w)
            cnt = np.zeros(3, dtype=int)
            for x in adj[u]:
                cnt[col[x]] += 1
            cands = np.flatnonzero(cnt == cnt.min())
            col[u] = int(cands[rng.integers(len(cands))])
        c = int((col[e[:, 0]] == col[e[:, 1]]).sum())
        if c < best_c:
            best_c, best_col = c, col.copy()
        if best_c == 0:
            break
    # angles: first-round transition (u,0,c) fires iff target colour == c; all others stay
    theta = np.zeros(inst.T)
    seen = set()
    for t, (u, cf, ct) in enumerate(inst.meta["chain"]):
        if (u, ct) in seen:
            continue
        seen.add((u, ct))
        if cf == 0 and best_col[u] == ct:
            theta[t] = np.pi / 2
    return theta, best_col, best_c


def train_deterministic(inst: Instance, seed: int = 0) -> dict:
    """Family dispatch: returns dict(theta=..., plus diagnostics)."""
    if inst.family == "soft":
        theta, col, c = train_soft_deterministic(inst, seed=seed)
        return dict(theta=theta, conflicts=int(c))
    return train_greedy_path(inst, seed=seed)


def train_greedy_path(inst: Instance, seed: int = 0, sweeps: int = 50) -> dict:
    """Exact coordinate descent on the noise-free chain for any family.

    The expected cost is multilinear in p_t = sin^2(theta_t); a deterministic chain is a
    0/1 vector d (fire / stay at each segment) and its cost is the cost of the end state.
    Coordinate descent over d with random sweeps (first-improvement) is exact for each
    coordinate; restarts keep the best."""
    rng = np.random.default_rng(seed)
    T = inst.T

    def end_cost(d):
        x = inst.seed_bits.astype(np.int8).copy()
        for t in range(T):
            if d[t]:
                c = int(x[inst.active[t]].astype(np.int64) @ inst.pow2[t])
                if c == inst.code_a[t] or c == inst.code_b[t]:
                    x[inst.active[t]] ^= 1
        return float(inst.cost(x[None, :])[0])

    best_d, best_c = None, np.inf
    for r in range(8):
        d = np.zeros(T, dtype=bool) if r == 0 else rng.random(T) < 0.5
        c = end_cost(d)
        for _ in range(sweeps):
            improved = False
            for t in rng.permutation(T):
                d[t] = ~d[t]
                c2 = end_cost(d)
                if c2 < c - 1e-12:
                    c = c2; improved = True
                else:
                    d[t] = ~d[t]
            if not improved:
                break
        if c < best_c:
            best_c, best_d = c, d.copy()
    theta = np.where(best_d, np.pi / 2, 0.0)
    return dict(theta=theta, end_cost=float(best_c), best_cost=inst.meta.get("best_cost"))


def train_dp(inst: Instance, max_states: int = 2_000_000) -> dict:
    """Exact training of the noise-free chain by reachability dynamic programming.

    With one transition per segment the expected cost is multilinear in p_t = sin^2(theta_t),
    so its minimum over all angle vectors is attained at a 0/1 vertex, i.e. by a
    deterministic chain.  A deterministic chain is a firing pattern d in {0,1}^T and visits one
    state per segment, so   min_theta E[cost] = min over states reachable at segment T.
    Forward pass: R_{t+1} = R_t U {flip_t(s) : s in R_t, s live at t}; backward pass reads off d.
    """
    T = inst.T
    seed = inst.seed_bits.astype(np.int8)
    layers = [{seed.tobytes(): None}]
    for t in range(T):
        A = inst.active[t]
        cur = layers[-1]
        nxt = {}
        keys = list(cur.keys())
        X = np.frombuffer(b"".join(keys), dtype=np.int8).reshape(len(keys), inst.n)
        codes = X[:, A].astype(np.int64) @ inst.pow2[t]
        live = (codes == inst.code_a[t]) | (codes == inst.code_b[t])
        for k in keys:
            nxt[k] = (k, False)
        if live.any():
            Xf = X[live].copy()
            Xf[:, A] ^= 1
            for k_prev, row in zip(np.asarray(keys, dtype=object)[live], Xf):
                kb = row.tobytes()
                if kb not in nxt:
                    nxt[kb] = (k_prev, True)
        if len(nxt) > max_states:
            raise RuntimeError(f"{inst.name}: reachable set exceeds {max_states}")
        layers.append(nxt)
    final_keys = list(layers[-1].keys())
    XF = np.frombuffer(b"".join(final_keys), dtype=np.int8).reshape(len(final_keys), inst.n)
    costs = inst.cost(XF)
    j = int(np.argmin(costs))
    d = np.zeros(T, dtype=bool)
    k = final_keys[j]
    for t in range(T, 0, -1):
        k_prev, fired = layers[t][k]
        d[t - 1] = fired
        k = k_prev
    return dict(theta=np.where(d, np.pi / 2, 0.0), end_cost=float(costs[j]),
                best_cost=inst.meta.get("best_cost"), reachable=len(final_keys),
                n_fire=int(d.sum()))


# ---------------------------------------------------------------------------
# Coverage chains (Rasengan-style reachable-set expansion) for enumerable F
# ---------------------------------------------------------------------------

def _hard_vec(inst: Instance, u: int, cf: int, ct: int) -> np.ndarray:
    v = inst.meta["v"]
    eidx = {e: i for i, e in enumerate(inst.meta["edges"])}
    vec = np.zeros(inst.n, dtype=np.int8)
    vec[3 * u + cf], vec[3 * u + ct] = -1, 1
    for w in inst.meta["adj"][u]:
        i = eidx[(min(u, w), max(u, w))]
        vec[3 * v + 3 * i + cf] = 1
        vec[3 * v + 3 * i + ct] = -1
    return vec


def coverage_chain(inst: Instance, max_len: int = 400) -> Instance:
    """Objective-independent chain: sweep the transition basis in rounds and keep a
    transition whenever it enlarges the set of states reachable from the seed (the pruning
    rule of Rasengan's explorer, on exact sets).  Stops when a full round adds nothing."""
    if inst.family == "kv":
        seen, base = set(), []
        for vrow in inst.vecs:
            k = vrow.tobytes()
            if k not in seen:
                seen.add(k); base.append(vrow.copy())
        chain_meta = None
    elif inst.family == "hard":
        base, chain_meta = [], []
        for u in range(inst.meta["v"]):
            for cf, ct in ((0, 1), (0, 2), (1, 2)):
                base.append(_hard_vec(inst, u, cf, ct)); chain_meta.append((u, cf, ct))
    else:
        raise ValueError(inst.family)
    R = {inst.seed_bits.astype(np.int8).tobytes()}
    picked = []
    while len(picked) < max_len:
        grew = False
        for i, u in enumerate(base):
            A = np.flatnonzero(u)
            a = (u[A] == -1).astype(np.int8)
            keys = list(R)
            X = np.frombuffer(b"".join(keys), dtype=np.int8).reshape(len(keys), inst.n)
            XA = X[:, A]
            live = (XA == a).all(axis=1) | (XA == 1 - a).all(axis=1)
            if not live.any():
                continue
            Xf = X[live].copy(); Xf[:, A] ^= 1
            new = {row.tobytes() for row in Xf} - R
            if new:
                R |= new; picked.append(i); grew = True
                if len(picked) >= max_len:
                    break
        if not grew:
            break
    vecs = np.array([base[i] for i in picked], dtype=np.int8)
    meta = dict(inst.meta)
    if chain_meta is not None:
        meta["chain"] = [chain_meta[i] for i in picked]
    meta["coverage"] = len(R)
    return Instance(inst.name, inst.family, inst.n, inst.C, inst.seed_bits, vecs,
                    np.zeros(len(vecs)), meta)
