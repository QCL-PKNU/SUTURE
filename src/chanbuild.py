"""Exact transition channels and DEM reference tables from the circuit-noise model.

Same circuit synthesis and noise model as SUTURE's remote_build_channels.py
(upstream Rasengan `driver_component` on |A|+2 qubits, CORE_BASIS transpile at
optimization_level=0, depolarizing p1=3.5e-4*lam on 1q gates, p2=8.75e-3*lam on
CX, density-matrix simulation).  Readout flips are NOT included here; they are
applied at sampling time (and analytically in the decoder likelihoods).

A channel entry is a dense probability vector over the 2^m outcomes of the
active qubits, index = little-endian code (active position i -> bit i).  With
`with_anc=True` the vector covers m+2 qubits (the two MCX ancillas appended as
the two most-significant bits), which lets the ancillas be used as flag
detectors.

The DEM for a transition is the pair of reference channels at theta=0
("stay") and theta=pi/2 ("fire"): neither uses the trained angle.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("QISKIT_IN_PARALLEL", "TRUE")

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REMOTE = os.path.join(os.path.dirname(_HERE), "third_party", "SUTURE", "suture",
                       "experiments", "remote")
if _REMOTE not in sys.path:
    sys.path.insert(0, _REMOTE)

BASE_P1, BASE_P2, BASE_PRO = 3.5e-4, 8.75e-3, 1.0e-2
CORE_BASIS = ["id", "rz", "sx", "x", "cx"]


def p_ro_of(lam: float) -> float:
    return min(BASE_PRO * lam, 0.5)


def make_noise_model(lam: float):
    from qiskit_aer.noise import NoiseModel, depolarizing_error
    if lam <= 0:
        return None
    nm = NoiseModel(basis_gates=CORE_BASIS)
    nm.add_all_qubit_quantum_error(depolarizing_error(min(BASE_P1 * lam, 0.5), 1),
                                   ["id", "rz", "sx", "x"])
    nm.add_all_qubit_quantum_error(depolarizing_error(min(BASE_P2 * lam, 0.75), 2), ["cx"])
    return nm


def transition_body(hdi, theta: float):
    """Transpiled transition circuit on m+2 qubits (no state prep, no measure)."""
    from qiskit import QuantumCircuit, transpile
    from qiskit.circuit import Parameter
    from qiskit_aer import AerSimulator
    from hdi_decompose import driver_component

    m = len(hdi)
    par = Parameter("t")
    qc0 = QuantumCircuit(m + 2)
    driver_component(qc0, list(range(m)), [m, m + 1], list(hdi), par, "constant")
    bound = qc0.assign_parameters([float(theta)])
    ref = AerSimulator(method="density_matrix", max_parallel_threads=1)
    return transpile(bound, ref, basis_gates=CORE_BASIS, optimization_level=0)


def build_channel(hdi, theta: float, restrs, lams, with_anc: bool = False,
                  threads: int = 1, seed: int = 101):
    """{lam: {restr_bytes: dense probs}} for one transition at angle theta.

    hdi[i] = 0 where the transition vector is -1, 1 where it is +1 (upstream
    convention).  restrs: iterable of bit tuples over the active set.
    """
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator

    m = len(hdi)
    body = transition_body(hdi, theta)
    nq = m + 2 if with_anc else m
    circuits = []
    restrs = [tuple(int(b) for b in r) for r in restrs]
    for r in restrs:
        qc = QuantumCircuit(body.num_qubits)
        for i, b in enumerate(r):
            if b:
                qc.x(i)
        qc.compose(body, inplace=True)
        qc.save_density_matrix(qubits=list(range(nq)))
        circuits.append(qc)
    out = {}
    for lam in lams:
        sim = AerSimulator(method="density_matrix", noise_model=make_noise_model(lam),
                           seed_simulator=seed, max_parallel_threads=threads)
        res = sim.run(circuits).result()
        d = {}
        for ri, r in enumerate(restrs):
            rho = np.asarray(res.data(ri)["density_matrix"])
            p = np.clip(np.real(np.diag(rho)), 0.0, None)
            d[bytes(r)] = p / p.sum()
        out[float(lam)] = d
    return out


def gate_counts(hdi, theta: float = 0.7):
    body = transition_body(hdi, theta)
    ops = dict(body.count_ops())
    return {"cx": int(ops.get("cx", 0)),
            "1q": int(sum(v for k, v in ops.items() if k != "cx")),
            "depth": int(body.depth())}


def apply_readout(p: np.ndarray, m: int, p_ro: float) -> np.ndarray:
    """Push a dense distribution over m bits through independent symmetric
    readout flips (exact, m sequential 2x2 mixes)."""
    if p_ro <= 0:
        return p.copy()
    q = p.reshape([2] * m).astype(float)
    for ax in range(m):
        q = (1 - p_ro) * q + p_ro * np.flip(q, axis=ax)
    return q.reshape(-1)


def live_patterns(hdi):
    """(a, abar) as bit tuples over the active set: a is the input for which
    x + u is binary (bits 1 where u=-1), abar its complement."""
    a = tuple(1 - int(h) for h in hdi)      # hdi 0 <-> u=-1 <-> bit must be 1
    abar = tuple(int(h) for h in hdi)
    return a, abar


def code_of(bits) -> int:
    c = 0
    for i, b in enumerate(bits):
        c |= int(b) << i
    return c
