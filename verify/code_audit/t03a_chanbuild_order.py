"""(3a) bit order / live patterns of chanbuild.build_channel against the noise-free definition and
against an independent Aer read-out (bitstring keys of save_probabilities_dict)."""
from common import *
import time
from itertools import product

def analytic(hdi, r, theta):
    a, abar = cb.live_patterns(hdi)
    m = len(hdi)
    p = np.zeros(2 ** m)
    if tuple(r) == a or tuple(r) == abar:
        p[cb.code_of(r)] += np.cos(theta) ** 2
        p[cb.code_of(tuple(1 - b for b in r))] += np.sin(theta) ** 2
    else:
        p[cb.code_of(r)] = 1.0
    return p

worst = 0.0
for hdi in ((0, 1), (1, 0), (0, 1, 1, 0), (0, 0, 1, 1), (1, 0, 0, 0), (0, 1, 1, 0, 1, 0)):
    m = len(hdi)
    restrs = list(product((0, 1), repeat=m))
    t0 = time.time()
    for theta in (0.0, np.pi / 2, 0.6, 2.2, -0.9):
        ch = cb.build_channel(hdi, theta, restrs, [0.0])[0.0]
        for r in restrs:
            dev = np.abs(ch[bytes(r)] - analytic(hdi, r, theta)).max()
            worst = max(worst, dev)
    print(f"hdi={hdi}: lam=0 channel == [x -> x w.p. cos^2, x^1_A w.p. sin^2 iff x_A in {{a, abar}}; identity otherwise]"
          f" for all {len(restrs)} inputs x 5 angles; running worst |dev| = {worst:.2e}  ({time.time()-t0:.1f}s)")
assert worst < 1e-9

# independent noisy read-out: Aer's own bitstring-labelled probabilities (qubit 0 = rightmost char)
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
for hdi, theta, lam in (((0, 1), 0.0, 4.0), ((0, 1), np.pi / 2, 4.0), ((0, 1, 1, 0), 0.0, 2.0), ((0, 1, 1, 0), np.pi / 2, 2.0)):
    m = len(hdi)
    a, abar = cb.live_patterns(hdi)
    body = cb.transition_body(hdi, theta)
    for r in (a, abar):
        qc = QuantumCircuit(body.num_qubits)
        for i, b in enumerate(r):
            if b: qc.x(i)
        qc.compose(body, inplace=True)
        qc.save_probabilities_dict(qubits=list(range(m)))
        sim = AerSimulator(method="density_matrix", noise_model=cb.make_noise_model(lam), max_parallel_threads=1)
        pd_ = sim.run(qc).result().data(0)["probabilities"]
        mine = np.zeros(2 ** m)
        for k, v in pd_.items():
            # Aer returns integer keys (hex->int) for save_probabilities_dict: bit i of the key = qubit i
            kk = int(k, 16) if isinstance(k, str) else int(k)
            mine[kk] = v
        ch = cb.build_channel(hdi, theta, [r], [lam])[lam][bytes(r)]
        peak = int(np.argmax(ch))
        want = cb.code_of(r) if theta == 0.0 else cb.code_of(tuple(1 - b for b in r))
        print(f"hdi={hdi} theta={theta:.3f} lam={lam} input={r}: max|build_channel - Aer probabilities| = {np.abs(ch-mine).max():.2e};"
              f" peak code {peak} (expected {want}), p_peak={ch[peak]:.4f}")
        assert np.abs(ch - mine).max() < 1e-9 and peak == want
print("OK")
