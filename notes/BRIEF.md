# Brief: trajectory-preserving decoding for SUTURE (working notes, 2026-12-02)

## Problem statement
SUTURE (arXiv:2609.13935v2)
repairs infeasible measurements at the boundaries of a segmented Rasengan chain so the chain
stays alive ("liveness"). The complaint: the repaired chain does **not preserve the
trajectory** — the register drifts away from what the noise-free chain would hold, so the chain
completes but does not reach the optimum (e.g. proper-colouring rate 1/36 at 96–120 qubits;
purification beats repair in 30/50 low-noise cells). Goal: a boundary decoder, built on QEC ideas
(a pre-built detector error model from the circuit-noise model + a QEC-style decoder), that keeps
**liveness and the trajectory toward the optimum at the same time**.

## Facts about the code (source: `third_party/SUTURE`)
- Simulation is at maximal segmentation: one transition per segment, full measurement after each.
- Transition `t` has vector `u_t` (entries 0/±1, `C u = 0`), active set `A_t = supp(u_t)`,
  trained angle `theta_t`. Ideal channel on a classical input `x`: if `x_A` equals the pattern
  `a` (or its complement `ā`) the output is `x` w.p. cos²θ and `x ⊕ 1_A` w.p. sin²θ; any other
  `x_A` is left unchanged. So the ideal chain is a classical Markov chain with ONE binary
  "did the transition fire" variable per shot per segment.
- Noisy channel (paper App. B): exact density-matrix simulation of the synthesized circuit on
  `|A|+2` qubits (2 unmeasured MCX ancillas) under depolarizing noise p1=3.5e-4·λ, p2=8.75e-3·λ,
  then independent readout flips p_ro=1e-2·λ on all n bits. `P(y|x) = T_t(y_A|x_A) ∏_{i∉A} R(y_i|x_i)`.
- Soft-edge K=3 GCP: |A|=2, C = one-hot rows only; hard-edge K=3: |A| = 2+2·deg(u) (6–8),
  edge rows with slack in C; "KV" suite: |A| up to 10–12.
- Existing boundary policies are history-free: they see only the measured `y` (plus C, b):
  `purify` (discard infeasible), `SUTURE_C` (min-Hamming repair inside the suspect set, uniform
  tie-break), `SUTURE_G` (soft-edge: min-conflict colour choice; reads graph adjacency),
  controls `purify_restart`, `purify_last`, `rec_uniform`, coset-uniform, and A0 = junk bits fed
  to the decoder (contamination screen).
- Key files: `suture/lib/repair_generic.py`, `suture/lib/gcp_gonogo_lib.py`,
  `suture/experiments/remote/remote_scale_campaign.py` (soft ladder, channels inside
  `suture/packs/scale_bundle.pkl`), `suture/experiments/run_hard_ladder.py` (hard ladder,
  channels inside `hard_ladder_bundle.pkl`), `suture/experiments/remote/remote_bench10.py` and
  `remote_build_channels.py` (KV suite; channels must be rebuilt with qiskit-aer),
  circuit synthesis `suture/experiments/remote/hdi_decompose.py::driver_component`.

## Why the trajectory is lost (hypothesis to test)
A history-free decoder treats every bit as equally suspect. A readout flip on a spectator bit
(untouched by the transition) creates a weight-0 or weight-2 one-hot block; SUTURE_C then picks
uniformly among K (or 2) colours, so it restores the true colour only with prob. 1/3 (or 1/2).
With n·p_ro·λ ≈ 0.7 spectator flips per shot at 72 qubits and λ=1, the register performs a
random walk on the feasible set; SUTURE_G replaces that by a min-conflict local search, which is
"classical solving", not the trained quantum trajectory.

## Candidate design (to be attacked and improved)
Treat each boundary like a QEC round with a reference frame:
1. **Space-time detectors.** The runtime prepared the seed `x` itself, so it is known per shot.
   Detectors: `y_i ⊕ x_i` for spectators (deterministically 0 without noise); on the active set,
   `y_A ⊕ x_A ∈ {0…0, 1…1}` without noise, so |A|−1 relative parities are detectors and ONE bit
   (fired / not fired) is the "logical observable" `L`. Constraint rows `C y = b` are implied.
2. **DEM map (offline, from the circuit-noise model).** For each segment and live input pattern,
   density-matrix-simulate the transition circuit at θ=0 ("stay") and θ=π/2 ("fire") to get the
   error-pattern tables `P(e_A | L)`, plus per-bit readout mechanisms. No use of the trained θ.
3. **Decoder.** Exact maximum-likelihood over the 2 logical classes (table lookup); spectators
   are pinned to the seed. Output is always `x` or `x ⊕ 1_A`: feasible by construction, so the
   chain cannot die, and every register state lies on the ideal chain's support.
4. **Distribution-preserving variant.** Estimate the firing probability π_t from the batch by
   EM (mixture `(1−π) P(y|stay) + π P(y|fire)`; this is iterative Bayesian unfolding) and sample
   `L` from the posterior instead of argmax, so ambiguous shots do not bias the register.
5. **Soft output.** Posterior confidence per shot → reliability-weighted resampling
   ("soft purification"): a single policy that reduces to purification at low noise and to
   repair when no clean shot exists.
6. Optional: measure the 2 MCX ancillas as flag detectors; multi-transition segments where the
   logical space is 2^k and a real decoder (BP+OSD / most-likely-error search) is needed;
   a history-free DEM-weighted decoder (weights from the active set) as an intermediate tier.

## Attribution rules that must survive (from the paper, Sec. 3.4/4.1)
- Decoders must not read the objective. New rule needed here: they must not read the trained
  angle θ_t either — a decoder that knows cos²θ can ignore the device and classically simulate
  the chain. A "classical twin" arm (samples L ~ Bernoulli(sin²θ), no device) is a skyline that
  is contaminated by design.
- A0 control for every new decoder: feed junk bits; the trajectory must NOT be reproduced.
- Categorical endpoints (optimum sampled, proper colouring seen) count only raw measured
  bitstrings; register-level quality (ARG) is a hybrid-system metric.
- Endpoints: survival (liveness); trajectory fidelity = distance between the policy's register
  distribution and the exact noise-free register distribution at each segment; final ARG /
  optimum probability vs the noise-free chain; measured-level optimum sampling.
