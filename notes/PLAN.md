# Plan and pre-specified criteria (written 2026-12-02, before any new-decoder run)

## Diagnosis so far (E0/E1, done)
- The harness reproduces the published soft-ladder campaign (`scale_gcp.csv`): same survival
  pattern in every cell, register conflicts within seed noise.
- With the shipped angles the soft ladder's noise-free chain is an almost uniform mixing chain
  (sin^2(theta) = 0.5 on most transitions). Its exact final expected conflicts are ~E/3
  (26.8 at 120 q, 21.4 at 96 q, 16.1 at 72 q). Purify and SUTURE_C sit at that value; SUTURE_G
  is lower only because its min-conflict rule is a classical local search.
  => "No trajectory to the optimum" has two separate causes that must be separated:
     (1) training gap: the ideal chain itself does not go to the optimum;
     (2) decoding gap: the boundary policy does not keep the register on the ideal chain.

## Method ladder (each tier adds one piece of information)
| arm | reads | idea |
|---|---|---|
| purify | y, C, b | discard infeasible (Rasengan) |
| suture_c | y, C, b | min-Hamming repair, uniform ties (paper) |
| suture_g | y, C, b, G | min-conflict repair (paper, soft-edge only) |
| st_pin | + seed x, u_t | space-time detectors: spectators and non-live shots pinned to the seed; active block accepted if it is x_A or its complement, coin flip otherwise |
| st_ml | + DEM | per-shot maximum likelihood over {stay, fire} from the pre-built DEM tables |
| st_em | + batch | MLE of the firing probability from the S shots (empirical-Bayes prior), posterior sampling |
| st_emq | + batch | same prior, quota allocation by posterior rank (low variance) |
| junk_* | — | A0: decoder fed uniform random bits |
| twin | theta | classical simulation of the noise-free chain (skyline, contaminated by design) |

The DEM = density-matrix channels of each transition circuit at theta=0 ("stay") and
theta=pi/2 ("fire") under the circuit-noise model, pushed through the readout model. No
decoder reads the objective or the trained angle.

## Experiments
- E2 soft-edge ladder 24-120 q with chains retrained to a deterministic path to a proper
  colouring (exact coordinate descent on the noise-free chain; same chain for every arm).
- E3 chains with genuinely stochastic transitions (KV suite, paper-trained angles): does the
  register follow the ideal *distribution*?  Includes the low-noise regime where the paper
  found purification better than repair.
- E4 hard-edge ladder (|A| = 6-8, 122-302 CX per transition).
- E5 robustness: decoder DEM built at the wrong noise scale; shot budget; resampling rule.

## Success criteria (fixed before running E2-E5)
- C1 liveness: 12/12 chains complete in every cell of lam in {0.5,1,2,4,8,16} x all sizes.
- C2 trajectory: on deterministic trained chains the final on-trajectory fraction (share of
  register shots equal to the noise-free final state) has median >= 0.9 for lam <= 4 at every
  size, and beats purify, SUTURE_C and SUTURE_G in paired sign tests (Holm over the lam grid).
  On stochastic chains: seed-pooled TV to the exact ideal distribution within 2x the lam=0
  sampling floor for lam <= 4.
- C3 optimum: register-level optimum fraction >= 0.9 x the noise-free value for lam <= 4;
  measurement-level optimum sampling (raw measured bitstrings only) never loses a paired seed
  to any baseline.
- C4 attribution: the junk-fed version of the winning decoder has on-trajectory fraction < 0.1
  on trained chains (the device measurements, not the decoder, carry the trajectory).
- C5 robustness: C2 still holds when the decoder's DEM is built at lam/2 and 2*lam.
A criterion that fails is reported as failed; the method is then revised and re-tested on
fresh seeds.
