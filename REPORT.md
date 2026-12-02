# Keeping a segmented chain alive *and* on its trajectory: a DEM-referenced consensus decoder for SUTURE

Experiment report, 2 December 2026. Simulation only (the SUTURE paper's exact factorized-channel
model). No QPU job was submitted.

## 1. Bottom line

1. **Why SUTURE loses the trajectory.** SUTURE's decoders see only the measured string `y`.
   They cannot tell which bit was flipped inside a one-hot block, so each repair is a coin toss
   among feasible neighbours. Under noise the register diffuses toward the uniform distribution
   over the feasible set. In the published KV campaign the mean cost of the SUTURE_C register
   at noise scale 2 is within 9% of that of the uniform distribution in all 16 packs (Fig. 1b).
2. **Two further gaps sit underneath.** In most shipped packs the *noise-free* chain itself does
   not go to the optimum: the soft-edge ladder is essentially untrained (final conflicts = |E|/3,
   a random colouring), and in the KV and hard-edge packs the chain can reach only 1–15 states,
   usually without the optimum. Several "repair beats purification" results in the paper come
   from noise pushing the register out of a frozen, poor seed.
3. **The fix.** A boundary decoder that uses what the runtime already knows — the seed it
   prepared for each shot and which transition it ran — plus a pre-built detector error model
   (DEM) of the transition circuit, and decides *one* quantity per segment by consensus over
   the batch: did the transition fire. Output is always the seed or the seed with the
   transition applied, so the chain cannot die and never leaves the noise-free chain's support.
4. **Result on trained chains (fresh seeds).** On the 24–120-qubit soft-edge
   ladder with chains trained to a proper colouring, the decoder keeps on average 96–100% of
   the register on the noise-free path at every size up to noise scale 4 and 89–95% at noise
   scale 8. Per chain the outcome is nearly all-or-nothing: 0–8% of chains lose the path at
   noise ≤ 2, 0–7% at noise 4, 10–25% at noise 8. SUTURE_C and SUTURE_G keep at most 1% of the
   register on the path at 72 qubits and above at every noise scale; purification keeps 31% at
   noise 0.5 and 8% at noise 1 at 120 qubits, nothing from noise 2.
5. **Result on the paper's own trained packs.** On the 11 FLP / KPP / SCP packs whose published
   chain reaches the optimum without noise, at the paper's shot budget (S = 1,024) and noise
   scale 1, the decoder holds 94–100% of the final register at the optimum on every pack. The
   published campaign has 1–25% for SUTURE_C and 8–67% for purification on the same packs. On
   one of the eleven (`flp_3x5_e0`) the seed is already an optimum and doing nothing scores
   100%, so ten packs are informative.
   Up to noise scale 4 it stays at 96–100% on the five packs with 4-qubit transitions; on the
   six packs with 8-qubit transitions it drops to 13–84% at noise 2, as the decodability rule
   in 4.5 predicts.
6. **Attribution holds.** The decoder never reads the trained angle or the objective. Fed junk
   bits it stays at 0% on-path. Its batch estimate of each transition's firing probability
   tracks the hidden `sin²θ` with slope 1.00 (device data) versus 0.00 (junk).
7. **Limits.** It needs a DEM that does not understate the noise (assuming half the true noise
   costs 15–65% of the optimum share on the paper's family packs and breaks the soft ladder
   from noise scale 2; twice the true noise is harmless wherever the matched DEM works, but on
   the 8-qubit packs at noise 2 it lowers the optimum share from 0.66 to 0.38; a model-free DEM
   from calibration shots was tested on the soft ladder only), enough shots per batch, and a
   transition circuit that still carries
   information: for active sets of 6–8 qubits (122–302 CX) the measurement stops
   distinguishing "fired" from "stayed" at noise scale 2–4, and no decoder can recover that.
8. **A caveat that matters for the paper.** With one transition per segment the noise-free
   chain is a classical Markov chain, and the best-trained chain is deterministic. The decoder
   is then error-corrected readout of a classically simulable process. The claim this supports
   is "the runtime reproduces the trained chain under noise", not a quantum advantage.

## 2. Diagnosis: three gaps, not one

| Gap | What it is | Evidence |
|---|---|---|
| Reachability | the transition set cannot connect the seed to the optimum | KV packs: 1–15 reachable states of 12–1280 feasible; optimum reachable in 2 of 16. Hard-edge ladder: 1, 1, 2, 4 reachable colourings at v = 8, 10, 12, 14 |
| Training | the angles do not steer the chain to the best reachable state | soft ladder: most `sin²θ` = 0.5; exact noise-free final conflicts 16.1 / 21.4 / 26.8 at 72 / 96 / 120 q = \|E\|/3 |
| Decoding | the boundary policy does not keep the register on the noise-free chain | published KV: SUTURE_C ARG at noise 2 is within 9% of the uniform-over-F ARG in every pack (14 of 16 within 5%) |

![Diagnosis](figs/fig1_diagnosis.png)

*Fig. 1. (a) With the shipped angles, the noise-free chain, purification and SUTURE_C all end
at a random colouring; only SUTURE_G is lower, through its min-conflict rule. (b) Published KV
results: each triangle is SUTURE_C's final-register ARG at noise scale 2; all lie on the
diagonal, i.e. the register has the mean cost of a uniform draw from the feasible set (its
share at the optimum still differs from uniform in some packs). Squares are the same chains
without noise: where a square is above the diagonal the noise-free chain is stuck at a poor
seed and "repair wins"; where it is below, repair destroyed a trained chain.*

The harness in this repository reproduces the published numbers: the exact noise-free ARG matches the published
noise-0 ARG to three decimals in all 16 KV packs, and the soft-ladder arms match the published
`third_party/SUTURE/suture/results/scale_gcp.csv` cell by cell within seed noise.

A consequence worth stating in the paper: with one transition per segment the expected cost is
multilinear in `p_t = sin²θ_t`, so its minimum over all angles is attained by a deterministic
chain, and exact training is a reachability problem (`train_dp` solves it by dynamic
programming). COBYLA from π/4 does not find it.

## 3. Method

Per segment `t` the runtime knows the seed `x` of every shot, the transition vector `u_t` and
its active set `A`. A shot is *live* if `x_A` is the pattern the transition acts on (or its
complement); the noise-free output is then `x` ("stay") or `x ⊕ 1_A` ("fire"); for any other
shot it is `x`.

- **Space-time detectors.** Spectator bits and non-live shots are pinned to the seed. On a live
  shot the only unknown is one bit, `L` = fired.
- **DEM (built once, offline).** Density-matrix simulation of the transition circuit at θ = 0
  and θ = π/2 under the circuit-noise model, pushed through the readout model, gives two tables
  `P(y_A | stay)` and `P(y_A | fire)` per input pattern. Neither uses the trained angle. For
  the 2-qubit soft-edge transition the true channel at any angle is a mixture of these two
  tables to within 2.4·10⁻⁴ total variation. A model-free variant fills the same tables with
  histograms of calibration shots.
- **Consensus.** The firing probability `π_t` is shared by all live shots of the batch. The
  decoder computes its exact maximum-likelihood estimate from the S shots, then chooses among
  three hypotheses — never fires, always fires, stochastic — by their evidence (the stochastic
  one integrates the likelihood over `π`). The prior over the three hypotheses is learned from
  the earlier segments of the same chain. Each live shot's `L` is then drawn from its posterior.

Arms: `st_pin` (seed only), `st_ml` (per-shot maximum likelihood), `st_em` (batch estimate, no
hypothesis test), `st_bma` (fixed hypothesis prior), `st_hbma` (learned prior over all three
hypotheses), **`st_hbmas` (final: learned prior that can favour "deterministic" over
"stochastic" but never "stay" over "fire")**. Controls: junk-fed
decoder (A0), `coin` (fires live shots with probability ½, ignores the device), `st_hold`
(never fires), `twin_dev` (classical simulation with the true angle: a skyline that is
contaminated by design).

How it got here: the first version (`st_em`, `st_emq`) failed the pre-set trajectory criterion
(median on-path 0.54 at 120 q, noise 1). The cause was estimation noise near `π` = 0 or 1
letting a few wrong shots through at every segment. The hypothesis test fixed the median but
10–27% of 120-qubit runs still lost the path; the learned prior cut that to a few percent.
An independent audit then pointed out that the learned prior could also lean toward "stay";
the symmetric version removes that and performs the same, so it is the final decoder. Each
revision was tested on fresh seeds.

## 4. Results

### 4.1 Trained soft-edge ladder, 24–120 qubits

Chains retrained to a deterministic path ending in a proper colouring (same chain for every
arm), S = 64, 16 graphs, register redrawn multinomially after each segment as in the released
SUTURE code. Two confirmatory runs on fresh seeds: seeds 500–511 with the paper's policies, the
controls and `st_hbma` (`results/e7_soft_det_confirm_multi.csv`; figures and paired tests), and
seeds 800–823 with `st_hbma`, the final `st_hbmas` and controls
(`results/e8_soft_det_hbmas.csv`; 72 chains per cell at 36 qubits and above; table). `st_hbmas`
was added between the two runs, so it has no paired comparison with the paper's policies on
the same seeds. `results/e7_soft_det_confirm_keep.csv` repeats the first run with identity
seeding (Definition 2 of the paper) and is not used for the numbers below.

![Trained ladder](figs/fig2_soft_trained.png)

*Fig. 2. Top: mean share of the final register on the noise-free path. Bottom: runs in which a
proper colouring appears in the raw device output. "DEM consensus" here is `st_hbma`; the final
`st_hbmas` is statistically indistinguishable from it (paired on seeds 800–823, noise ≤ 4:
54 wins, 52 losses in 1,536 pairs).*

| 120 qubits, `st_hbmas` | noise 0.5 | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| on-path, mean | 1.00 | 0.98 | 0.98 | 0.96 | 0.89 | 0.31 |
| chains that lose the path (on-path < 0.9) | 0% | 3% | 3% | 7% | 14% | 82% |
| on-path, mean — fixed-prior `st_bma` | 0.89 | 0.89 | 0.90 | 0.73 | 0.46 | 0.02 |
| on-path, mean — junk-fed / coin controls | 0 | 0 | 0 | 0 | 0 | 0 |
| on-path, mean — purify / SUTURE_C / SUTURE_G (seeds 500–511) | 0.31 / 0 / 0 | 0.08 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| chains completed — decoder / purify | 100% / 100% | 100% / 100% | 100% / 58% | 100% / 0% | 100% / 0% | 100% / 0% |

Over all sizes the final decoder's mean on-path share is 0.96–1.00 for noise ≤ 4 and 0.89–0.95
at noise 8. Because the register of a deterministic chain is 64 copies of one state and each
segment is one batch decision, a chain either stays on the path or leaves it; medians are 1.00
throughout and hide the failures, so means and failure rates are the honest summary. An
independent re-implementation of the previous version `st_hbma`, run with 2,000 seeds on a
72-qubit instance, found 2.1% of chains below 0.9 at noise 2 and 5.5% at noise 4 (2.5% and
6.4% below 1.0).

Paired sign tests on the on-path share (`st_hbma`, seeds 500–511, instance–seed pairs, Holm over
the noise grid within each size): the decoder beats purification, SUTURE_C and SUTURE_G in 36 of 36
cells, with 3, 0 and 0 losses in about 1,100 pairs each. A dead purification chain is scored
as 0, so against purification part of the win is survival.

A proper colouring appears in the raw device output in 97–100% of runs up to noise 4 at 120
qubits with `st_hbma` (seeds 500–511) and in 100% with `st_hbmas` (seeds 800–823); the paper's
policies give purify 44% / 3% / 0%, SUTURE_G 3% / 17% / 11%, SUTURE_C 0% at noise 1 / 2 / 4. This
endpoint needs care: once the register holds the optimum, the device re-reads a state the
decoder prepared, so it shows that the register is at the optimum and can be read out, not
where the optimum came from. At 24–36 qubits even no-device controls reach it by chance; at
72 qubits and above they do not (coin and hold controls: 0%).

![Trace](figs/fig3_trace.png)

*Fig. 3. Share of the register on the noise-free path along the chain, 120 qubits. "DEM
consensus" is `st_hbma` (seeds 500–511).*

### 4.2 Attribution

![Attribution](figs/fig4_attribution.png)

*Fig. 4. (a) The decoder's batch estimate against the hidden firing probability, pooled over
soft-ladder chains with angles the decoder never sees. (b) Drift of the register cost on a
stochastic chain (`sin²θ` ∈ {0.1, 0.9}), 120 qubits; "DEM consensus" is `st_hbma`.*

- Hidden-angle dose-response: slope 1.000 / 0.998 / 0.989 / 0.970 at noise 0.5 / 1 / 4 / 8 from
  device data; slope 0.00, intercept 0.50 from junk.
- Junk-fed decoder, `coin` and `st_hold`: 0% on-path in every cell of the trained ladder.
- Stochastic chains: `st_em` stays at the sampling floor at every noise scale (relative cost
  bias ≤ 0.05). `st_hbma` is within 0.09 up to noise 4 at S = 64 but drifts toward the
  deterministic path at noise 8 (−0.22 to −0.28); with S = 256 the drift at noise 8 is 0.03–0.04
  at 72 and 120 qubits and 0.09 at 36 qubits. The final `st_hbmas` on the same chains (seeds
  800–823, S = 64, `results/e8_soft_mix_hbmas.csv`) behaves alike: within 0.12 up to noise 4,
  which is also the scatter of the classical-twin reference at 24 seeds, and −0.12 to −0.21 at
  noise 8. SUTURE_C sits with the junk control (+0.6).
- On the paper's untrained soft angles every policy except SUTURE_G is at the sampling floor,
  including the junk control: when the noise-free chain is a coin-flip chain there is no
  trajectory whose preservation can be attributed to the device.

### 4.3 Paper-trained family packs (FLP, KPP, SCP)

These 27 packs keep the paper's chains and the paper's trained angles; nothing is retrained.
The noise-free chain computed here reproduces each pack's stored trained cost. Eleven packs reach the optimum
with probability ≥ 0.85 without noise ("Tier A"); the rest are partly trained or stochastic.
Seeds 500–511, identity seeding when all S shots return (the paper's Definition 2).

![Families](figs/fig5_families.png)

*Fig. 5. Each point is one pack: share of the final register at the optimum against the same
quantity for the noise-free chain (diagonal = trajectory preserved), S = 1,024. SUTURE_C points
are the published campaign (`third_party/SUTURE/suture/results/families_eval_sweep.csv`); the other arms are from this study.*

Share of the final register at the optimum, Tier A, S = 1,024 (noise-free value 0.88–1.00):

| pack (largest active set) | ours, noise 1 | 2 | 4 | published SUTURE_C, noise 1 | 2 | 4 | published purify, noise 1 | 2 | 4 |
|---|---|---|---|---|---|---|---|---|---|
| scp_7s5e_e0 (4) | 1.00 | 1.00 | 0.97 | 0.12 | 0.09 | 0.09 | 0.61 | 0.38 | 0.16 |
| scp_7s5e_e1 (4) | 1.00 | 1.00 | 0.98 | 0.02 | 0.01 | 0.00 | 0.38 | 0.12 | 0.01 |
| kpp_p8b4_e0 (4) | 1.00 | 1.00 | 0.96 | 0.25 | 0.25 | 0.25 | 0.67 | 0.41 | 0.25 |
| kpp_p8b4_e1 (4) | 0.99 | 1.00 | 0.97 | 0.24 | 0.25 | 0.24 | 0.62 | 0.45 | 0.29 |
| kpp_p8b4_e2 (4) | 0.96 | 0.98 | 0.96 | 0.18 | 0.16 | 0.16 | 0.54 | 0.28 | 0.24 |
| flp_3x3_e0 (8) | 1.00 | 0.77 | 0.34 | 0.04 | 0.05 | 0.05 | 0.14 | 0.07 | 0.00 |
| flp_3x3_e1 (8) | 1.00 | 0.82 | 0.08 | 0.04 | 0.04 | 0.06 | 0.10 | 0.03 | 0.00 |
| flp_3x3_e2 (8) | 1.00 | 0.84 | 0.42 | 0.11 | 0.09 | 0.07 | 0.15 | 0.06 | 0.03 |
| flp_3x4_e0 (8) | 0.94 | 0.54 | 0.28 | 0.01 | 0.01 | 0.01 | 0.08 | 0.02 | 0.04 |
| flp_3x5_e0 (8) | 0.95 | 0.13 | 0.03 | 0.01 | 0.01 | 0.01 | 0.08 | 0.03 | 0.12 |
| flp_3x5_e1 (8) | 1.00 | 0.84 | 0.27 | 0.01 | 0.01 | 0.01 | 0.17 | 0.00 | 0.08 |

- Against purification run in the same harness (paired sign tests on the optimum share, Holm
  over the noise grid): 60 wins / 0 losses at every noise scale for the 4-qubit packs; 72/0,
  72/0, 56/8 and 30/4 at noise 0.5 / 1 / 2 / 4 for the 8-qubit packs.
- The paper's SUTURE_C re-run in this harness on the eight smallest Tier-A packs (S = 64; its
  repair routine is too slow for the larger ones) gives an optimum share of 0.04–0.36 (family means; 0.00–0.48 per pack)
  at every noise scale. Paired against it the decoder has 96 wins / 0 losses at noise 0.5, 95 / 0 at
  noise 1, 73 / 14 at noise 2 and 65 / 15 at noise 4; the losses are on the 8-qubit FLP packs
  outside the decodable range.
- Controls on Tier A at S = 1,024, family means: coin 0.02–0.24, junk-fed decoder 0.03–0.26,
  hold 0–0.17 (the KPP feasible sets are small enough for a random walk to sit on an optimum a
  quarter of the time). Per pack, coin and junk stay at or below 0.30. The hold control is 0.00
  on ten packs and 1.00 on `flp_3x5_e0`: there the seed is already an optimum and the trained
  chain leaves it 12% of the time, so doing nothing beats every decoder and that pack is not
  evidence for this one.
- With S = 64 the working range shrinks as the decodability rule predicts: 4-qubit packs
  0.98 / 0.99 / 0.95 / 0.70 at noise 0.5 / 1 / 2 / 4, 8-qubit packs 0.95 / 0.73 / 0.25 / 0.11.
  Outside that range the decoder is no better than the coin control, and at noise 4 with
  S = 64 it is worse (13 wins, 51 losses on the 8-qubit packs): when the measurement carries no
  information the decoder holds the register still while a random walk at least moves.
- On the 16 packs that are not Tier A, Fig. 5 shows the same thing from the other side: at
  noise 1 the register's optimum share equals the noise-free chain's value whatever that value
  is (0.07, 0.26, 0.45, 0.55, ...). The decoder reproduces the trained chain; it does not
  improve it.
- Liveness: every seed-referenced arm completes every chain; purification completes 25% of the
  FLP chains at noise 2 and none at noise 4 (S = 64).

### 4.4 KV suite with the paper's chains and angles

Eleven KV packs (15–32 qubits, 4–8-qubit transitions; the chains reach 4–15 states). The
target here is the noise-free chain itself, whatever it does. Relative deviation of the final
register cost from the noise-free cost, mean over packs:

| S = 1,024 | noise 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|
| DEM consensus (`st_hbmas`) | 0.4% | 0.4% | 1.3% | 9% |
| batch MLE only (`st_em`) | 2% | 4% | 8% | 25% |
| per-shot maximum likelihood (`st_ml`) | 41% | 53% | 59% | 61% |
| purify | 28% | 44% | 55% | 74% |
| coin / junk-fed decoder | 61% | 61% | 61% | 61% |

With S = 64 the decoder's deviation is 1.5% / 2.7% / 10% / 41%. On the two packs whose chain
reaches the optimum (`kv_v3e2_c1`, `c2`) its optimum share at S = 1,024 is 1.00 / 1.00 / 0.99 /
1.00, against 0.72 / 0.54 / 0.39 / 0.27 for purification and 0.30 for the coin control. The
published SUTURE_C result on those two packs at noise 2 is the uniform-over-F cost (ARG 3.1 and
0.70 where the noise-free chain has 0).

The hard-edge ladder was not run: its noise-free chain is frozen at the seed (1–4 reachable
colourings, all with the seed's cost), so there is no trajectory to test.

### 4.5 Limits

![Limits](figs/fig6_limits.png)

*Fig. 6. Soft ladder, mean on-path fraction at 120 qubits: (a) shots per segment, (b) decoder DEM built at
the wrong noise scale. "DEM consensus" is `st_hbma`.*

- **Shots (soft ladder, `st_hbma`).** S = 16 holds the path up to noise 2 (0.92–0.98), S = 64 up to noise 4–8,
  S = 256 up to noise 8 (1.00) and mostly at 16 (0.88).
- **Wrong noise scale** (soft ladder: `st_hbma`; family packs: `st_hbmas`). Assuming twice the
  true noise costs nothing wherever the matched DEM works: the soft ladder, the 4-qubit family
  packs at every noise scale, and the 8-qubit FLP packs at noise 0.5–1 (1.00 against 0.98). At
  the edge of the decodable range it does cost: on the 8-qubit FLP packs at noise 2 the optimum
  share falls from 0.66 to 0.38.
  Assuming half breaks the decoder: on the soft ladder from noise 2 (0.69 at noise 2, 0.22 at
  noise 4, 120 q); on the paper's 4-qubit family packs at S = 1,024 already at noise 0.5
  (optimum share 0.85 / 0.74 / 0.56 / 0.35 at noise 0.5 / 1 / 2 / 4, against 0.97–1.00 with
  the matched DEM and 1.00 with a DEM at twice the noise). Leakage the DEM does not expect is
  read as genuine partial firing, and with many shots the misfit is statistically decisive.
  This is the main practical risk on hardware: the DEM must not understate leakage, and an
  inflated DEM is the safer choice inside the decodable range.
- **Model-free DEM** (`st_hbma`, `results/e5_soft_det_empirical_dem.csv`). Tables estimated from 2,000 (300) calibration shots per reference
  circuit, with a readout asymmetry the decoder is not told about, give mean on-path
  0.97–1.00 (0.92–0.98) up to noise 4 at 120 q.
- **Larger transitions: a pre-execution decodability rule.** From the two DEM tables alone one
  can compute how many live shots a segment needs before "never fires" and "always fires" are
  told apart with 1% error (ln 100 divided by the Chernoff information of the two tables,
  readout included; `experiments/decodability.py`):

  | active set (CX count) | noise 0.5 | 1 | 2 | 4 | 8 |
  |---|---|---|---|---|---|
  | 2 (6 CX) | 3 | 4 | 6 | 9 | 19 |
  | 4 (54 CX) | 7 | 12 | 30 | 145 | 3,502 |
  | 6 (122 CX) | 12 | 30 | 146 | 3,169 | 2·10⁶ |
  | 8 (302 CX) | 40 | 241 | 7,061 | 1.8·10⁶ | — |

  With S = 64 this predicts the working range: active set 2 up to noise 8, 4 up to noise 2,
  6 up to noise 1, 8 only at noise 0.5. Beyond it the device output no longer depends on
  whether the transition fired, and no decoder can recover the trajectory. This is a
  compile-time answer to where repair can be deployed, which the paper leaves open.

## 5. Pre-set criteria (fixed in `notes/PLAN.md` before the new decoders were run)

| | Criterion | Outcome |
|---|---|---|
| C1 | all chains complete in every cell | **met** (100%) |
| C2 | trained chains: median on-path ≥ 0.9 for noise ≤ 4 at every size, beating the three paper policies in Holm-corrected paired tests | **met** by `st_hbma` (median 1.00; paired tests 36/36 cells, seeds 500–511). The final `st_hbmas` meets the median part on seeds 800–823 (median 1.00, mean 0.96–1.00, 0–8% of chains fail) but was not run against the paper policies on the same seeds. The median is a lenient statistic here. The first decoder version failed it; `st_bma` meets it only on the median |
| C2′ | stochastic chains: pooled distance to the noise-free distribution within 2× the sampling floor for noise ≤ 4 | **met** by `st_em` and `st_hbma`; not evaluated for `st_hbmas` (cost drift only, see 4.2) |
| C3 | optimum fraction ≥ 0.9× noise-free for noise ≤ 4; measured optimum never loses a paired seed to a baseline | first part **met**; second part **not met strictly** (`st_hbma`, seeds 500–511, 1,152 pairs per policy). On the raw measured endpoint the plan names (`hit_opt_seen`): 1 loss to purification (120 qubits, noise 1), 0 to SUTURE_C, 3 to SUTURE_G (one at 120 qubits and noise 4, two at noise 16). On the innovation-level endpoint (`hit_opt_innov`): 1 / 1 / 4 |
| C4 | junk-fed decoder below 0.1 on-path | **met** (0.00) |
| C5 | C2 survives a DEM at half and at twice the true noise | **met at 2× inside the decodable range** (soft ladder, 4-qubit packs; the 8-qubit packs lose optimum share at noise 2), **failed at ½×** (soft ladder and family packs) |

## 6. Independent verification

Three independent review passes, given the claims but not the reasoning behind them, tried to
refute them (verdicts in `notes/verify1_result.json`, code in `verify/`). They ran on the
library as it stood before the final `st_hbmas` mode existed (snapshot
`verify/code_audit/_snapshot_trajlib_cf67b609.py`; `verify/code_audit/run_all.log` is the log of
that snapshot). `st_hbmas` and the unknown-arm check were added in response to their findings
and have not been through the same audit.

- **Diagnosis, re-derived with separate code:** soft-ladder noise-free conflicts 16.06 / 21.36
  / 26.76 against |E|/3 = 16.00 / 21.33 / 26.67; KV reachable sets of 1–15 states with the
  optimum reachable in 2 of 16 packs; published noise-0 ARG equal to the exact chain value in
  all 16 packs; hard-edge reachable sets of 1, 1, 2, 4 colourings, the 54-qubit seed frozen
  even with extra moves. All confirmed. One wording was corrected: SUTURE_C's register matches
  the uniform distribution in mean cost, not in its share at the optimum.
- **Decoder (`st_hbma`), re-implemented from the specification:** numbers agree with the result
  files.
- **Leak audit:** decoder output is bit-identical when the trained angles, the cost function
  and the instance metadata are replaced or poisoned (19,008 comparisons); junk arms never see
  the device output; measured-level endpoints are computed from device output only;
  208 of 208 rows re-run from the result files are bit-identical.
- **Problems found and acted on:** medians hide failed chains (report now leads with means and
  failure rates); measured-optimum endpoints echo the decoder-prepared register (caveat added
  in 4.1); the learned prior could favour "stay" (replaced by the symmetric version); an
  unknown arm name could silently run another decoder (now an error; no result file was
  affected); the hard-edge harness enumerates more input patterns than the published bundle,
  so hard-edge baselines need not match the published CSV.

## 7. What this does not show

- No hardware data. The decoder's tables come from the same noise model that generates the
  data, except in the calibration-shot and readout-asymmetry tests. Crosstalk, idle errors and
  correlated readout are absent from the model.
- "The chain cannot die" is true by construction for any seed-referenced policy, including the
  controls. Liveness is not evidence here; the on-path fraction and the controls are.
- The comparison with SUTURE_C is not like for like: SUTURE_C is history-free by design, and
  the new decoder reads the seed. The fair statement is that the seed is free information the
  history-free design leaves unused.
- Trained chains here are deterministic, hence classically trivial. The stochastic-chain and
  hidden-angle tests show the decoder is not specific to that case.

## 8. Suggested next steps

1. Replace "trajectory-preserving survival" in the paper by a measured quantity (on-path
   fraction, or distance to the exact noise-free chain) and report the noise-free reference for
   every pack; flag packs whose chain is frozen or untrained.
2. Retrain with the exact dynamic-programming trainer and, for KV and hard-edge packs, enlarge
   the transition set so the optimum is reachable.
3. Hardware test (not run in this study): 36–72-qubit soft-edge chain with reference segments
   at θ = 0 and π/2 for the model-free DEM, arms purify / SUTURE_C / SUTURE_G / `st_hbmas`, plus
   hidden angles for the dose-response.
4. Multi-transition segments, where the unknown is several bits per shot and a real decoder
   (BP+OSD or most-likely-error search on the DEM) is needed; not attempted here.

## 9. Where QEC decoders fit, and prior art

With one transition per segment the decoding problem per shot has two classes and at most 2^|A|
syndromes, so the exact maximum-likelihood decision is a table lookup. Matching, BP+OSD or a
most-likely-error search would only approximate that lookup, so none is used. What is taken
from QEC is the structure: detectors defined against a reference frame, a DEM built in advance
from the circuit-noise model, a logical observable separated from the detectors, and
class-level maximum-likelihood decoding. What is not from QEC is the consensus over shots,
which is rate unfolding. A real decoder becomes necessary when a segment holds k transitions
(2^k classes): the candidates found in the literature search are Tesseract
(arXiv:2503.10988), BP+OSD (arXiv:2005.07016), BP+LSD (arXiv:2406.18655) and sparse-blossom
matching for graph-like parts (arXiv:2303.15933), available in `stim`, `pymatching` and `ldpc`.
This code does not use them.

Closest prior art found (identifiers checked against the arXiv pages):
symmetry verification (arXiv:1807.10050), Pauli check sandwiching (arXiv:2206.00215),
spacetime-code error detection (arXiv:2504.15725), iterative Bayesian unfolding of readout
noise (arXiv:1910.01969, arXiv:2210.12284), Hamming-spectrum post-processing (HAMMER,
arXiv:2208.09371), DEM estimation from data (arXiv:2504.14643), soft-output decoding
(arXiv:2405.07433). None combines a seed-referenced frame with batch rate unfolding inside a
measure-and-reprepare optimisation loop; a full novelty search is still owed before any claim.

## 10. Files

- `src/trajlib.py` — instances, channels, DEM, decoders, chain runner, trainers.
- `src/chanbuild.py` — transition-circuit channels and reference tables (qiskit-aer).
- `experiments/run_grid.py` — experiment grid; `analyze.py`, `pooled.py`, `dose_response.py`,
  `plots.py` — statistics and figures. `experiments/soft_runs.sh` and the job scripts record
  the command line of each run.
- `results/` — one CSV per run; `figs/` — figures; `notes/PLAN.md` — criteria fixed before the
  new decoders were run. `results/e2_soft_det_iter1.csv` is the output of the first code
  revision and is not reproduced by the current library.
- `third_party/SUTURE` — the released SUTURE source, unmodified, pinned as a git submodule at
  commit `c843c5a` of the `main` branch.
- `verify/`, `notes/verify1_result.json` — the independent verification code and verdicts.
- Not in git: the per-run trace pickles (`results/*.traces.pkl`, 356 MB) and the channel tables
  (`results/channels_*.pkl`), which `experiments/run_grid.py` and
  `experiments/build_channels.py` rewrite, and `results/dose_response.pkl`, which
  `experiments/dose_response.py` writes from the three `e3_soft_*` trace pickles. See
  `README.md`.
