# DEM-referenced trajectory decoder for SUTURE

Follow-up experiments to SUTURE (arXiv:2609.13935): a boundary decoder meant to keep a
segmented Rasengan chain alive and on its noise-free trajectory at the same time. The decoder
uses the seed the runtime prepared for each shot and a detector error model built in advance
from the circuit-noise model. It reads neither the trained angles nor the objective.

Start with [REPORT.md](REPORT.md): diagnosis, method, results, limits, and what the results do
not show. In short, the scope of the result is:

- Simulation only, under the SUTURE paper's noise model, and the decoder's error model comes
  from that same model. Nothing was run on hardware.
- It works inside a decodable range that shrinks with the size of the transition circuit, and
  it fails when the error model understates the noise.
- Liveness holds by construction for any seed-referenced policy, so it is not evidence; the
  on-path fraction and the controls are.
- With one transition per segment the noise-free chain is classically simulable, and the
  comparison with the history-free SUTURE decoders is not like for like, because this decoder
  reads the seed.

## Relation to `main`

This branch has its own history and does not contain the SUTURE sources. They are pinned as a
git submodule (`third_party/SUTURE`, commit `c843c5a` of `main`, unmodified). The code imports
the paper's decoders, circuit synthesis and instance packs from there.

## Setup

```bash
git clone --recurse-submodules -b dem-trajectory-decoder https://github.com/QCL-PKNU/SUTURE.git suture_dem_trajectory
```

```bash
cd suture_dem_trajectory && python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Python 3.12 is needed (qiskit-aer 0.15.1). The results were produced with numpy 2.5.2,
pandas 3.0.5, scipy 1.18.1 and matplotlib 3.11.1. All commands below run from the repository
root.

## Quick check

Runs the retrained 24-qubit soft-edge chain at noise scales 1 and 4 with purification,
SUTURE_C, the final decoder (`st_hbmas`) and its junk-fed control. It builds the channel tables
it needs first and takes a few seconds.

```bash
.venv/bin/python experiments/run_grid.py --family soft --chain det --instances gcp_v8 --lams 1,4 --seeds 4 --shots 64 --arms purify,suture_c,st_hbmas,junk_st_hbmas --resample keep --store results/channels_quick.pkl --out results/quick --workers 4
```

The output `results/quick.csv` has one row per chain; `on_path_final` is the fraction of the
final register on the noise-free path and `survived` is liveness.

## Layout

- `src/trajlib.py` — instances, channels, DEM tables, decoders, chain runner, exact trainers.
- `src/chanbuild.py` — transition-circuit channels and reference tables (qiskit-aer).
- `experiments/run_grid.py` — experiment grid (instances × noise × seeds × arms → CSV).
- `experiments/build_channels.py` — channel tables for the larger families.
- `experiments/soft_runs.sh`, `experiments/local_e5.sh`, `experiments/server_jobs4.sh` — the
  command line of every run in `results/` except the two named below. `soft_runs.sh` was
  reconstructed from the result files and each line checked to reproduce the committed rows
  exactly on a subset. `server_jobs.sh`, `server_jobs2.sh`, `server_jobs3.sh` and
  `local_fam.sh` are earlier job chains kept as a record; their outputs are not in `results/`.
- `experiments/analyze.py`, `pooled.py`, `dose_response.py`, `decodability.py`,
  `fam_summary.py`, `summarize.py`, `plots.py` — statistics and figures.
  `e0_validate_builder.py`, `e1_baseline_soft.py` and `inspect_bundles*.py` are the first
  diagnosis scripts.
- `results/` — one CSV per run. `e1_baseline_soft.csv` is written by `e1_baseline_soft.py`.
  `e2_soft_det_iter1.csv` is the output of the first code revision (the decoder version that
  failed the pre-set criterion) and is not reproduced by the current library.
- `figs/` — the six report figures.
- `notes/` — `PLAN.md` holds the success criteria, written before the new decoders were run;
  see `notes/README.md` for the rest.
- `verify/` — independent re-derivation, re-implementation and code-audit scripts. They ran on
  the library before the final `st_hbmas` mode was added.

## Figures and statistics

```bash
.venv/bin/python experiments/plots.py diagnosis
```

```bash
.venv/bin/python experiments/plots.py soft_det results/e7_soft_det_confirm_multi st_hbma
```

```bash
.venv/bin/python experiments/plots.py families results/e6_fam_s1024_keep st_hbmas 1024
```

```bash
.venv/bin/python experiments/plots.py limits
```

```bash
.venv/bin/python experiments/analyze.py results/e7_soft_det_confirm_multi.csv st_hbma purify,suture_c,suture_g on_path_final
```

```bash
.venv/bin/python experiments/fam_summary.py results/e6_fam_s1024_keep.csv
```

These six run from the CSVs. Figures 3 and 4 need files that are not in git:

- Figure 3: `plots.py trace results/e7_soft_det_confirm_multi st_hbma results/e7_soft_det_confirm_multi`
  needs `results/e7_soft_det_confirm_multi.traces.pkl`.
- Figure 4: `plots.py attribution` needs `results/dose_response.pkl`, which
  `experiments/dose_response.py` writes from the trace pickles of the three `e3_soft_*` runs.
- `pooled.py <prefix>` needs `<prefix>.traces.pkl`, and `decodability.py` takes channel tables
  as arguments (`results/channels_*.pkl`).

## Not in git

The per-run trace pickles (`results/*.traces.pkl`, 356 MB), `results/dose_response.pkl` and the
channel tables (`results/channels_*.pkl`) are left out. Re-running a grid with `run_grid.py`
(command lines in `experiments/soft_runs.sh` and the job scripts) rewrites its traces next to
the CSV. Rows come back in a different order from run to run; the values are the same.

The scripts in `verify/` read `results/channels_soft.pkl`. Build it first:

```bash
.venv/bin/python experiments/build_channels.py --family soft --chain paper --lams 0.5,1,2,4,8,16 --dem-lams 0.25,0.5,1,2,4,8,16,32 --store results/channels_soft.pkl
```

```bash
.venv/bin/python experiments/build_channels.py --family soft --chain det --lams 0.5,1,2,4,8,16 --dem-lams 0.25,0.5,1,2,4,8,16,32 --store results/channels_soft.pkl
```
