#!/bin/bash
# W defaults to the worker count of the original run; set W for your machine.
# Fast arms first (no history-free repair); slow repair baseline only on the small Tier-A packs.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
W=${W:-100}
FAST=purify,st_ml,st_em,st_bma,st_hbma,st_hbmas,coin,st_hold,junk_st_hbmas,twin_dev
echo "== fam fast S64"; $PY experiments/run_grid.py --family fam --chain paper --lams 0.5,1,2,4 --seeds 12 --seed0 500 --shots 64 --arms $FAST --resample keep --store results/channels_fam.pkl --out results/e6_fam_s64_keep --workers $W --build-workers $W
echo "== fam fast S1024"; $PY experiments/run_grid.py --family fam --chain paper --lams 0.5,1,2,4 --seeds 12 --seed0 500 --shots 1024 --arms $FAST --resample keep --store results/channels_fam.pkl --out results/e6_fam_s1024_keep --workers $W --build-workers $W
echo "== fam repair baseline, small packs"; $PY experiments/run_grid.py --family fam --chain paper --instances scp_7s5e,kpp_p8b4,flp_3x3 --lams 0.5,1,2,4 --seeds 12 --seed0 500 --shots 64 --arms suture_c --resample keep --store results/channels_fam.pkl --out results/e6_famA_s64_suturec --workers $W --build-workers $W
echo "== fam mismatch"; $PY experiments/run_grid.py --family fam --chain paper --lams 0.5,1,2,4 --seeds 12 --seed0 500 --shots 1024 --arms st_hbmas,st_em --dem-factors 0.5,1,2 --resample keep --store results/channels_fam.pkl --out results/e6_fam_mismatch --workers $W --build-workers $W
echo "== kv fast"; $PY experiments/run_grid.py --family kv --chain paper --instances kv_v3e2,kv_v4e3,kv_v4e4 --lams 0.5,1,2,4 --seeds 12 --seed0 300 --shots 64,1024 --arms $FAST --resample keep --store results/channels_kv_paper.pkl --out results/e4_kv_paper_fast --workers $W --build-workers $W
echo "== ALL DONE 4"
