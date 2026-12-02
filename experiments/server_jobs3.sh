#!/bin/bash
# Earlier server job chain, kept as a record: superseded by server_jobs4.sh; none of its outputs is in
# results/ (the hard-edge steps were dropped, see REPORT 4.4).
# W defaults to the worker count of the original run; set W for your machine.
# Re-ordered server queue: family packs first, heavy history-free repair only at S=64.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
W=${W:-100}
ALL=purify,suture_c,st_ml,st_em,st_bma,st_hbma,coin,st_hold,junk_st_hbma,twin_dev
FAST=purify,st_ml,st_em,st_bma,st_hbma,coin,st_hold,junk_st_hbma,twin_dev
echo "== fam channels"; $PY experiments/build_channels.py --family fam --chain paper --lams 0.5,1,2,4 --dem-lams 0.25,0.5,1,2,4,8 --store results/channels_fam.pkl --workers $W
echo "== fam S64 keep"; $PY experiments/run_grid.py --family fam --chain paper --lams 0.5,1,2,4 --seeds 12 --seed0 500 --shots 64 --arms $ALL --resample keep --store results/channels_fam.pkl --out results/e6_fam_s64_keep --workers $W --build-workers $W
echo "== fam S1024 keep (fast arms)"; $PY experiments/run_grid.py --family fam --chain paper --lams 0.5,1,2,4 --seeds 12 --seed0 500 --shots 1024 --arms $FAST --resample keep --store results/channels_fam.pkl --out results/e6_fam_s1024_keep --workers $W --build-workers $W
echo "== fam S64 multinomial"; $PY experiments/run_grid.py --family fam --chain paper --lams 0.5,1,2,4 --seeds 12 --seed0 500 --shots 64 --arms $ALL --resample multinomial --store results/channels_fam.pkl --out results/e6_fam_s64_multi --workers $W --build-workers $W
echo "== fam mismatch"; $PY experiments/run_grid.py --family fam --chain paper --lams 0.5,1,2,4 --seeds 12 --seed0 500 --shots 1024 --arms st_hbma,st_em --dem-factors 0.5,1,2 --resample keep --store results/channels_fam.pkl --out results/e6_fam_mismatch --workers $W --build-workers $W
echo "== kv paper S64"; $PY experiments/run_grid.py --family kv --chain paper --instances kv_v3e2,kv_v4e3,kv_v4e4 --lams 0.5,1,2,4 --seeds 12 --seed0 300 --shots 64 --arms $ALL --resample keep --store results/channels_kv_paper.pkl --out results/e4_kv_paper_s64 --workers $W --build-workers $W
echo "== kv paper S1024 fast"; $PY experiments/run_grid.py --family kv --chain paper --instances kv_v3e2,kv_v4e3,kv_v4e4 --lams 0.5,1,2,4 --seeds 12 --seed0 300 --shots 1024 --arms $FAST --resample keep --store results/channels_kv_paper.pkl --out results/e4_kv_paper_s1024 --workers $W --build-workers $W
echo "== hard channels"; $PY experiments/build_channels.py --family hard --chain paper --lams 0.25,0.5,1,2 --dem-lams 0.25,0.5,1,2 --store results/channels_hard.pkl --workers $W
echo "== hard paper grid"; $PY experiments/run_grid.py --family hard --chain paper --lams 0.25,0.5,1,2 --seeds 12 --seed0 300 --shots 64 --arms purify,suture_c,coset,st_ml,st_em,st_hbma,coin,st_hold,junk_st_hbma,twin_dev --resample keep --store results/channels_hard.pkl --out results/e4_hard_paper --workers $W --build-workers $W
echo "== ALL DONE 3"
