#!/bin/bash
# Earlier job chain, kept as a record: superseded by server_jobs4.sh; its outputs are not in results/.
# Tier-A trained family packs, built and run locally (the server build of all 27 packs is slower)
cd "$(dirname "$0")/.."
mkdir -p logs
I=scp_7s5e,kpp_p8b4,flp_3x3
ALL=purify,suture_c,st_ml,st_em,st_bma,st_hbma,coin,st_hold,junk_st_hbma,twin_dev
FAST=purify,st_ml,st_em,st_bma,st_hbma,coin,st_hold,junk_st_hbma,twin_dev
.venv/bin/python experiments/build_channels.py --family fam --chain paper --instances $I --lams 0.5,1,2,4 --store results/channels_fam_local.pkl --workers 11 > logs/fam_build_local.log 2>&1
.venv/bin/python experiments/run_grid.py --family fam --chain paper --instances $I --lams 0.5,1,2,4 --seeds 12 --seed0 500 --shots 64 --arms $ALL --resample keep --store results/channels_fam_local.pkl --out results/e6_famA_s64_keep --workers 11 > logs/famA_s64.log 2>&1
.venv/bin/python experiments/run_grid.py --family fam --chain paper --instances $I --lams 0.5,1,2,4 --seeds 12 --seed0 500 --shots 1024 --arms $FAST --resample keep --store results/channels_fam_local.pkl --out results/e6_famA_s1024_keep --workers 11 > logs/famA_s1024.log 2>&1
echo FAM LOCAL DONE >> logs/famA_s1024.log
