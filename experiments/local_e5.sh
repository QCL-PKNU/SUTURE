#!/bin/bash
# E5 robustness on the retrained soft ladder (runs after the confirmatory jobs finish)
cd "$(dirname "$0")/.."
mkdir -p logs
while pgrep -f "e7_soft_det_confirm" > /dev/null; do sleep 15; done
I=gcp_p12_s0,gcp_p24_s0,gcp_p40_s0
.venv/bin/python experiments/run_grid.py --family soft --chain det --instances $I --lams 0.5,1,2,4,8,16 --seeds 12 --seed0 600 --shots 16,64,256 --arms st_hbma,st_em --dem-factors 0.5,1,2 --resample keep --out results/e5_soft_det_shots_mismatch --store results/channels_soft.pkl --workers 10 > logs/e5a.log 2>&1
.venv/bin/python experiments/run_grid.py --family soft --chain det --instances $I --lams 0.5,1,2,4,8 --seeds 12 --seed0 600 --shots 64 --arms st_hbma,st_em,suture_c,purify --ro-asym 0.5 --resample keep --out results/e5_soft_det_roasym --store results/channels_soft.pkl --workers 10 > logs/e5b.log 2>&1
.venv/bin/python experiments/run_grid.py --family soft --chain mix0.1 --instances $I --lams 0.5,1,2,4,8 --seeds 24 --seed0 600 --shots 64,256 --arms st_hbma,st_em,coin,twin --resample keep --out results/e5_soft_mix_keep --store results/channels_soft.pkl --workers 10 > logs/e5c.log 2>&1
echo E5 DONE >> logs/e5c.log
