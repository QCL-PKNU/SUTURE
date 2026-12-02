#!/bin/bash
# Earlier server job chain, kept as a record: superseded by server_jobs4.sh; none of its outputs is in
# results/ (the hard-edge steps were dropped, see REPORT 4.4).
# W defaults to the worker count of the original run; set W for your machine.
# Family packs (FLP / KPP / SCP, paper-trained angles): channels + grids.  Waits for job chain 1.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
W=${W:-96}
while pgrep -f "server_jobs.sh" > /dev/null; do sleep 20; done
ARMS=purify,suture_c,st_ml,st_em,st_bma,st_hbma,coin,st_hold,junk_st_hbma,twin_dev
echo "== fam channels"; $PY experiments/build_channels.py --family fam --chain paper --lams 0.5,1,2,4 --dem-lams 0.25,0.5,1,2,4,8 --store results/channels_fam.pkl --workers $W
echo "== fam grid keep"; $PY experiments/run_grid.py --family fam --chain paper --lams 0.5,1,2,4 --seeds 12 --seed0 500 --shots 64,1024 --arms $ARMS --resample keep --store results/channels_fam.pkl --out results/e6_fam_keep --workers $W --build-workers $W
echo "== fam grid multinomial"; $PY experiments/run_grid.py --family fam --chain paper --lams 0.5,1,2,4 --seeds 12 --seed0 500 --shots 64 --arms $ARMS --resample multinomial --store results/channels_fam.pkl --out results/e6_fam_multi --workers $W --build-workers $W
echo "== fam mismatch"; $PY experiments/run_grid.py --family fam --chain paper --lams 0.5,1,2,4 --seeds 12 --seed0 500 --shots 1024 --arms st_hbma,st_em --dem-factors 0.5,1,2 --resample keep --store results/channels_fam.pkl --out results/e6_fam_mismatch --workers $W --build-workers $W
echo "== ALL DONE 2"
