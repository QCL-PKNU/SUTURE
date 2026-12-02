#!/bin/bash
# Earlier server job chain, kept as a record: superseded by server_jobs4.sh; none of its outputs is in
# results/ (the hard-edge steps were dropped, see REPORT 4.4).
# W defaults to the worker count of the original run; set W for your machine.
# Server job chain (run from the project root on the server). Each step is resumable.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
W=${W:-96}
while pgrep -f "build_channels.py --family kv --chain paper" > /dev/null; do sleep 20; done
echo "== kv dp channels"; $PY experiments/build_channels.py --family kv --chain dp --instances kv_v3e2,kv_v4e3,kv_v4e4 --lams 0.5,1,2,4,8 --dem-lams 0.25,0.5,1,2,4,8,16 --store results/channels_kv_paper.pkl --workers $W
echo "== kv paper grid"; $PY experiments/run_grid.py --family kv --chain paper --instances kv_v3e2,kv_v4e3,kv_v4e4 --lams 0.5,1,2,4,8 --seeds 12 --seed0 300 --shots 64,1024 --arms purify,suture_c,st_ml,st_em,st_bma,st_bmaq,st_bms,junk_st_bma,twin --store results/channels_kv_paper.pkl --out results/e4_kv_paper --workers $W --build-workers $W
echo "== kv dp grid"; $PY experiments/run_grid.py --family kv --chain dp --instances kv_v3e2,kv_v4e3,kv_v4e4 --lams 0.5,1,2,4,8 --seeds 12 --seed0 300 --shots 64,1024 --arms purify,suture_c,st_ml,st_em,st_bma,st_bmaq,junk_st_bma,twin --store results/channels_kv_paper.pkl --out results/e4_kv_dp --workers $W --build-workers $W
echo "== hard channels"; $PY experiments/build_channels.py --family hard --chain paper --lams 0.25,0.5,1,2,4 --dem-lams 0.125,0.25,0.5,1,2,4,8 --store results/channels_hard.pkl --workers $W
$PY experiments/build_channels.py --family hard --chain dp --lams 0.25,0.5,1,2,4 --dem-lams 0.125,0.25,0.5,1,2,4,8 --store results/channels_hard.pkl --workers $W
echo "== hard paper grid"; $PY experiments/run_grid.py --family hard --chain paper --lams 0.25,0.5,1,2,4 --seeds 12 --seed0 300 --shots 64 --arms purify,suture_c,coset,st_ml,st_em,st_bma,st_bmaq,junk_st_bma,twin --store results/channels_hard.pkl --out results/e4_hard_paper --workers $W --build-workers $W
echo "== hard dp grid"; $PY experiments/run_grid.py --family hard --chain dp --lams 0.25,0.5,1,2,4 --seeds 12 --seed0 300 --shots 64,256 --arms purify,suture_c,coset,st_ml,st_em,st_bma,st_bmaq,junk_st_bma,twin --store results/channels_hard.pkl --out results/e4_hard_dp --workers $W --build-workers $W
echo "== ALL DONE"
