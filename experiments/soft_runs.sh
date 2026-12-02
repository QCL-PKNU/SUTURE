#!/bin/bash
# Soft-edge ladder runs behind results/e2_*, e3_*, e7_*, e8_* and e5_soft_det_empirical_dem.
# These runs were started by hand; the command lines below were reconstructed from the result
# files and each was checked to reproduce the committed rows exactly on a subset (smallest
# instance, first two noise scales, first two seeds). Run from anywhere; PY and W can be set.
# Not covered: results/e2_soft_det_iter1.csv was written by the first code revision and is
# not reproduced by the current library (it is kept as the record of the failed first decoder).
set -eu
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
W=${W:-8}
mkdir -p logs
run() { out=$1; shift; "$PY" experiments/run_grid.py --family soft "$@" --store results/channels_soft.pkl --out "results/$out" --workers "$W" > "logs/$out.log" 2>&1; echo "done $out"; }

# second decoder revision (fixed hypothesis prior), trained chains
run e2_soft_det_iter2 --chain det --lams 0.5,1,2,4,8,16 --seeds 12 --seed0 100 --shots 64 --arms purify,suture_c,suture_g,st_em,st_bma,st_bmaq,junk_st_bma,twin
# third revision (learned prior), trained chains
run e2_soft_det_iter3 --chain det --lams 0.5,1,2,4,8,16 --seeds 12 --seed0 400 --shots 64 --arms st_em,st_bma,st_hbma,junk_st_hbma,twin
# stochastic chains, sin^2(theta) in {0.1, 0.9}
run e3_soft_mix0.1 --chain mix0.1 --lams 0.5,1,2,4,8 --seeds 24 --seed0 200 --shots 64 --arms purify,suture_c,suture_g,st_ml,st_em,st_bma,st_bmaq,st_bms,junk_st_em,junk_st_bma,twin
# stochastic chains, sin^2(theta) in {0.25, 0.75}
run e3_soft_mix0.25 --chain mix0.25 --lams 0.5,1,2,4,8 --seeds 24 --seed0 200 --shots 64 --arms purify,suture_c,suture_g,st_ml,st_em,st_bma,st_bmaq,st_bms,junk_st_em,junk_st_bma,twin
# the paper's shipped angles
run e3_soft_paper --chain paper --lams 0.5,1,2,4,8 --seeds 24 --seed0 200 --shots 64 --arms purify,suture_c,suture_g,st_ml,st_em,st_bma,st_bmaq,st_bms,junk_st_em,junk_st_bma,twin
# stochastic chains, third revision
run e3_soft_mix0.1_iter3 --chain mix0.1 --lams 0.5,1,2,4,8 --seeds 24 --seed0 400 --shots 64 --arms st_em,st_bma,st_hbma,junk_st_hbma,twin
# stochastic chains, third revision
run e3_soft_mix0.25_iter3 --chain mix0.25 --lams 0.5,1,2,4,8 --seeds 24 --seed0 400 --shots 64 --arms st_em,st_bma,st_hbma,junk_st_hbma,twin
# confirmatory run 1 (REPORT 4.1: figures, paired tests), multinomial redraw
run e7_soft_det_confirm_multi --chain det --lams 0.5,1,2,4,8,16 --seeds 12 --seed0 500 --shots 64 --arms purify,purify_last,suture_c,suture_g,junk_suture_g,st_ml,st_em,st_bma,st_hbma,junk_st_hbma,coin,st_hold,twin_dev
# the same with identity seeding
run e7_soft_det_confirm_keep --chain det --lams 0.5,1,2,4,8,16 --seeds 12 --seed0 500 --shots 64 --arms purify,purify_last,suture_c,suture_g,junk_suture_g,st_ml,st_em,st_bma,st_hbma,junk_st_hbma,coin,st_hold,twin_dev --resample keep
# confirmatory run 2, final decoder st_hbmas (REPORT 4.1 table)
run e8_soft_det_hbmas --chain det --lams 0.5,1,2,4,8,16 --seeds 24 --seed0 800 --shots 64 --arms st_bma,st_hbma,st_hbmas,junk_st_hbmas,coin
# final decoder on stochastic chains
run e8_soft_mix_hbmas --chain mix0.1 --instances gcp_p12_s0,gcp_p24_s0,gcp_p40_s0 --lams 0.5,1,2,4,8 --seeds 24 --seed0 800 --shots 64 --arms st_em,st_hbma,st_hbmas,twin
# model-free DEM from calibration shots, untold readout asymmetry
run e5_soft_det_empirical_dem --chain det --instances gcp_p12_s0,gcp_p24_s0,gcp_p40_s0 --lams 0.5,1,2,4,8 --seeds 12 --seed0 700 --shots 64 --arms st_hbma --dem-cal 300,2000 --ro-asym 0.5 --resample keep
