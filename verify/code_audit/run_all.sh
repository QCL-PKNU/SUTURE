#!/bin/bash
# Re-runs every check of this audit against the library as it is NOW and records its hash.
cd "$(dirname "$0")"
PY=../../.venv/bin/python
export OMP_NUM_THREADS=1
echo "== sha256 before"; shasum -a 256 ../../src/trajlib.py ../../src/chanbuild.py
for t in t01_theta_blind t02_junk_endpoints t02b_echo t03a_chanbuild_order t03b_indexing t03c_kv_hist_detail t03d_bundle_T \
         t04_readout t05_mle t06_hbma t07_live_rule t07b_other_families t07c_hard_cost t08b_reproduce_rows t09_minor_bugs t10_dem_empirical; do
  echo; echo "######## $t"; $PY $t.py 2>&1 | grep -v Warning; echo "exit=${PIPESTATUS[0]}"
done
echo "== sha256 after"; shasum -a 256 ../../src/trajlib.py ../../src/chanbuild.py
