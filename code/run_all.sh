#!/usr/bin/env bash
# Reproduce every experiment in the paper, in the order the paper presents them.
#
# Usage:   bash run_all.sh [python-executable]
# Results land in ../results, tables and figures in ../paper_assets.
set -e
PY="${1:-python}"
cd "$(dirname "$0")"
R="../results"
mkdir -p "$R"

echo "== canonicalize the corpora =="
"$PY" -u build_corpora.py 2>&1 | tee "$R/build_corpora.log"

echo "== Table 3: corpora statistics and the candidate-recall ceiling =="
"$PY" -u run_studies.py ceiling 2>&1 | tee "$R/ceiling.log"

echo "== Table 1: running example =="
"$PY" -u run_studies.py example 2>&1 | tee "$R/example.log"

echo "== RQ1, Table 4: accuracy under equal supervision =="
"$PY" -u run_main.py --datasets flight,stock,book --budget 200 --seeds 5 \
      --tag main 2>&1 | tee "$R/main.log"
"$PY" -u run_studies.py cluster 2>&1 | tee "$R/cluster.log"
"$PY" -u run_studies.py macro --datasets flight,stock 2>&1 | tee "$R/macro.log"

echo "== RQ2, Figure 2 and Table 5: adjudication budget and cell coverage =="
"$PY" -u run_budget.py --datasets flight,stock --seeds 5 --tag budget \
      2>&1 | tee "$R/budget.log"
"$PY" -u run_studies.py coverage 2>&1 | tee "$R/coverage_cells.log"

echo "== RQ3, Figure 3: streaming with real drift =="
"$PY" -u run_online.py --datasets flight,stock --budget 20 --seeds 3 \
      --tag online 2>&1 | tee "$R/online.log"

echo "== RQ4, Table 6 and Figure 4: ablations, sensitivity, exponent choice =="
"$PY" -u run_ablation.py --datasets flight,stock,book --seeds 5 --budget 200 \
      2>&1 | tee "$R/ablation.log"
"$PY" -u run_studies.py grid 2>&1 | tee "$R/grid.log"

echo "== Table 7: learned trust =="
"$PY" -u run_casestudy.py 2>&1 | tee "$R/casestudy.log"

echo "== RQ5, Table 8 and Figure 5: duplicated sources =="
"$PY" -u run_studies.py dup 2>&1 | tee "$R/dup.log"
"$PY" -u run_studies.py pk 2>&1 | tee "$R/pk.log"

echo "== RQ6, Table 9: throughput and partition scaling =="
"$PY" -u prep_wdc.py 2>&1 | tee "$R/prep_wdc.log"
"$PY" -u run_scale.py 2>&1 | tee "$R/scale.log"
"$PY" -u run_studies.py wdc 2>&1 | tee "$R/wdc.log"

echo "== tables, figures, and every number quoted in the prose =="
"$PY" make_tex21.py
"$PY" make_figs.py
"$PY" tab_case_gen.py
"$PY" report_numbers.py

echo "ALL DONE"
