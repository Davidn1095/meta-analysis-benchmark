#!/bin/bash
# The test data: reruns, in the container and without Slurm, the analysis of saved pseudobulk profiles
# and checks the results against the paper's, in tests/expected/.
#   simulation   step 07 from each saved replicate (STAGE=from_pseudobulk: per-cohort fits, merged analysis, the twelve
#                methods and scoring), then MCC, sensitivity and precision per method and level
#   lupus        step 04 from the saved profiles of the four lupus cohorts (per-cohort fits and merged analysis), step 05
#                (the twelve methods), then the interferon counts of Figure 3 and the mean agreements of Figure 4
# Usage: TEST_DATA=<folder> TEST_OUT=<folder> bash tests/run_test.sh [simulation|lupus|all] [level ...]
#   TEST_DATA holds simulation/<level>_replicate1/ and lupus/ (sc-meta-analysis_test_data.tar of the Zenodo record,
#   unpacked); TEST_OUT receives every output; levels: cp50 cs25 cp70 cp80 (default all four). The variables of
#   pipeline_py/run.sh's header are needed (SC_META_SIF, LOCAL_SCRATCH, and SC_META_BIND for folders Apptainer does not
#   mount by itself); PIPELINE_OUT is set to TEST_OUT here. Prints PASS or FAIL per check and exits 1 if any fails.
set -euo pipefail
T=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)   # tests/
P=$(cd "$T/../pipeline_py" && pwd)               # pipeline_py/
# shellcheck disable=SC1091
source "$P/lib/site_env.sh"; load_site_env "$P/site.env"
: "${TEST_DATA:?set TEST_DATA, the folder of the test data}"
: "${TEST_OUT:?set TEST_OUT, the folder the test writes to}"
part=${1:-all}; shift || true
levels=("$@"); [ ${#levels[@]} -eq 0 ] && levels=(cp50 cs25 cp70 cp80)
case $part in simulation|lupus|all) ;; *) echo "run_test.sh: part must be simulation, lupus or all" >&2; exit 2 ;; esac
export PIPELINE_OUT=$TEST_OUT
mkdir -p "$TEST_OUT"
t0=$(date +%s)
if [ "$part" != lupus ]; then
  for lv in "${levels[@]}"; do
    d=$TEST_DATA/simulation/${lv}_replicate1
    [ -d "$d" ] || { echo "run_test.sh: no saved replicate $d" >&2; exit 2; }
    echo "== simulation $lv"
    STAGE=from_pseudobulk PSEUDOBULK_DIR=$d SIM_OUT=$TEST_OUT/simulation bash "$P/run.sh" 07_simulation.py
  done
fi
if [ "$part" != simulation ]; then
  [ -d "$TEST_DATA/lupus" ] || { echo "run_test.sh: no $TEST_DATA/lupus" >&2; exit 2; }
  echo "== lupus: step 04"
  FROM_PSEUDOBULK=$TEST_DATA/lupus DE_DIR=04_percohort_de bash "$P/run.sh" 04_percohort_de.py
  echo "== lupus: step 05"
  DE_DIR=04_percohort_de METHODS_DIR=05_meta_methods bash "$P/run.sh" 05_meta_methods.py
fi
echo "== checks"
bash "$P/run.sh" "$T/check.py" "$part" "$TEST_OUT" "${levels[@]}"
echo "run_test.sh: $part in $(( $(date +%s) - t0 )) s"
