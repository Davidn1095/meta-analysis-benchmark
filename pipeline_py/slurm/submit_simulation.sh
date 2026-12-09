#!/bin/bash
# Submit the simulation sweep (step 07, pipeline_py/07_simulation.py): every configuration of
# inputs/configurations.tsv as one job array of N_REPLICATES replicates (one replicate per task, seeded by its index),
# then a merge held on the array (STAGE=merge). Requests per configuration and stage come from
# slurm/simulation_requests.tsv, whose header says what each was measured from; every job is on QOS short. A
# configuration with the stages pseudobulk, fits and score runs them as three arrays chained per replicate
# (--dependency=aftercorr: replicate k's next stage starts when replicate k's stage has finished successfully).
# One snapshot of pipeline_py/ for the whole sweep (run.sh --snapshot).
# Usage: bash pipeline_py/slurm/submit_simulation.sh [tag ...]    (no tag: every configuration in the requests table)
#        DRY=1 prints the sbatch lines without submitting; the variables are those of run.sh's header, and optionally
#        N_REPLICATES (replicates per configuration, default 30) and SIM_DIR (output folder name, default simulation)
set -euo pipefail
cd "$(dirname "$0")/.."   # pipeline_py/
# shellcheck disable=SC1091
source lib/site_env.sh; load_site_env site.env   # the installation's paths
OUT=${PIPELINE_OUT:?set PIPELINE_OUT, the folder every step writes to}
CFG=inputs/configurations.tsv
REQ=slurm/simulation_requests.tsv
REQ_ROWS=$(sed '/^#/d' "$REQ")   # the requests table without its header comments
NREP=${N_REPLICATES:-30}
SIM_DIR=${SIM_DIR:-simulation}
tags=("$@"); [ ${#tags[@]} -eq 0 ] && mapfile -t tags < <(awk -F'\t' 'NR > 1 && $1 != "*" && !s[$1]++ {print $1}' <<< "$REQ_ROWS")
for t in "${tags[@]}"; do
  awk -F'\t' -v t="$t" 'NR > 1 && $1 == t {f = 1} END {exit !f}' "$CFG" || { echo "no configuration $t in $CFG" >&2; exit 1; }
  awk -F'\t' -v t="$t" 'NR > 1 && $1 == t {f = 1} END {exit !f}' <<< "$REQ_ROWS" || { echo "no requests for $t in $REQ" >&2; exit 1; }
done
if [ "${DRY:-0}" = "1" ]; then snap=DRY_SNAPSHOT; commit=DRY; else snap=$(bash run.sh --snapshot); commit=$(cat "$snap/COMMIT"); fi
echo "snapshot $snap (commit $commit); $NREP replicates per configuration; SIM_DIR=$SIM_DIR"
jobid(){ sed -r 's/\x1B\[[0-9;]*[a-zA-Z]//g' | /usr/bin/grep -E '^[0-9]+(;.*)?$' | tail -1 | cut -d';' -f1; }
# sub <name> <sbatch options> <settings>: submits from the snapshot, as pipeline_py/run.sh --sbatch does
sub(){
  local name=$1 opts=$2 settings=$3 cmd j
  cmd="env $settings SIM_DIR=$SIM_DIR N_REPLICATES=$NREP PIPELINE_SNAPSHOT=$snap sbatch --parsable --signal=B:USR1@300"
  cmd+=" --comment=commit_$commit --qos=short $opts --job-name=$name --output=$OUT/logs/${name}_%A_%a.log $snap/run.sh 07_simulation.py"
  if [ "${DRY:-0}" = "1" ]; then echo "$cmd" >&2; echo 1; return; fi
  j=$($cmd 2>&1 | jobid)
  [[ $j =~ ^[0-9]+$ ]] || { echo "sbatch failed for $name" >&2; exit 1; }
  printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$j" "$OUT/logs/${name}_${j}_%a.log" "$(date '+%F %T')" "$commit" >> "$OUT/submitted.tsv"
  echo "$j"
}
for t in "${tags[@]}"; do
  settings="$(awk -F'\t' -v t="$t" 'NR > 1 && $1 == t {print $2}' "$CFG") OUT_TAG=_$t"
  prev=""; ids=()
  # stage pseudobulk_cohorts: one job per cohort of each replicate (array over replicates x cohorts, COHORT_ARRAY=1),
  # then per replicate a fits job held on all of that replicate's cohort jobs and a score job held on the fits job (each
  # a one-task array, so the task ID is the replicate), and the merge held on every score job
  if awk -F'\t' -v t="$t" 'NR > 1 && $1 == t && $2 == "pseudobulk_cohorts" {f = 1} END {exit !f}' <<< "$REQ_ROWS"; then
    k=$(printf '%s\n' $settings | sed -n 's/^K_COHORTS=//p'); k=${k:-5}
    req(){ awk -F'\t' -v t="$t" -v s="$1" 'NR > 1 && $1 == t && $2 == s {print $3, $4, $5}' <<< "$REQ_ROWS"; }
    read -r c m tl < <(req pseudobulk_cohorts)
    A=$(sub "replicate_${t}_pseudobulk" "--array=1-$((NREP * k)) -c $c --mem=$m -t $tl" "$settings STAGE=pseudobulk COHORT_ARRAY=1")
    read -r fc fm ft < <(req fits); read -r sc sm st < <(req score)
    scores=()
    for p in $(seq 1 "$NREP"); do
      d=$(seq $(((p - 1) * k + 1)) $((p * k)) | sed "s/^/${A}_/" | paste -sd:)
      F=$(sub "replicate_${t}_fits" "--array=$p -c $fc --mem=$fm -t $ft --dependency=afterok:$d" "$settings STAGE=fits")
      scores+=("$(sub "replicate_${t}_score" "--array=$p -c $sc --mem=$sm -t $st --dependency=afterok:$F" "$settings STAGE=score")")
    done
    ids=("pseudobulk $A ($((NREP * k)) cohort jobs); fits and score per replicate: ${scores[*]}")
    prev=$(IFS=:; echo "${scores[*]}")
  else
  while IFS=$'\t' read -r tag stage cpus mem time; do
    dep=""; [ -n "$prev" ] && dep="--dependency=aftercorr:$prev"
    prev=$(sub "replicate_${t}_$stage" "--array=1-$NREP -c $cpus --mem=$mem -t $time $dep" "$settings STAGE=$stage")
    ids+=("$stage $prev")
  done < <(awk -F'\t' -v t="$t" 'NR > 1 && $1 == t && $2 != "merge"' <<< "$REQ_ROWS")
  fi
  read -r _ _ mcpus mmem mtime < <(awk -F'\t' -v t="$t" 'NR > 1 && $1 == t && $2 == "merge"' <<< "$REQ_ROWS"
                                   awk -F'\t' 'NR > 1 && $1 == "*" && $2 == "merge"' <<< "$REQ_ROWS")
  m=$(sub "replicate_${t}_merge" "--array=1 -c $mcpus --mem=$mmem -t $mtime --dependency=afterok:$prev" "$settings STAGE=merge")
  echo "$t: ${ids[*]}; merge $m"
done
