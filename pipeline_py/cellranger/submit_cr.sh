#!/bin/bash
# Submit one Cell Ranger job per library of a dataset (runs grouped by GSM from pipeline_py/inputs/<DATASET>_sra_runs.tsv).
# Usage: bash pipeline_py/cellranger/submit_cr.sh GSE298578     (after download.sh GSE298578 has validated every run)
#        LIBS="<GSM> ..." SPLIT=1 PREP_OPTS="<sbatch options>" COUNT_OPTS="<sbatch options>" bash ... submit_cr.sh GSE298578
#        submits only the listed libraries, each as a prep job and a count job chained with --dependency=afterok;
#        the options override the #SBATCH header and are recorded with the submission
# Variables, in the environment or in pipeline_py/site.env: SC_META_DATA, the data folder; REF_DIR, 10x Genomics'
#   refdata-gex-GRCh38-2024-A; LOCAL_SCRATCH, the node-local folder for temporary files; CLEANUP_LOG, the file each
#   deletion is logged to; optional, CR_SBATCH_OPTS, the site's sbatch options, and CR_MODULES, the modules of the SRA
#   Toolkit 3.3.0, Cell Ranger 10.0.0 and FastQC 0.11.9 (set empty, none is loaded and the tools on PATH are used).
# cr_library.sh is submitted from a read-only snapshot, so later edits never reach a queued or running job. In a git
# checkout it must equal its committed version: the commit is written to the snapshot (COMMIT), passed to each job as its
# comment (printed at the top of the job log) and recorded in logs/cellranger_submitted.tsv; outside one, the checksum
# below takes the commit's place.
set -euo pipefail
DS=$1
P=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck disable=SC1091
source "$P/lib/site_env.sh"; load_site_env "$P/site.env"   # the installation's paths, passed on to the jobs
B=${SC_META_DATA:?set SC_META_DATA, the data folder}
: "${REF_DIR:?set REF_DIR, 10x Genomics refdata-gex-GRCh38-2024-A}"
: "${LOCAL_SCRATCH:?set LOCAL_SCRATCH, the node-local folder for temporary files}"
: "${CLEANUP_LOG:?set CLEANUP_LOG, the file each deletion is logged to}"
export SC_META_DATA REF_DIR LOCAL_SCRATCH CLEANUP_LOG
# CR_MODULES (optional): the environment modules cr_library.sh loads, default those of the cluster used; empty, none
export CR_MODULES=${CR_MODULES-sra_toolkit/3.3.0 cellranger/10.0.0 fastqc/0.11.9}
# CR_SBATCH_OPTS (optional): the site's options for these jobs (QOS, partition, node features or nodes to avoid)
D=$B/downloads/$DS/sra; L=$B/logs/cellranger/$DS
runs=$P/inputs/${DS}_sra_runs.tsv
# every run of the libraries to submit (all, or LIBS) must be downloaded and validated
want=$(awk -F'\t' -v libs=" ${LIBS:-} " 'NR>1 && (libs=="  " || index(libs, " "$2" ")) {print $1}' "$runs")
n=$(echo "$want" | wc -w); ok=0; for r in $want; do [ -f "$D/$r/$r.sra.ok" ] && ok=$((ok+1)); done
[ "$ok" -eq "$n" ] || { echo "only $ok of $n runs of the libraries to submit validated; run pipeline_py/download.sh $DS first"; exit 1; }
R=$(cd "$P/.." && pwd -P)
# CHANGED (sc-meta-analysis): the commit check and record only in a git checkout whose top level is R, as in
# run.sh; outside one (the Zenodo archive) COMMIT holds nogit-sha256-<sha256 of cr_library.sh and job_localscratch.sh>,
# the two files copied into the snapshot
if command -v git >/dev/null && [ "$(git -C "$R" rev-parse --show-toplevel 2>/dev/null)" = "$R" ]; then
  git -C "$R" diff --quiet HEAD -- pipeline_py/cellranger pipeline_py/lib/job_localscratch.sh || { echo "pipeline_py/cellranger or lib/job_localscratch.sh differs from the last commit; commit first"; exit 1; }
  commit=$(git -C "$R" rev-parse HEAD)
else
  commit=nogit-sha256-$(cat "$P/cellranger/cr_library.sh" "$P/lib/job_localscratch.sh" | sha256sum | cut -c1-64)
  echo "$R is not a git checkout; the snapshot records the checksum of the job's files in place of a commit" >&2
fi
snap=$B/snapshots/cellranger_$(date +%Y%m%d_%H%M%S); mkdir -p "$snap" "$L"
cp -p "$P/cellranger/cr_library.sh" "$P/lib/job_localscratch.sh" "$snap/"; echo "$commit" > "$snap/COMMIT"; chmod -R a-w "$snap"
export CR_SNAPSHOT=$snap   # cr_library.sh sources job_localscratch.sh from here
sub() {  # sub <job name> <stage> <sbatch options...>: prints the job ID
  local name=$1 stage=$2; shift 2
  # shellcheck disable=SC2086
  STAGE=$stage sbatch --parsable ${CR_SBATCH_OPTS:-} -J "$name" --comment="commit_$commit" -o "$L/cr_${name#cr_${DS}_}_%j.log" "$@" \
    "$snap/cr_library.sh" "$DS" "$gsm" $rr | sed 's/\x1b\[[0-9;]*[A-Za-z]//g' | /usr/bin/grep -E '^[0-9]+' | tail -1 | cut -d';' -f1
}
for gsm in ${LIBS:-$(tail -n +2 "$runs" | cut -f2 | sort -u)}; do
  rr=$(awk -F'\t' -v g="$gsm" 'NR>1 && $2==g {print $1}' "$runs" | tr '\n' ' ')
  if [ "${SPLIT:-0}" = 1 ]; then
    # shellcheck disable=SC2086
    jp=$(sub "cr_${DS}_${gsm}_prep" prep $PREP_OPTS); [[ $jp =~ ^[0-9]+$ ]] || { echo "prep submission failed"; exit 1; }
    # shellcheck disable=SC2086
    jc=$(sub "cr_${DS}_${gsm}_count" count --dependency=afterok:$jp $COUNT_OPTS); [[ $jc =~ ^[0-9]+$ ]] || { echo "count submission failed; scancel $jp"; exit 1; }
    printf '%s\t%s\t%s\t%s\t%s\tprep: %s | count: %s (afterok)\n' "$DS" "$gsm" "$jp,$jc" "$(date '+%F %T')" "$commit" "$PREP_OPTS" "$COUNT_OPTS" \
      | tee -a "$B/logs/cellranger_submitted.tsv"
    continue
  fi
  # shellcheck disable=SC2086
  out=$(sbatch --parsable ${CR_SBATCH_OPTS:-} -J "cr_${DS}_$gsm" --comment="commit_$commit" -o "$L/cr_${gsm}_%j.log" "$snap/cr_library.sh" "$DS" "$gsm" $rr | sed 's/\x1b\[[0-9;]*[A-Za-z]//g')
  j=$(printf '%s\n' "$out" | /usr/bin/grep -E '^[0-9]+' | tail -1 | cut -d';' -f1)
  printf '%s\t%s\t%s\t%s\t%s\n' "$DS" "$gsm" "$j" "$(date '+%F %T')" "$commit" | tee -a "$B/logs/cellranger_submitted.tsv"
done
