#!/bin/bash
# Copied from the autoimmune atlas, its Cell Ranger job (run for Perez and GSE253568), for the
# GSE298578 recount. Cell Ranger 10.0.0, reference GRCh38-2024-A, default settings, --create-bam false: the command is unchanged. Exon-only counts are made afterwards by
# step 00 from molecule_info.h5 (umi_type 1), as for Perez. Changes are marked CHANGED (sc-meta-analysis):
#   - paths: this project's data folder (downloads/, cellranger/, logs/) and pipeline_py/lib/job_localscratch.sh;
#   - SLURM: QOS short, 2 h, 32 cores, 64 GB (the atlas's Perez allocation), local disk 200 GB;
#   - the atlas failure-watcher hooks are removed: inputs are deleted only when every
#     output is present, otherwise kept;
#   - the FASTQ-dir mode (Perez HCA FASTQs) is kept as in the atlas but not used;
#   - FastQC on every FASTQ before Cell Ranger;
#   - STAGE splits a library into two jobs, each sized from measured use: STAGE=prep makes the FASTQ and
#     runs FastQC, then copies the FASTQ (size-checked) to downloads/<DATASET>/fastq_ready/ and stops, keeping the SRA
#     files; STAGE=count reads them from there (the existing fastq_ready path), skips FastQC when its reports are
#     complete, runs Cell Ranger and deletes the SRA and fastq_ready files. STAGE=all (default): one job;
#   - the atlas's option to keep a BAM (for genotyping) and its start-up dry run are removed: Cell Ranger
#     always runs with --create-bam false.
# Usage: sbatch cr_library.sh <DATASET> <LIB> <RUN1> [<RUN2> ...]   (runs of ONE 10x library -> one Cell Ranger sample)
#        FASTQ_DIR=<dir> SAMPLES=<name>[,<name>] sbatch cr_library.sh <DATASET> <LIB>   (10x-named FASTQs, e.g. Perez/HCA)
#        Submitted directly, it also needs CR_SNAPSHOT=$PWD/pipeline_py/lib (from the repository root) and the variables
#        of submit_cr.sh's header exported, as source pipeline_py/site.env does. SAMPLES: column sample of the library
#        in inputs/GSE174188_hca_fastq.tsv. DATASET is Perez for GSE174188.
# FASTQ_DIR mode: at job start the FASTQs are copied to the node-local disk, every file's byte size is
# checked against the source, and only then is the copy on shared storage deleted (recorded in CLEANUP_LOG), so a
# running job does not hold space on shared storage. A copy mismatch or too little local disk aborts the job with
# nothing deleted. If the job fails after the deletion, the library's FASTQ files are fetched again with
# LIBS=<library> bash pipeline_py/download.sh GSE174188_fastq and the job is resubmitted by hand.
# Temporary data (FASTQ conversion, Cell Ranger work dir) live on the node-local disk; only outs/ go to
# shared storage.
# job_localscratch.sh sweeps my leftovers on the node, gives the job its own folder and deletes it on exit or when
# USR1 (300 s before the time limit), TERM or INT arrives; long commands run through ls_run so the signal acts at once.
# The site's options (QOS, partition, node features, nodes to avoid) come from CR_SBATCH_OPTS, passed by submit_cr.sh.
#SBATCH --time=02:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=32
#SBATCH --tmp=200G
#SBATCH --signal=B:USR1@300
set -euo pipefail
DS=$1; LIB=$2; shift 2; RUNS=("$@")
B=${SC_META_DATA:?set SC_META_DATA (header of submit_cr.sh)}   # CHANGED (sc-meta-analysis); from submit_cr.sh
: "${CLEANUP_LOG:?set CLEANUP_LOG (header of submit_cr.sh)}"   # every deletion is recorded there
G=$B/downloads/$DS; OUT=$B/cellranger/$DS/$LIB
mkdir -p $B/logs/cellranger/$DS
# shellcheck disable=SC1091
source "${CR_SNAPSHOT:?submit cr_library.sh with submit_cr.sh}/job_localscratch.sh"   # CHANGED: frozen with the job
LOC=$JOBTMP; FQ=$LOC/fastq; W=$LOC/work; mkdir -p $FQ $W
REF=${REF_DIR:?set REF_DIR (header of submit_cr.sh)}
MON=$B/logs/cellranger/$DS/peak_${LIB}_${SLURM_JOB_ID}.tsv
echo "node $(hostname) start $(date); $DS library $LIB runs ${RUNS[*]}; local $LOC ($(df -h "$LS_TMP" | tail -1 | awk '{print $4}') free)"
# CHANGED (sc-meta-analysis): the commit this job runs from (submit_cr.sh passes it as the job comment)
echo "pipeline commit: $(scontrol show job $SLURM_JOB_ID | /usr/bin/grep -oE 'Comment=commit_[0-9a-z-]+' | cut -d_ -f2)"   # or nogit-sha256-<checksum> (submit_cr.sh)
( printf 'time\tlocal_GB\tlocal_files\n' > $MON; while true; do printf '%s\t%s\t%s\n' "$(date +%H:%M)" "$(du -sBG $LOC 2>/dev/null | cut -f1 | tr -d G)" "$(find $LOC 2>/dev/null | wc -l)" >> $MON; sleep 120; done ) & LS_KILL+=($!)
T0=$(date +%s)
FASTQ_DIR=${FASTQ_DIR:-}; SAMPLES=${SAMPLES:-$LIB}
# Cell Ranger cores and memory follow the allocation (8 GB left for the system); defaults are the #SBATCH header
NCORE=${SLURM_CPUS_PER_TASK:-32}; NMEM=$(( ${SLURM_MEM_PER_NODE:-131072} / 1024 - 8 ))
echo "cellranger --localcores $NCORE --localmem $NMEM"
# CHANGED (sc-meta-analysis): the environment modules of the SRA Toolkit, Cell Ranger and FastQC come from
# CR_MODULES (passed by submit_cr.sh), default the cluster used's names; set empty, none is loaded
# and the tools on PATH are used. Either way Cell Ranger and FastQC must run, at the versions the paper used, on this
# node before any input is copied or deleted (on a node whose module files cannot be read, a job would otherwise fail
# midway, as cp may not be found through PATH)
CR_MODULES=${CR_MODULES-sra_toolkit/3.3.0 cellranger/10.0.0 fastqc/0.11.9}
if [ -n "$CR_MODULES" ]; then
  # shellcheck disable=SC2086
  module load $CR_MODULES || { echo "ABORT: could not load $CR_MODULES on $(hostname -s); nothing copied or deleted"; exit 1; }
fi
# run in the job's node-local folder: the cluster used's java wrapper (FastQC) writes java.<host>.log where it runs
cr_v=$(cd "$LOC" && cellranger --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1 || true)
fq_v=$(cd "$LOC" && fastqc --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1 || true)
echo "Cell Ranger ${cr_v:-not found}, FastQC ${fq_v:-not found} (modules: ${CR_MODULES:-none, PATH})"
[ "$cr_v" = 10.0.0 ] && [ "$fq_v" = 0.11.9 ] || { echo "ABORT: the paper used Cell Ranger 10.0.0 and FastQC 0.11.9; found ${cr_v:-no cellranger} and ${fq_v:-no fastqc} on $(hostname -s) (CR_MODULES, header of submit_cr.sh); nothing copied or deleted"; exit 1; }
i=0
if [ -n "$FASTQ_DIR" ]; then
  RUNS=(); SRC=$FASTQ_DIR
  need=$(du -sb $SRC | cut -f1); avail=$(df -B1 --output=avail $LOC | tail -1 | tr -d ' ')
  echo "FASTQ dir $SRC, samples $SAMPLES: $(ls $SRC | wc -l) files, $(numfmt --to=iec $need); local disk free $(numfmt --to=iec $avail)"
  # FASTQs + Cell Ranger work dir (peak 156-226 GB for 60-91 GB Perez libraries) must fit: abort before touching anything
  [ $avail -ge $(( need + 250 * 1024 * 1024 * 1024 )) ] || { echo "ABORT: local disk too small for the FASTQs + 250 GB work space; nothing deleted"; exit 1; }
  t=$(date +%s); ls_run /usr/bin/cp -p $SRC/* $FQ/
  bad=0; for f in $SRC/*; do b=$(basename $f); s1=$(stat -c %s $f); s2=$(stat -c %s $FQ/$b 2>/dev/null || echo missing)
    [ "$s1" = "$s2" ] || { echo "COPY MISMATCH $b: shared storage $s1 bytes, local $s2"; bad=1; }; done
  [ "$(ls $SRC | wc -l)" = "$(ls $FQ | wc -l)" ] || { echo "COPY MISMATCH: file counts differ"; bad=1; }
  [ $bad -eq 0 ] || { echo "ABORT: copy to local disk failed verification; FASTQs on shared storage kept"; exit 1; }
  echo "FASTQs copied to $FQ in $(( ($(date +%s)-t)/60 )) min, sizes verified ($(numfmt --to=iec $need) on shared storage to be freed)"
  # CHANGED (sc-meta-analysis): no atlas failure-watcher hooks; the FASTQs on shared storage are deleted after the
  # verified copy
  for f in $SRC/*; do echo "$(date '+%F %T') | deleted $f ($(stat -c %s $f) bytes) | reason: $DS $LIB FASTQ moved to node-local disk of job $SLURM_JOB_ID after size-verified copy | command: rm -rf $SRC" >> "$CLEANUP_LOG"; done
  rm -rf "$SRC"; echo "FASTQ dir $SRC deleted from shared storage after verified copy"
fi
for r in "${RUNS[@]}"; do
  i=$((i+1)); L=$(printf 'L%03d' $i); t=$(date +%s)
  if [ -f $G/fastq_ready/${r}_1.fastq.gz ]; then
    ls_run cp $G/fastq_ready/${r}_1.fastq.gz $FQ/${LIB}_S1_${L}_R1_001.fastq.gz; ls_run cp $G/fastq_ready/${r}_2.fastq.gz $FQ/${LIB}_S1_${L}_R2_001.fastq.gz
  else
    # --include-technical: some SRA runs (e.g. GSE253568) store the barcode read as technical; reads are then
    # assigned by length: 26-28 bp = R1 (barcode + UMI), the longest = R2 (cDNA); index reads are dropped
    ls_run fasterq-dump --split-files --include-technical -e $NCORE -t $LOC/tmp_$r -O $FQ $G/sra/$r/$r.sra
    R1=""; R2=""; R2LEN=0
    for f in $FQ/${r}_*.fastq; do len=$(sed -n 2p $f | tr -d '\n' | wc -c); echo "  $(basename $f): read length $len"
      if [ $len -ge 26 ] && [ $len -le 28 ] && [ -z "$R1" ]; then R1=$f; elif [ $len -gt $R2LEN ]; then R2=$f; R2LEN=$len; fi; done
    [ -n "$R1" ] && [ -n "$R2" ] && [ "$R1" != "$R2" ] || { echo "cannot identify R1/R2 for $r"; exit 1; }
    for f in $FQ/${r}_*.fastq; do [ "$f" = "$R1" ] || [ "$f" = "$R2" ] || rm -f $f; done
    ls_run pigz -p $NCORE $R1 $R2
    mv $R1.gz $FQ/${LIB}_S1_${L}_R1_001.fastq.gz; mv $R2.gz $FQ/${LIB}_S1_${L}_R2_001.fastq.gz
    rm -rf $LOC/tmp_$r
  fi
  echo "$r -> $L done in $(( ($(date +%s)-t)/60 )) min; $(du -ch $FQ/${LIB}_S1_${L}_R*_001.fastq.gz | tail -1 | cut -f1)"
done
T1=$(date +%s); echo "FASTQ prep $(( (T1-T0)/60 )) min; library FASTQ total $(du -sh $FQ | cut -f1)"
# CHANGED (sc-meta-analysis): FastQC on every FASTQ of the library, as sc-best-practices does
# (raw_data_processing.md, "Raw data quality control"), before Cell Ranger and before any input is deleted.
# FastQC 0.11.9 (loaded at the start with CR_MODULES; the book pins no version). One report per FASTQ in fastqc/<DATASET>/<LIB>/;
# the job stops, inputs kept, if any report is missing.
QC=$B/fastqc/$DS/$LIB; mkdir -p $QC
STAGE=${STAGE:-all}; echo "stage: $STAGE"
nfq=$(ls $FQ/*.fastq.gz | wc -l)
if [ "$STAGE" = count ] && [ "$(ls $QC/*_fastqc.zip 2>/dev/null | wc -l)" -eq "$nfq" ]; then
  echo "FastQC: $nfq reports already written by the prep stage; not rerun"
else
ls_run fastqc --threads $(( nfq < NCORE ? nfq : NCORE )) --outdir $QC --quiet $FQ/*.fastq.gz
nqc=$(ls $QC/*_fastqc.zip 2>/dev/null | wc -l)
[ "$nqc" -eq "$nfq" ] || { echo "FastQC: $nqc reports for $nfq FASTQ files; inputs kept"; exit 1; }
T1=$(date +%s); echo "FastQC $nfq files in $(( (T1-T0)/60 )) min since start; reports in $QC"
fi
# CHANGED (sc-meta-analysis): the prep stage ends here, its FASTQ copied to fastq_ready for the count stage
if [ "$STAGE" = prep ]; then
  mkdir -p $G/fastq_ready; i=0
  for r in "${RUNS[@]}"; do
    i=$((i+1)); L=$(printf 'L%03d' $i)
    for k in 1 2; do
      src=$FQ/${LIB}_S1_${L}_R${k}_001.fastq.gz; dst=$G/fastq_ready/${r}_${k}.fastq.gz
      ls_run cp $src $dst.part
      [ "$(stat -c %s $src)" = "$(stat -c %s $dst.part)" ] || { echo "COPY MISMATCH $dst; SRA kept"; rm -f $dst.part; exit 1; }
      mv $dst.part $dst
    done
  done
  echo "prep stage done: FASTQ in $G/fastq_ready ($(du -ch $G/fastq_ready/*.fastq.gz | tail -1 | cut -f1)), FastQC in $QC; SRA kept until the count stage completes"
  echo "total $(( ($(date +%s)-T0)/60 )) min; end $(date)"; echo PREP_DONE; exit 0
fi
cellranger --version   # loaded and checked at job start
cd $W
ls_run cellranger count --id=$LIB --transcriptome=$REF --fastqs=$FQ --sample=$SAMPLES \
  --create-bam false --localcores $NCORE --localmem $NMEM --disable-ui
T2=$(date +%s); echo "cellranger $(( (T2-T1)/60 )) min; work dir $(du -sh $W/$LIB | cut -f1), $(find $W/$LIB | wc -l) files"
# Only the outputs we keep go to shared storage: both .h5 matrices, molecule_info.h5, the metrics and the web
# summary. cloupe, analysis/ and the MEX folders (same data as the .h5)
# are not read by any pipeline and stay on the node-local disk, deleted with it.
KEEP="raw_feature_bc_matrix.h5 filtered_feature_bc_matrix.h5 molecule_info.h5 metrics_summary.csv web_summary.html"
mkdir -p $OUT; for o in $KEEP; do ls_run cp -a $W/$LIB/outs/$o $OUT/; done
# Inputs are deleted only if every kept output is present and non-empty in $OUT
for o in $KEEP; do
  [ -s $OUT/$o ] || { echo "MISSING OUTPUT $o: inputs kept"; exit 1; }
done
echo "all required outputs present"
ls -la $OUT; du -sh $OUT; echo "kept files: $(find $OUT | wc -l)"
# CHANGED (sc-meta-analysis): no failure-watcher mark; deletions logged in the project's cleanup log
# one log line per deleted path: path, size, reason, command
CLEANUP=${CLEANUP_LOG:?set CLEANUP_LOG (header of submit_cr.sh)}
for r in "${RUNS[@]}"; do
  for x in $G/sra/$r $G/fastq_ready/${r}_1.fastq.gz $G/fastq_ready/${r}_2.fastq.gz; do
    [ -e "$x" ] || continue
    printf '%s | deleted %s (%s) | reason: %s %s Cell Ranger outputs present in %s; public copy remains on SRA (%s), re-downloadable with pipeline_py/download.sh %s | command: rm -rf %s | job %s\n' \
      "$(date '+%F %T')" "$x" "$(du -sh "$x" | cut -f1)" "$DS" "$LIB" "$OUT" "$r" "$DS" "$x" "$SLURM_JOB_ID" >> $CLEANUP
    rm -rf "$x"
  done
done
echo ".sra / ready FASTQ for these runs deleted from shared storage"

echo "peak local use: $(sort -t$'\t' -k2,2n $MON | tail -1)"; echo "total $(( ($(date +%s)-T0)/60 )) min; end $(date)"
echo CELLRANGER_DONE
