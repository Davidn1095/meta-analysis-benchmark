#!/bin/bash
# Download the raw data of one source, on a machine with internet access (on a cluster, the login node, in tmux: the
# compute nodes have none), into the layout the steps read. One script for every source.
# Usage: bash pipeline_py/download.sh <SOURCE> [STREAMS]
# Variables, in the environment or in pipeline_py/site.env: SC_META_DATA, the data folder (every source but
# GSE174188_cellxgene), and PEREZ_DIR, the GSE174188 folder (GSE174188_cellxgene).
#   GSE135779            the GEO deposit (Nehar-Belaid et al. 2020) to $SC_META_DATA/GSE135779/raw/extracted/: the
#                        per-sample barcodes, genes and matrix files of GSE135779_RAW.tar, with the series' one gene
#                        list, GSE135779_genes.tsv.gz, copied beside every sample's matrix; log
#                        $SC_META_DATA/logs/download_GSE135779.log
#   GSE174188_cellxgene  the CELLxGENE Discover object of GSE174188 (Perez et al. 2022), collection
#                        436154da-bcf1-4130-9c8b-120ff9a888f2, dataset version 4118e166-34f5-4c1f-9eed-c64b90a3dace
#                        (schema 7.0.0, published 2025-10-24; CELLxGENE has published newer versions since), to
#                        $PEREZ_DIR/raw/GSE174188.h5ad, where step 00 reads the donor of each cell; log
#                        $PEREZ_DIR/download_GSE174188_cellxgene.log
#   GSE174188_fastq      the FASTQ files of GSE174188 from the Human Cell Atlas Data Portal (project
#                        9fc0064b-84ce-40a5-a768-e6eb3d364ee0, catalogue dcp60; open access, about 5.9 TB in 800 files)
#                        to $SC_META_DATA/downloads/Perez/<library>/, one folder per 10x library as the CELLxGENE object
#                        names it. The files, their sizes, SHA-256 and addresses are listed in
#                        pipeline_py/inputs/GSE174188_hca_fastq.tsv, with the Cell Ranger sample name of each (the FASTQ
#                        name before _S<n>). A library's folder is then quantified with cellranger/cr_library.sh in its
#                        FASTQ-folder mode (its header). STREAMS parallel downloads (default 3); LIBS="<library> ..." for
#                        some libraries only; log $SC_META_DATA/logs/download_GSE174188_fastq.log
#   GSE298578            (or any <DATASET> with pipeline_py/inputs/<DATASET>_sra_runs.tsv) the SRA runs listed there
#                        (column run) to $SC_META_DATA/downloads/<DATASET>/sra/, with STREAMS parallel prefetch streams
#                        (default 3); log $SC_META_DATA/logs/download_<DATASET>.log. Then cellranger/submit_cr.sh.
# DRY_RUN=1 downloads nothing and creates no folder: it reports what is present and asks each source about the rest
# (below); its results are appended to the source's log only if the log's folder already exists.
# The GEO, CELLxGENE and HCA files are fetched by fetch(), which checks each against the size and SHA-256 of the copy
# the analysis used:
#   - a destination already present with the expected size and SHA-256 is kept and not downloaded again;
#   - otherwise the file is downloaded with curl (resumed where a partial copy exists, up to 3 attempts), and kept only
#     if its size and SHA-256 match; a mismatch deletes it and counts as a failed attempt;
#   - DRY_RUN=1: a file present with the expected size is reported as present, and for any other the server is asked
#     for the file's size, by a request for its first byte (a HEAD request is refused by the presigned addresses the
#     HCA portal redirects to), which must match the expected size.
#   Each result is written to stdout and appended to its source's log.
# The SRA runs are fetched by sra_run(): prefetch checks each file against SRA's MD5; vdb-validate checks it again. A run
# already downloaded and valid (its .sra.ok marker) is skipped; a failed run is retried up to 3 times. Method as the
# autoimmune atlas's downloads (prefetch -O . --max-size 60G, SRA Toolkit 3.3.0, parallel streams); CHANGED
# (sc-meta-analysis): one dataset, no queue file, no disk gate (154 GB for GSE298578). DRY_RUN=1: a validated run is reported as present, and any other is
# resolved with srapath (its download address, no data transferred), which must succeed.
set -uo pipefail
SRC=${1:-}; STREAMS=${2:-3}
P=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck disable=SC1091
source "$P/lib/site_env.sh"; load_site_env "$P/site.env"   # the installation's paths

# fetch <url> <destination> <bytes> <sha256>: download one file and check it (above)
fetch() {
  local url=$1 dest=$2 bytes=$3 sha=$4 n s got
  if [ -f "$dest" ] && [ "$(stat -c %s "$dest")" = "$bytes" ]; then
    if [ "${DRY_RUN:-0}" = 1 ]; then _fetch_log "present (size matches; SHA-256 checked on a real run) $dest"; return 0; fi
    if [ "$(sha256sum "$dest" | cut -d' ' -f1)" = "$sha" ]; then _fetch_log "present and verified $dest"; return 0; fi
    _fetch_log "present but SHA-256 differs, downloading again $dest"; rm -f "$dest"
  fi
  if [ "${DRY_RUN:-0}" = 1 ]; then
    got=$(curl -sL -r 0-0 -D - -o /dev/null --max-time 120 "$url" | tr -d '\r' \
      | awk 'tolower($1) == "content-range:" {sub(/.*\//, "", $3); v = $3} END {print v}')
    if [ "$got" = "$bytes" ]; then _fetch_log "DRY RUN would fetch $url -> $dest ($bytes bytes, server agrees)"; return 0; fi
    _fetch_log "DRY RUN size mismatch for $url: server ${got:-unknown}, expected $bytes"; return 1
  fi
  mkdir -p "$(dirname "$dest")"   # only on a real download: a dry run creates no folder
  for n in 1 2 3; do
    curl -fsSL --retry 5 --retry-delay 30 -C - -o "$dest" "$url"; s=$?
    if [ $s -eq 0 ] && [ "$(stat -c %s "$dest" 2>/dev/null)" = "$bytes" ] && [ "$(sha256sum "$dest" | cut -d' ' -f1)" = "$sha" ]; then
      _fetch_log "fetched and verified $dest (attempt $n)"; return 0
    fi
    _fetch_log "attempt $n failed for $dest (curl exit $s, $(stat -c %s "$dest" 2>/dev/null || echo 0) of $bytes bytes)"
    [ $s -eq 0 ] && rm -f "$dest"   # complete but wrong: start again; a partial copy is resumed
  done
  _fetch_log "FAILED $dest after 3 attempts"; return 1
}
_fetch_log() { echo "$(date '+%F %T') $*" | tee -a "${FETCH_LOG:-/dev/null}"; }

# sra_run <run>: one SRA run into $D/<run>/ (above); results appended to $LOG
sra_run() {
  local r=$1 t s n
  if [ -f "$D/$r/$r.sra.ok" ]; then echo "$(date '+%F %T') $r already done" >> "$LOG"; return 0; fi
  if [ "${DRY_RUN:-0}" = 1 ]; then
    if u=$(srapath "$r" 2>/dev/null) && [ -n "$u" ]; then echo "$(date '+%F %T') DRY RUN would prefetch $r ($u)" | tee -a "$LOG"; return 0; fi
    echo "$(date '+%F %T') DRY RUN $r not resolved by srapath" | tee -a "$LOG"; return 1
  fi
  for n in 1 2 3; do
    t=$(date +%s)
    ( cd "$D" && prefetch -O . --max-size 60G "$r" >/dev/null 2>&1 ) && vdb-validate "$D/$r/$r.sra" >/dev/null 2>&1; s=$?
    echo "$(date '+%F %T') $r attempt $n exit $s in $(( ($(date +%s)-t)/60 )) min, $(du -sh "$D/$r" 2>/dev/null | cut -f1)" >> "$LOG"
    [ $s -eq 0 ] && { touch "$D/$r/$r.sra.ok"; return 0; }
  done
  echo "$(date '+%F %T') $r FAILED after 3 attempts" >> "$LOG"; return 1
}

# dry_log <variable>: the log file the variable names, its folder created on a real run; with DRY_RUN=1 no folder is
# created, and a log whose folder does not exist yet is not written (the results go to stdout only)
dry_log() {
  local -n _f=$1
  if [ "${DRY_RUN:-0}" = 1 ]; then [ -d "$(dirname "$_f")" ] || _f=/dev/null; else mkdir -p "$(dirname "$_f")"; fi
}

case $SRC in
  GSE135779)
    B=${SC_META_DATA:?set SC_META_DATA, the data folder}
    FETCH_LOG=$B/logs/download_GSE135779.log; dry_log FETCH_LOG
    R=$B/GSE135779/raw; GEO=https://ftp.ncbi.nlm.nih.gov/geo/series/GSE135nnn/GSE135779/suppl
    fetch "$GEO/GSE135779_RAW.tar" "$R/GSE135779_RAW.tar" 1299783680 \
      b5764c303ac76873738d6e05b6992277fcd6a14bf5bfcb27331e54dcbcac619b || exit 1
    fetch "$GEO/GSE135779_genes.tsv.gz" "$R/extracted/GSE135779_genes.tsv.gz" 257271 \
      53d571fc7422e854d4884d6497106ea7c138ad776012598713e7c72b0af1d23c || exit 1
    [ "${DRY_RUN:-0}" = 1 ] && exit 0
    tar -xf "$R/GSE135779_RAW.tar" -C "$R/extracted" || { echo "could not extract $R/GSE135779_RAW.tar" >&2; exit 1; }
    n=0
    for m in "$R"/extracted/*_matrix.mtx.gz; do cp "$R/extracted/GSE135779_genes.tsv.gz" "${m%_matrix.mtx.gz}_genes.tsv.gz"; n=$((n+1)); done
    _fetch_log "GSE135779: $n samples extracted into $R/extracted, the gene list beside each"
    ;;
  GSE174188_cellxgene)
    D=${PEREZ_DIR:?set PEREZ_DIR, the GSE174188 folder}
    FETCH_LOG=$D/download_GSE174188_cellxgene.log; dry_log FETCH_LOG
    fetch https://datasets.cellxgene.cziscience.com/4118e166-34f5-4c1f-9eed-c64b90a3dace.h5ad "$D/raw/GSE174188.h5ad" \
      12218251667 7ba85edbdc033a9aeeecabe7a1cfcb0660282cc24b04f49fb52dd3825052c620
    ;;
  GSE174188_fastq)
    B=${SC_META_DATA:?set SC_META_DATA, the data folder}
    T=$P/inputs/GSE174188_hca_fastq.tsv
    FETCH_LOG=$B/logs/download_GSE174188_fastq.log; dry_log FETCH_LOG
    export B FETCH_LOG DRY_RUN; export -f fetch _fetch_log
    awk -F'\t' -v libs=" ${LIBS:-} " 'NR > 1 && (libs == "  " || index(libs, " " $1 " ")) {print $1 "\t" $3 "\t" $4 "\t" $5 "\t" $6}' "$T" \
      | xargs -P "$STREAMS" -d '\n' -I{} bash -c 'IFS=$'"'"'\t'"'"' read -r lib f b s u <<< "$1"
          fetch "$u" "$B/downloads/Perez/$lib/$f" "$b" "$s"' _ {}
    s=$?   # xargs: 0 when every file was fetched and verified, 123 when any failed
    [ $s -eq 0 ] && echo "$(date '+%F %T') GSE174188 FASTQ: every file listed $([ "${DRY_RUN:-0}" = 1 ] && echo "checked at its source" || echo "is present and verified")" \
      || echo "$(date '+%F %T') GSE174188 FASTQ: some files failed (FAILED lines in $FETCH_LOG); run again to resume" >&2
    exit $s
    ;;
  *)
    RUNS=$P/inputs/${SRC}_sra_runs.tsv
    if [ -z "$SRC" ] || [ ! -f "$RUNS" ]; then
      echo "usage: bash pipeline_py/download.sh <SOURCE> [STREAMS]; SOURCE: GSE135779, GSE174188_cellxgene," \
        "GSE174188_fastq or a dataset with pipeline_py/inputs/<DATASET>_sra_runs.tsv (GSE298578)" >&2; exit 2
    fi
    B=${SC_META_DATA:?set SC_META_DATA, the data folder}
    D=$B/downloads/$SRC/sra
    LOG=$B/logs/download_$SRC.log
    dry_log LOG; [ "${DRY_RUN:-0}" = 1 ] || mkdir -p "$D"
    module load sra_toolkit/3.3.0 >/dev/null 2>&1   # SRA Toolkit 3.3.0 (prefetch, vdb-validate), where a module provides it
    export -f sra_run; export D LOG DRY_RUN
    tail -n +2 "$RUNS" | cut -f1 | xargs -P "$STREAMS" -I{} bash -c 'sra_run {}'
    s=$?
    n_ok=$(ls "$D"/*/*.sra.ok 2>/dev/null | wc -l); n=$(( $(wc -l < "$RUNS") - 1 ))
    if [ "${DRY_RUN:-0}" = 1 ]; then
      echo "$(date '+%F %T') $SRC: DRY RUN, $n_ok of $n runs downloaded and validated, the others $([ $s -eq 0 ] && echo "resolved by srapath" || echo "not all resolved (lines above)")" | tee -a "$LOG"
      exit $s
    fi
    echo "$(date '+%F %T') $SRC: $n_ok of $n runs downloaded and validated" | tee -a "$LOG"
    ;;
esac
