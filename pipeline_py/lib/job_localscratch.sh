# Node-local temporary space for SLURM jobs. Sourced by pipeline_py/run.sh and pipeline_py/cellranger/cr_library.sh,
# each from the read-only snapshot taken at submission (run.sh --sbatch, cellranger/submit_cr.sh).
#   - start of job: deletes the user's own leftover per-job folders on this node from earlier jobs
#     (owned by the user, name ${USER}_cr_<jobid> or ${USER}_job_<jobid>, job no longer in the queue); a job killed
#     after Slurm's 30 s KillWait leaves its folder, which is removed the next time a job of the user lands here
#   - JOBTMP = this job's folder; TMPDIR points to it, so R and Python temporary files land inside it
#   - ls_run <cmd...>: runs a long command in its own process group and waits for it; bash defers a trapped
#     signal until the foreground command ends, but 'wait' is interrupted at once
#   - USR1 (sent 300 s before the time limit by --signal=B:USR1@300), TERM or INT: stops the running
#     command's process group, deletes JOBTMP and exits 1; EXIT deletes it too
#   - LS_KILL: background helpers (for example cr_library.sh's disk monitor), stopped on exit
LS_TMP=${LOCAL_SCRATCH:?set LOCAL_SCRATCH, the node-local folder for temporary files}
LS_ME=$(id -un)
LS_SQUEUE=/usr/bin/squeue            # /usr/local/bin/squeue is a site wrapper with different options
JOBTMP=$LS_TMP/${LS_ME}_job_${SLURM_JOB_ID:-login$$}
LS_KILL=()                           # background helpers (e.g. a disk monitor) stopped on exit
_ls_pid=""

ls_sweep() {
  [ -n "${SLURM_JOB_ID:-}" ] && [ -d $LS_TMP ] || return 0
  local queued d id n=0 mine
  # a failed squeue deletes nothing: an unknown queue could hide a running job of the user on this node
  # %A: each array task by its own job ID, which names its folder (%i shows <array>_<index>)
  queued=$($LS_SQUEUE -h -u "$LS_ME" -o %A 2>/dev/null) || { echo "localscratch sweep skipped: squeue failed"; return 0; }
  [ -n "$queued" ] || { echo "localscratch sweep skipped: squeue returned no jobs"; return 0; }
  for d in $LS_TMP/${LS_ME}_cr_* $LS_TMP/${LS_ME}_job_*; do
    [ -d "$d" ] && [ ! -L "$d" ] && [ -O "$d" ] || continue
    id=${d##*_}; [[ $id =~ ^[0-9]+$ ]] || continue
    [ "$id" = "$SLURM_JOB_ID" ] && continue
    grep -qx "$id" <<< "$queued" && continue
    echo "localscratch sweep: removing $d ($(du -sh "$d" 2>/dev/null | cut -f1), $(stat -c %y "$d" | cut -c1-16))"
    rm -rf --one-file-system "$d" && n=$((n+1))
  done
  # the user's R session folders (Rtmp*) left outside a per-job TMPDIR; removed only when no
  # other job of the user is running on this node, since they carry no job ID
  mine=$($LS_SQUEUE -h -u "$LS_ME" -t R -w "$(hostname -s)" -o %A 2>/dev/null | grep -vx "$SLURM_JOB_ID") || true
  if [ -z "$mine" ]; then
    for d in $LS_TMP/Rtmp*; do
      [ -d "$d" ] && [ ! -L "$d" ] && [ -O "$d" ] || continue
      echo "localscratch sweep: removing $d ($(du -sh "$d" 2>/dev/null | cut -f1), $(stat -c %y "$d" | cut -c1-16))"
      rm -rf --one-file-system "$d" && n=$((n+1))
    done
  fi
  echo "localscratch sweep on $(hostname -s): $n leftover folder(s) removed; $(df -h "$LS_TMP" | tail -1 | awk '{print $4}') free"
}

ls_clean() { local d; for d in "${LS_KILL[@]}"; do kill "$d" 2>/dev/null || true; done; [ -n "$JOBTMP" ] && rm -rf --one-file-system "$JOBTMP" || true; }

ls_stop() {
  echo "$(date '+%F %T') received $1: stopping the running command and deleting $JOBTMP"
  trap '' USR1 TERM INT
  if [ -n "$_ls_pid" ]; then
    kill -TERM -- -"$_ls_pid" 2>/dev/null || true
    local i; for i in $(seq 20); do kill -0 -- -"$_ls_pid" 2>/dev/null || break; sleep 1; done
    kill -KILL -- -"$_ls_pid" 2>/dev/null || true
  fi
  ls_clean; echo "$(date '+%F %T') local files deleted ($JOBTMP $([ -e "$JOBTMP" ] && echo STILL PRESENT || echo removed)); JOB_STOPPED_BY_$1"
  trap - EXIT; exit 1
}

ls_run() {
  setsid "$@" & _ls_pid=$!
  local rc=0; wait "$_ls_pid" || rc=$?
  _ls_pid=""; return $rc
}

ls_sweep
mkdir -p "$JOBTMP"; export TMPDIR=$JOBTMP APPTAINERENV_TMPDIR=$JOBTMP
trap 'ls_clean' EXIT
trap 'ls_stop USR1' USR1; trap 'ls_stop TERM' TERM; trap 'ls_stop INT' INT
