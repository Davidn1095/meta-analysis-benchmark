#!/bin/bash
# Run one step of the Python pipeline (pipeline_py/) in the project container (sc-meta-analysis:2026.11d).
# Copied from the autoimmune atlas; changes are marked CHANGED (sc-meta-analysis).
#   bash pipeline_py/run.sh <script> [args...]            run here (login node or inside a job)
#   bash pipeline_py/run.sh --sbatch "<sbatch options>" <script> [args...]
# CHANGED (sc-meta-analysis): <script> is a step by its name in pipeline_py/ (07_simulation.py), or a script
# outside it, such as a test in tests/ at the repository root, by its path (absolute or from the current directory).
# --sbatch first copies pipeline_py/ to a read-only snapshot under $PIPELINE_OUT/snapshots/, so a
# queued or running job is never affected by later edits, then submits the step from it.
# Variables, set in the environment or in pipeline_py/site.env (lines export VAR="${VAR:-value}"):
#   SC_META_SIF, the container image; PIPELINE_OUT, the folder every step writes to; LOCAL_SCRATCH, a folder for
#   temporary files; optional, SC_META_BIND, the host folders to mount (src:dest,...), and SC_META_MODULES, the
#   environment modules to load; SC_META_GPU_CONSTRAINT, below. Any other variable is given in the step's header.
set -euo pipefail
# inside a job, Slurm runs a spool copy of this file: the snapshot is passed as PIPELINE_SNAPSHOT
HERE=${PIPELINE_SNAPSHOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
# CHANGED (sc-meta-analysis): the installation's paths come from environment variables (listed above), set in
# pipeline_py/site.env when it is present (not published; copied into each snapshot with pipeline_py/); none has a
# default here
# shellcheck disable=SC1091
# CHANGED (sc-meta-analysis): a variable the caller has set keeps its value (lib/site_env.sh)
source "$HERE/lib/site_env.sh"; load_site_env "$HERE/site.env"
need() { [ -n "${!1:-}" ] || { echo "run.sh: set $1, $2 (Variables, in the header of pipeline_py/run.sh)" >&2; exit 1; }; }
need SC_META_SIF "the container image sc-meta-analysis_2026.11d.sif"
need PIPELINE_OUT "the folder every step writes to"
SIF=$SC_META_SIF
OUT=$PIPELINE_OUT

# CHANGED (sc-meta-analysis): --snapshot takes the snapshot only and prints its path, for submissions of
# many jobs from one snapshot (slurm/submit_simulation.sh)
if [[ "${1:-}" == "--sbatch" || "${1:-}" == "--snapshot" ]]; then
  mode=$1
  if [[ $mode == --sbatch ]]; then opts=$2; shift 2; fi
  # CHANGED (sc-meta-analysis): jobs run from a committed version; the commit is written to the snapshot (COMMIT),
  # passed as the job comment and recorded in submitted.tsv, and printed at the top of the job log
  # CHANGED (sc-meta-analysis): only in a git checkout, one whose top level is the folder that holds
  # pipeline_py/ (a repository further up, such as the reader's home, does not count). Outside one, as in the Zenodo
  # archive, nothing can be required or recorded from git: REPO_ROOT is that folder, and COMMIT holds
  # nogit-sha256-<checksum>, the sha256 of the sorted "sha256sum" lines of every file of pipeline_py/ but site.env
  # (the site's paths) and __pycache__/ and localscratch/, the folders the snapshot leaves out
  root=$(cd "$HERE/.." && pwd -P)
  if command -v git >/dev/null && [ "$(git -C "$HERE" rev-parse --show-toplevel 2>/dev/null)" = "$root" ]; then
    gitco=1
    git -C "$HERE" diff --quiet HEAD -- . || { echo "run.sh: pipeline_py differs from the last commit; commit first" >&2; exit 1; }
    commit=$(git -C "$HERE" rev-parse HEAD)
  else
    gitco=0
    commit=nogit-sha256-$( (cd "$HERE" && find . -type f ! -path './localscratch/*' ! -path '*/__pycache__/*' ! -path './site.env' -print0 \
      | LC_ALL=C sort -z | xargs -0 sha256sum) | sha256sum | cut -c1-64)
    echo "run.sh: $root is not a git checkout; the snapshot records the checksum of pipeline_py/ in place of a commit" >&2
  fi
  snap=$OUT/snapshots/$(date +%Y%m%d_%H%M%S)_$$
  mkdir -p "$snap" "$OUT/logs"
  (cd "$HERE" && tar --exclude=localscratch --exclude=__pycache__ -cf - .) | (cd "$snap" && tar -xf -)
  echo "$commit" > "$snap/COMMIT"
  # CHANGED (sc-meta-analysis): a script outside pipeline_py/ (a test) is frozen too: its folder, for a
  # script that imports a sibling, is copied into the snapshot's
  # external/ folder, and in the same git checkout it must equal its committed version. The script finds the pipeline through
  # PIPELINE_DIR, set below to the snapshot, never through its own location.
  if [[ $mode == --sbatch && ! -f "$HERE/$1" && -f "$1" ]]; then
    ext=$(realpath "$1"); xd=$(dirname "$ext")
    if [ "$gitco" = 1 ] && [ "$(git -C "$xd" rev-parse --show-toplevel 2>/dev/null)" = "$root" ]; then
      git -C "$xd" diff --quiet HEAD -- . || { echo "run.sh: $xd differs from the last commit; commit first" >&2; exit 1; }
    fi
    mkdir -p "$snap/external/$(basename "$xd")"
    (cd "$xd" && tar --exclude=localscratch --exclude=__pycache__ -cf - .) | (cd "$snap/external/$(basename "$xd")" && tar -xf -)
    set -- "external/$(basename "$xd")/$(basename "$ext")" "${@:2}"
  fi
  chmod -R a-w "$snap"
  [[ $mode == --snapshot ]] && { echo "$snap"; exit; }
  name=$(basename "$1" | sed 's/\.[^.]*$//')_${2:-all}
  # CHANGED (sc-meta-analysis): a --job-name given in the options wins, so a job resubmitted by hand can carry the
  # sweep's own name (as slurm/submit_simulation.sh gives it) instead of the script's and stay readable in the queue
  if [[ "$opts" =~ --job-name[=[:space:]]([^[:space:]]+) ]]; then
    name=${BASH_REMATCH[1]}
    opts=${opts/--job-name=$name/}; opts=${opts/--job-name $name/}
  fi
  # shellcheck disable=SC2086
  # (--export=ALL,VAR=... gets jobs cancelled at start on the cluster used; the default export is used)
  # CHANGED (sc-meta-analysis): a GPU job (options naming a GPU, such as --gres=gpu:1) gets the cluster's GPU feature
  # as a constraint, SC_META_GPU_CONSTRAINT, default gpu (on the cluster used a GPU job needs a GPU feature);
  # set empty, none is added. A constraint given in the options is passed on as it is and replaces it
  node=()
  if [[ "$opts" == *gpu* ]] && ! [[ "$opts" == *constraint* || "$opts" =~ (^|[[:space:]])-C ]]; then
    gpu_feature=${SC_META_GPU_CONSTRAINT-gpu}
    [ -n "$gpu_feature" ] && node=(--constraint="$gpu_feature")
  fi
  # The cluster's sbatch is a wrapper that writes colour codes (and administrator messages) to stdout around the
  # job ID and may refuse to submit; stdout here carries only the job ID, everything else goes to stderr
  # CHANGED (sc-meta-analysis): the repository root is taken here, at submission time, and passed to the
  # job as REPO_ROOT. Inside the job the only checkout-shaped path is the read-only snapshot, so a step that writes
  # into the repository (08_tables_figures.py --install) must use this and never its own location. It is the folder
  # that holds pipeline_py/: git's top level in a checkout (checked above), the extracted archive outside one.
  repo=$root
  if ! sub=$(PIPELINE_SNAPSHOT="$snap" REPO_ROOT="$repo" sbatch --parsable --signal=B:USR1@300 --comment="commit_$commit" "${node[@]}" $opts \
      --job-name="$name" --output="$OUT/logs/${name}_%j.log" "$snap/run.sh" "$@"); then
    printf 'run.sh: sbatch failed: %s\n' "$(printf '%s' "$sub" | sed 's/\x1b\[[0-9;]*[A-Za-z]//g')" >&2; exit 1
  fi
  sub=$(printf '%s\n' "$sub" | sed 's/\x1b\[[0-9;]*[A-Za-z]//g')
  j=$(printf '%s\n' "$sub" | /usr/bin/grep -E '^[0-9]+(;.*)?$' | tail -1 | cut -d';' -f1)   # --parsable: <id>[;<cluster>]
  printf '%s\n' "$sub" | /usr/bin/grep -vE '^[0-9]+(;.*)?$|^$' >&2 || true
  [[ $j =~ ^[0-9]+$ ]] || { echo "run.sh: no job ID in the sbatch output" >&2; exit 1; }
  # CHANGED (sc-meta-analysis): submissions recorded in this project's output root, not the atlas queue
  printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$j" "$OUT/logs/${name}_$j.log" "$(date '+%F %T')" "$commit" \
    >> "$OUT/submitted.tsv"
  echo "$j"
  exit
fi

script=$1; shift
# CHANGED (sc-meta-analysis): a step in pipeline_py/ (or the snapshot), else a script by its path
if [ -f "$HERE/$script" ]; then path=$HERE/$script
elif [ -f "$script" ]; then path=$(realpath "$script")
else echo "run.sh: no script $script in $HERE or from the current directory" >&2; exit 1; fi
# environment modules to load first where the site provides Apptainer through them (optional)
# shellcheck disable=SC2086
[ -n "${SC_META_MODULES:-}" ] && module load $SC_META_MODULES
gpu=""; [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] && gpu="--nv"
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
# home is mounted in the container: keep ~/.local (Python user site) and ~/.Renviron / ~/.Rprofile (they set
# R_LIBS_USER to a host library) out of every step
export APPTAINERENV_PYTHONNOUSERSITE=1 APPTAINERENV_R_ENVIRON_USER=/dev/null APPTAINERENV_R_PROFILE_USER=/dev/null
# math-library threads capped at the job's CPUs: uncapped, R and NumPy threads oversubscribed the node
n=${SLURM_CPUS_PER_TASK:-2}
export APPTAINERENV_OMP_NUM_THREADS=$n APPTAINERENV_OPENBLAS_NUM_THREADS=$n APPTAINERENV_MKL_NUM_THREADS=$n APPTAINERENV_RCPP_PARALLEL_NUM_THREADS=$n
# own node-local TMPDIR, sweep of my leftovers on the node, cleanup on exit or on USR1 (300 s before the
# time limit, --signal=B:USR1@300), TERM or INT; ls_run lets the signal act while the step runs
source "$HERE/lib/job_localscratch.sh"   # in pipeline_py/lib/, so frozen with the snapshot
# numba (imported by decoupler in 04-06) needs a writable cache folder; the container's site-packages is read-only
mkdir -p "$TMPDIR/numba"; export APPTAINERENV_NUMBA_CACHE_DIR=$TMPDIR/numba
if [[ "$script" == *.sh ]]; then ls_run bash "$path" "$@"; exit; fi
case "$script" in
  *.R)  cmd=(Rscript --vanilla "$path") ;;
  # CHANGED (sc-meta-analysis): -X faulthandler, so a segfault prints the Python stack, which is the
  # only way to see where a crash inside an embedded R call happened (rpy2 leaves R without its own handlers)
  *.py) cmd=(python -X faulthandler -u "$path") ;;
esac
echo "host $(hostname) | snapshot $HERE | $script $* | $(date)"
commit=$(cat "$HERE/COMMIT" 2>/dev/null || echo "none (run outside a snapshot)")  # CHANGED (sc-meta-analysis)
[[ $commit == nogit-sha256-* ]] && commit="none, the code was not a git checkout; sha256 of pipeline_py/ ${commit#nogit-sha256-}"
echo "pipeline commit: $commit"
# node type of this step: processor, and GPU when one is used
echo "cpu $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)${gpu:+ | gpu $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)}"
# CHANGED (sc-meta-analysis): /usr/bin/time -v (host) records the step's true memory peak (largest process; sacct samples)
# and its wall time at the end of the log; the container has no /usr/bin/time
# core files, where the node allows them: the cluster used pipes cores to systemd-coredump, so a core is retrieved with
# coredumpctl on the node that ran the job, not from here; the limit is lifted either way
ulimit -c unlimited 2>/dev/null || true
timer=(); [ -x /usr/bin/time ] && timer=(/usr/bin/time -v)
# SC_META_BIND: the host folders to mount (optional; the data, output and scratch folders where Apptainer does not
# mount them by itself)
ls_run "${timer[@]}" apptainer exec $gpu ${SC_META_BIND:+--bind "$SC_META_BIND"} \
  --env PIPELINE_DIR="$HERE",PIPELINE_OUT="$OUT",REPO_ROOT="${REPO_ROOT:-$(dirname "$HERE")}" \
  "$SIF" "${cmd[@]}" "$@"
