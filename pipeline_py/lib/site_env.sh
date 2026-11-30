# load_site_env <file>: reads pipeline_py/site.env (README.md, Variables), the installation's paths, without replacing a
# variable the caller has already set. Sourced by run.sh, download.sh, cellranger/submit_cr.sh,
# slurm/submit_simulation.sh and tests/run_test.sh, which then call it.
# site.env holds plain lines, one variable each ("export VAR=value" or "VAR=value"); a variable set in the environment
# before, even to an empty value, keeps that value, so that tests/run_test.sh's PIPELINE_OUT (its TEST_OUT)
# and any setting given on the command line survive every later read of site.env. Absent file: nothing is read.
load_site_env() {
  local _se_file=$1 _se_var
  local -A _se_keep=()
  [ -f "$_se_file" ] || return 0
  for _se_var in $(sed -nE 's/^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=.*/\2/p' "$_se_file"); do
    [ -n "${!_se_var+x}" ] && _se_keep[$_se_var]=${!_se_var}
  done
  # shellcheck disable=SC1090
  source "$_se_file"
  for _se_var in "${!_se_keep[@]}"; do
    printf -v "$_se_var" '%s' "${_se_keep[$_se_var]}"
    export "${_se_var?}"
  done
}
