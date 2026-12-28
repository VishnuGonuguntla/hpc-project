# Shared by setup.sh, scripts/bench.sh and scripts/python.sh: the paths of this machine, from
# .env/paths.env (template: config/paths.env.example). Sourced from bash; needs $repo.
path_vars=(PI_BIN OPENCODE_BIN CODEX_BIN MODEL_DIRS HF_HOME SIF_DIR)

load_paths() {  # .env/paths.env, but variables already set in the shell win; then the defaults
  local v keep=
  for v in "${path_vars[@]}"; do
    [ -z "${!v:-}" ] || keep+=$(printf '%s=%q' "$v" "${!v}")$'\n'
  done
  [ ! -f "$repo/.env/paths.env" ] || source "$repo/.env/paths.env"
  eval "$keep"
  export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} SIF_DIR=${SIF_DIR:-$HOME/sif}
  python_sif=$SIF_DIR/python.sif pydeps=$SIF_DIR/pydeps
}

set_harness() {  # set_harness [apptainer flags]: harness=(command that runs python3 with our code and packages)
  # as on the cluster: a plain Python image, with the packages and this repo mounted into it.
  # PYTHONNOUSERSITE: not the packages in ~/.local, the home folder is visible in the container
  harness=(apptainer exec --userns "$@" --bind "$repo" --bind "$pydeps" --pwd "$repo"
           --env "PYTHONPATH=$repo:$pydeps" --env PYTHONNOUSERSITE=1 "$python_sif" python3)
}

local_models() {  # one folder per line: every model (a folder with config.json) in MODEL_DIRS
  local d m dirs
  IFS=: read -ra dirs <<<"${MODEL_DIRS:-}"
  for d in ${dirs[@]+"${dirs[@]}"}; do
    [ -d "$d" ] || { echo "MODEL_DIRS: no folder $d (see .env/paths.env)" >&2; return 1; }
    for m in "$d" "$d"/*; do [ ! -f "$m/config.json" ] || (cd "$m" && pwd); done
  done
}
