#!/bin/bash
# The one setup script. Re-running skips what is already there.
#   bash setup.sh laptop [--check] [--engine cpu|gpu]   # a Linux machine (also WSL2), no Slurm
#       finds agents, models and images (paths: .env/paths.env), downloads what is missing;
#       --check only reports; --engine: default gpu if nvidia-smi works, else cpu
#   bash setup.sh cluster arm64|amd64                   # on a frontend (not in a job), into $WORK/void;
#       CPU type of the GPU node: arm64 gracehop1 (Testcluster), amd64 TinyGPU, blackultra1
# Engine, agent, model and versions: slurm/config.env. Laptop models: config/laptop-models.txt.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

usage() { sed -n '3,8s/^# \{0,1\}//p' "$0" >&2; exit 2; }
die() { echo "FATAL: $*" >&2; exit 1; }
step() { printf '\n===== %s =====\n' "$*"; }

# Python packages, versions from uv.lock. core: proxy, perf, perf_requests (cluster and laptop)
core_packages=(httpx2==2.16.0 starlette==1.10.0 uvicorn==0.54.0
               httpx==0.29.0 pyarrow==26.0.1 pandas==3.1.2 numpy==2.5.5 nvidia-ml-py==13.620.70)
# analysis (laptop): record/analyze.py rebuilds tokens with transformers and jinja2; duckdb for queries
analysis_packages=(transformers==5.27.1 jinja2==3.1.6 duckdb==2.0.1)

# ---------------------------------------------------------------- laptop

row() { printf '%-18s %-8s %-22s %s\n' "$@"; }

find_agent() {  # find_agent <name> <variable with its path>: one table row; missing: how to install it
  local name=$1 var=$2 bin version want
  want=$(AGENT=$name; unset AGENT_VERSION; source "$repo/slurm/config.env"; echo "$AGENT_VERSION $agent_pkg")
  if [ -n "${!var:-}" ]; then
    bin=${!var}
    [ -f "$bin" ] && [ -x "$bin" ] || die "$var=$bin is not a program (see .env/paths.env)"
  else
    bin=$(command -v "$name") || true
  fi
  if [ -z "$bin" ]; then
    row "$name" missing "(cluster: ${want% *})" "npm install -g ${want#* }@${want% *}"
  else
    version=$(timeout 10 "$bin" --version 2>/dev/null </dev/null | head -1) || true
    row "$name" found "${version:-?} (cluster: ${want% *})" "$bin"
  fi
}

find_image() {  # find_image <name> <wanted tag or "">
  local sif=$SIF_DIR/$1.sif tag=
  [ ! -f "$sif.tag" ] || tag=$(cat "$sif.tag")
  if [ -f "$sif" ]; then row "$1.sif" found "${tag:--}" "$sif"; else row "$1.sif" missing "${2:--}" "$sif"; fi
}

report() {
  local models m
  models=$(local_models)  # first, so a wrong path stops before the table
  row ITEM STATE VERSION PATH
  find_agent pi PI_BIN
  find_agent opencode OPENCODE_BIN
  find_agent codex CODEX_BIN
  find_image python "$PY-slim"
  if packages_ready; then row "python packages" found "-" "$pydeps"; else row "python packages" missing "-" "$pydeps"; fi
  find_image "vllm-$engine" "$ENGINE_TAG"
  if [ -n "$models" ]; then
    while read -r m; do row "${m##*/}" found "local model" "$m"; done <<<"$models"
  fi
  printf '\nmodels of config/laptop-models.txt, in %s:\n' "$HF_HOME"
  python3 "$repo/scripts/pull_models.py" --list
}

pull_image() {  # pull_image <name> <tag> <image>: $SIF_DIR/<name>.sif, its tag in <name>.sif.tag
  local sif=$SIF_DIR/$1.sif
  # no .tag file: an image pulled by hand, keep it
  if [ -f "$sif" ] && { [ ! -f "$sif.tag" ] || [ "$(cat "$sif.tag")" = "$2" ]; }; then
    echo "already there: $sif"; return
  fi
  rm -f "$sif.tmp"
  apptainer pull "$sif.tmp" "$3:$2" || die "pull failed; see Troubleshooting in docs/setup.md"
  mv "$sif.tmp" "$sif"
  echo "$2" > "$sif.tag"
}

packages_wanted() { echo "python $PY: ${core_packages[*]} ${analysis_packages[*]}"; }
packages_ready() { [ -f "$pydeps/.packages" ] && [ "$(cat "$pydeps/.packages")" = "$(packages_wanted)" ]; }

install_packages() {  # into $pydeps, mounted into the python image; redone when the list changes
  if packages_ready; then echo "already there: $pydeps"; return; fi
  rm -rf "$pydeps.tmp"
  apptainer exec --userns --bind "$SIF_DIR" --bind "$APPTAINER_TMPDIR" --env "TMPDIR=$APPTAINER_TMPDIR" "$python_sif" \
    pip install --quiet --no-cache-dir --only-binary=:all: --target "$pydeps.tmp" \
    "${core_packages[@]}" "${analysis_packages[@]}" || die "installing the python packages failed"
  rm -rf "$pydeps"
  mv "$pydeps.tmp" "$pydeps"
  set_harness
  "${harness[@]}" -c "import duckdb, httpx, httpx2, jinja2, numpy, pandas, pyarrow, pynvml, starlette, transformers, uvicorn" ||
    die "a python package does not import"
  packages_wanted > "$pydeps/.packages"  # last: a broken install is redone
  echo "ok: ${core_packages[*]} ${analysis_packages[*]}"
}

laptop() {
  local check=0 engine=
  while [ $# -gt 0 ]; do
    case $1 in
      --check) check=1 ;;
      --engine) engine=${2:-}; [[ $engine = cpu || $engine = gpu ]] || usage; shift ;;
      *) usage ;;
    esac
    shift
  done
  [ "$(uname -s)" = Linux ] || die "only Linux for now (on Windows: inside WSL2)"
  local tool
  for tool in python3 curl; do
    command -v $tool >/dev/null || die "$tool is missing (Ubuntu: sudo apt install $tool)"
  done
  cd "$repo"
  [ ! -e .env ] || [ -d .env ] || die ".env is a file; setup needs a folder .env/ for paths.env"
  if [ ! -e .env/paths.env ]; then
    mkdir -p .env
    cp config/paths.env.example .env/paths.env
    echo "created .env/paths.env: set the paths of your agents and models there"
  fi
  source scripts/env.sh
  load_paths
  source slurm/config.env  # ENGINE_TAG, PY
  if [ -z "$engine" ]; then
    if nvidia-smi -L >/dev/null 2>&1; then engine=gpu; else engine=cpu; fi
  fi

  step "on this machine (engine: $engine)"
  report
  command -v apptainer >/dev/null || {
    [ "$check" = 1 ] || die "apptainer is missing: https://apptainer.org/docs/admin/main/installation.html"
    printf '\napptainer is missing; setup needs it\n'
  }
  [ "$check" = 0 ] || return 0

  mkdir -p "$SIF_DIR" "$HF_HOME"
  if [ -z "${APPTAINER_TMPDIR:-}" ]; then  # images unpack here (>10 GB for vLLM); /tmp is often too small
    export APPTAINER_TMPDIR=$SIF_DIR/tmp
    mkdir -p "$APPTAINER_TMPDIR"
  fi
  step "python image $PY"
  pull_image python "$PY-slim" docker://python
  step "python packages for perf, proxy, analysis"
  install_packages
  step "engine image vLLM $ENGINE_TAG for $engine (several GB)"
  if [ "$engine" = gpu ]; then pull_image vllm-gpu "$ENGINE_TAG" docker://vllm/vllm-openai
  else pull_image vllm-cpu "$ENGINE_TAG" docker://public.ecr.aws/q9t5s3a7/vllm-cpu-release-repo; fi
  step "models of config/laptop-models.txt"
  python3 scripts/pull_models.py
  step "perf doctor"
  local nv=()
  [ "$engine" = cpu ] || nv=(--nv)
  set_harness ${nv[@]+"${nv[@]}"}
  "${harness[@]}" -m perf.cli doctor
  step "ready"
  echo "bash scripts/bench.sh mock smoke                              # test the pipeline, no model"
  echo "MODEL=tinyllama-1.1b bash scripts/bench.sh $engine cpu-smoke       # a real benchmark"
}

# ---------------------------------------------------------------- cluster

cluster() {
arch=${1:-}
case $arch in
  arm64) wheel_platform=manylinux2014_aarch64 ;;
  amd64) wheel_platform=manylinux2014_x86_64 ;;
  *) usage ;;
esac
: "${WORK:?WORK is not set}"
source "$repo/slurm/lib.sh"
mirror=docker://dockerhub-mirror.rrze.uni-erlangen.de
export APPTAINER_CACHEDIR=$root/apptainer-cache
export APPTAINER_TMPDIR=$root/apptainer-tmp  # images unpack here (>10 GB for vLLM); /tmp is too small
mkdir -p "$images" "$root/models" "$root/agents" "$root/tools" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
command -v apptainer >/dev/null || module load apptainer

pull() {  # pull <sif> <image>, for the node's CPU type
  if [ -f "$1" ]; then echo "already there: $1"; return; fi
  # shortcut: a pull to $WORK can hang at the final rename; then Ctrl-C and: mv <dir>/tmp-copy-* <sif>
  apptainer pull --arch "$arch" "$1" "$2"
}

install_engine() {
  case $ENGINE in
    vllm) pull "$engine_sif" "$mirror/vllm/vllm-openai:$ENGINE_TAG" ;;
  esac
}

install_agent() {  # image for the node (all agents), plus the agent's npm package in $agent_dir
  pull "$agent_sif" "$mirror/library/node:22"  # node, gcc, make, python3
  if [ -f "$agent_ready" ]; then echo "already there: $agent_dir"; return; fi
  local cpu=x64
  [ "$arch" = arm64 ] && cpu=arm64
  rm -rf "$agent_dir" "$agent_dir.tmp"
  # opencode and codex are native binaries in per-platform optional dependencies: --os/--cpu pick
  # the GPU node's, not this frontend's. Pi is JS with prebuilds for both CPU types.
  apptainer exec "$mirror/library/node:22" npm install --prefix "$agent_dir.tmp" --no-fund --no-audit \
    --os=linux --cpu="$cpu" "$agent_pkg@$AGENT_VERSION"
  if [ "$AGENT" != pi ] && ! find "$agent_dir.tmp/node_modules" -maxdepth 2 -name "*linux-$cpu*" | grep -q .; then
    echo "FATAL: no linux-$cpu binary of $agent_pkg in $agent_dir.tmp"; exit 1
  fi
  mv "$agent_dir.tmp" "$agent_dir"
}

step "engine $ENGINE $ENGINE_TAG ($arch)"
install_engine
step "agent $AGENT $AGENT_VERSION ($arch)"
install_agent
step "tools image python $PY ($arch): proxy, task checks"
pull "$tools_sif" "$mirror/library/python:$PY-slim"

step "python packages for proxy, perf_stack, perf_requests ($wheel_platform, python $PY)"
if [ -d "$pydeps/pyarrow" ]; then echo "already there"; else
  rm -rf "$pydeps" "$pydeps.tmp"
  # a *.tmp folder first, so an interrupted install is redone, not skipped.
  # manylinux_2_28 too: newer pyarrow/numpy wheels exist only for it (python:3.12-slim has glibc 2.36)
  apptainer exec "$mirror/library/python:$PY-slim" pip install --quiet --target "$pydeps.tmp" \
    --platform "$wheel_platform" --platform "${wheel_platform/manylinux2014/manylinux_2_28}" \
    --python-version "$PY" --only-binary=:all: \
    "${core_packages[@]}"
  mv "$pydeps.tmp" "$pydeps"
fi

step "model $MODEL"
if [ -f "$model_dir/REVISION" ]; then echo "already there, revision $(cat "$model_dir/REVISION")"; else
  apptainer exec "$mirror/library/python:$PY-slim" sh -c "
    pip install --quiet --target '$root/tools/hf' huggingface_hub &&
    PYTHONPATH='$root/tools/hf' python -c '
from huggingface_hub import HfApi, snapshot_download
sha = HfApi().model_info(\"$MODEL\").sha  # pinned revision, for reproducible runs
snapshot_download(\"$MODEL\", revision=sha, local_dir=\"$model_dir\")
open(\"$model_dir/REVISION\", \"w\").write(sha + \"\\n\")
print(\"revision\", sha)'"
fi

step "versions -> $root/setup-$arch.txt"
{
  echo "date: $(date -Is)"
  echo "host: $(hostname)"
  echo "engine: $ENGINE $ENGINE_TAG"
  echo "agent: $AGENT $AGENT_VERSION"
  echo "model: $MODEL @ $(cat "$model_dir/REVISION")"
  (cd "$images" && sha256sum ./*.sif)
} | tee "$root/setup-$arch.txt"
du -sh "$images" "$agent_dir" "$pydeps" "$model_dir"
}

case ${1:-} in
  laptop|cluster) "$@" ;;
  *) usage ;;
esac
