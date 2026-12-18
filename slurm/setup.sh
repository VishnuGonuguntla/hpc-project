#!/bin/bash
# One-time downloads to $WORK/void, on a frontend (not in a job); arg = CPU type of the GPU node:
#   bash slurm/setup.sh arm64     # gracehop1 (Testcluster)
#   bash slurm/setup.sh amd64     # TinyGPU, blackultra1
# Engine, agent, model: slurm/config.env. Re-running skips what is already there.
set -euo pipefail

arch=${1:-}
case $arch in
  arm64) wheel_platform=manylinux2014_aarch64 ;;
  amd64) wheel_platform=manylinux2014_x86_64 ;;
  *) echo "usage: $0 arm64|amd64" >&2; exit 2 ;;
esac
: "${WORK:?WORK is not set}"
source "$(dirname "$0")/lib.sh"
mirror=docker://dockerhub-mirror.rrze.uni-erlangen.de
export APPTAINER_CACHEDIR=$root/apptainer-cache
export APPTAINER_TMPDIR=$root/apptainer-tmp  # images unpack here (>10 GB for vLLM); /tmp is too small
mkdir -p "$images" "$root/models" "$root/agents" "$root/tools" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
step() { printf '\n===== %s =====\n' "$*"; }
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
  # versions from uv.lock; a *.tmp folder first, so an interrupted install is redone, not skipped.
  # manylinux_2_28 too: newer pyarrow/numpy wheels exist only for it (python:3.12-slim has glibc 2.36)
  apptainer exec "$mirror/library/python:$PY-slim" pip install --quiet --target "$pydeps.tmp" \
    --platform "$wheel_platform" --platform "${wheel_platform/manylinux2014/manylinux_2_28}" \
    --python-version "$PY" --only-binary=:all: \
    httpx2==2.16.0 starlette==1.10.0 uvicorn==0.54.0 \
    httpx==0.29.0 pyarrow==26.0.1 pandas==3.1.2 numpy==2.5.5 nvidia-ml-py==13.620.70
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
