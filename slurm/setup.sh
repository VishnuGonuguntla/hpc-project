#!/bin/bash
# One-time setup for void jobs. Run on an AlmaLinux frontend (e.g. Woody), never inside a job:
#   bash slurm/setup.sh arm64     # gracehop1 (Testcluster, Grace Hopper)
#   bash slurm/setup.sh amd64     # TinyGPU / Alex
# Downloads only (no compute): everything lands in $WORK/void. Re-running skips what is already there.
# Override versions with env vars, e.g. VLLM_TAG=v0.26.0 PI_VERSION=1.4.0 MODEL=Qwen/Qwen3-4B.
set -euo pipefail

arch=${1:-}
case $arch in
  arm64) wheel_platform=manylinux2014_aarch64 ;;
  amd64) wheel_platform=manylinux2014_x86_64 ;;
  *) echo "usage: $0 arm64|amd64  (CPU type of the GPU node, not of this frontend)" >&2; exit 2 ;;
esac
: "${WORK:?WORK is not set}"
VLLM_TAG=${VLLM_TAG:-v0.26.0}
PI_VERSION=${PI_VERSION:-1.4.0}
MODEL=${MODEL:-Qwen/Qwen3-4B}
PY=3.12  # python of the vLLM image, which also runs the proxy; job 1 prints the real one

mirror=docker://dockerhub-mirror.rrze.uni-erlangen.de
root=$WORK/void
images=$root/images/$arch
pydeps=$root/pydeps/$arch
model_dir=$root/models/${MODEL##*/}
export APPTAINER_CACHEDIR=$root/apptainer-cache
# images are unpacked here while the .sif is built (>10 GB for vLLM); the default /tmp is too small
export APPTAINER_TMPDIR=$root/apptainer-tmp
mkdir -p "$images" "$root/pi" "$root/models" "$root/tools" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
step() { printf '\n===== %s =====\n' "$*"; }

command -v apptainer >/dev/null || module load apptainer
apptainer --version

pull() {  # pull <name> <image>: one .sif for the node's CPU type
  local out=$images/$1.sif
  if [ -f "$out" ]; then echo "already there: $out"; return; fi
  # shortcut: a pull to $WORK can hang at the final rename (probe 2026-11-20); if it sits there after
  # the download, Ctrl-C and run: mv $images/tmp-copy-* $out
  apptainer pull --arch "$arch" "$out" "$2"
}

step "vLLM image ($VLLM_TAG, $arch)"
# If the mirror has no $arch build of this tag, the pull fails here: report the message, do not retry.
pull "vllm-$VLLM_TAG" "$mirror/vllm/vllm-openai:$VLLM_TAG"

step "agent image (node:22, $arch: node, gcc, make, python3)"
pull node22 "$mirror/library/node:22"

# The steps below run tools in images for this frontend's own CPU type (no --arch).
step "Pi $PI_VERSION -> $root/pi"
if [ -f "$root/pi/node_modules/@earendil-works/pi-coding-agent/package.json" ]; then
  echo "already there"
else
  # Pi is bundled JS; its one native module ships prebuilds for linux-x64 and linux-arm64,
  # so an install made here runs on either node type.
  apptainer exec "$mirror/library/node:22" npm install --prefix "$root/pi" --no-fund --no-audit \
    "@earendil-works/pi-coding-agent@$PI_VERSION"
fi

step "proxy dependencies ($wheel_platform, python $PY) -> $pydeps"
if [ -d "$pydeps/httpx2" ]; then
  echo "already there"
else
  # versions from uv.lock; wheels picked for the node's CPU type, not this frontend's
  apptainer exec "$mirror/library/python:$PY-slim" pip install --quiet --target "$pydeps" \
    --platform "$wheel_platform" --python-version "$PY" --only-binary=:all: \
    httpx2==2.16.0 starlette==1.10.0 uvicorn==0.54.0
fi

step "model $MODEL -> $model_dir"
if [ -f "$model_dir/REVISION" ]; then
  echo "already there, revision $(cat "$model_dir/REVISION")"
else
  apptainer exec "$mirror/library/python:$PY-slim" sh -c "
    pip install --quiet --target '$root/tools/hf' huggingface_hub &&
    PYTHONPATH='$root/tools/hf' python -c '
from huggingface_hub import HfApi, snapshot_download
sha = HfApi().model_info(\"$MODEL\").sha  # pin the exact revision so runs are reproducible
snapshot_download(\"$MODEL\", revision=sha, local_dir=\"$model_dir\")
open(\"$model_dir/REVISION\", \"w\").write(sha + \"\\n\")
print(\"revision\", sha)'"
fi

step "record -> $root/setup-$arch.txt"
{
  echo "date: $(date -Is)"
  echo "host: $(hostname)"
  echo "vllm_tag: $VLLM_TAG"
  echo "pi: $(grep -m1 '"version"' "$root/pi/node_modules/@earendil-works/pi-coding-agent/package.json")"
  echo "model: $MODEL @ $(cat "$model_dir/REVISION")"
  (cd "$images" && sha256sum ./*.sif)
} | tee "$root/setup-$arch.txt"
du -sh "$images" "$root/pi" "$pydeps" "$model_dir"
step "done"
