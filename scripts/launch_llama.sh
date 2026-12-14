#!/usr/bin/env bash
# Start a llama.cpp server (llama-server) for a measured run, orchestrator-agnostic.
# Counterpart of launch_vllm.sh; the same two things are not cosmetic:
#
#   1. CUDA_VISIBLE_DEVICES is set by UUID, not index (see launch_vllm.sh).
#   2. Clocks are locked and persistence mode enabled, then both are recorded.
#
# Differences to vLLM:
#
#   * llama.cpp is not a Python package, so the path to the llama-server binary
#     must be given (--server-bin or LLAMA_SERVER).
#   * MODEL is either a local .gguf file (passed as -m) or a Hugging Face
#     "repo:quant" reference such as Qwen/Qwen3-4B-GGUF:Q4_K_M (passed as -hf).
#     Downloads go to $HF_HOME/hub; set HF_HOME if your home has a quota.
#   * --metrics is always passed: /metrics is off by default in llama-server and
#     perf_stack cannot measure without it.
#   * The build (version + commit) is recorded, because llama.cpp has no release
#     versioning that pins behaviour; the commit is what makes a run reproducible.
#
# Everything after the script's own flags (or after --) goes to llama-server, e.g.
#   -ngl 99          offload all layers to the GPU
#   --parallel 4     number of slots = concurrent requests
#   -c 16384         total KV-cache context, split across the slots
#
# Local:  LLAMA_SERVER=/tmp/$USER/llama-build/bin/llama-server \
#         MODEL=Qwen/Qwen3-4B-GGUF:Q4_K_M OUT_DIR=./run \
#         scripts/launch_llama.sh -- -ngl 99 --parallel 4 -c 16384
# Slurm:  srun --overlap --gres=gpu:N scripts/launch_llama.sh --server-bin ... -- ...
set -euo pipefail

LLAMA_SERVER="${LLAMA_SERVER:-}"
MODEL="${MODEL:-}"
HOST="${HOST:-127.0.0.1}"           # llama-server has no auth by default: stay local unless asked
PORT="${PORT:-8000}"
GPU_UUIDS="${GPU_UUIDS:-}"          # comma-separated; empty = all visible
LOCK_CLOCKS="${LOCK_CLOCKS:-0}"
OUT_DIR="${OUT_DIR:-.}"

# Accept the settings as flags as well as env vars, then stop consuming argv so
# the rest passes through to llama-server.
while [[ $# -gt 0 ]]; do
  case "$1" in
    --server-bin)  LLAMA_SERVER="$2"; shift 2 ;;
    --model)       MODEL="$2"; shift 2 ;;
    --host)        HOST="$2"; shift 2 ;;
    --port)        PORT="$2"; shift 2 ;;
    --lock-clocks) LOCK_CLOCKS=1; shift ;;
    --gpu-uuids)   GPU_UUIDS="$2"; shift 2 ;;
    --out-dir)     OUT_DIR="$2"; shift 2 ;;
    --) shift; break ;;
    *) break ;;
  esac
done

[[ -n "$LLAMA_SERVER" ]] || { echo "ERROR: set LLAMA_SERVER or pass --server-bin PATH" >&2; exit 2; }
[[ -x "$LLAMA_SERVER" ]] || { echo "ERROR: not an executable: $LLAMA_SERVER" >&2; exit 2; }
[[ -n "$MODEL" ]]        || { echo "ERROR: set MODEL or pass --model (file.gguf or repo:quant)" >&2; exit 2; }

if [[ -f "$MODEL" ]]; then
  MODEL_ARGS=(-m "$MODEL")
else
  MODEL_ARGS=(-hf "$MODEL")
fi

mkdir -p "$OUT_DIR"

if [[ -n "$GPU_UUIDS" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPU_UUIDS"
fi

# --version exits after printing the build; a failure here means the binary
# cannot even load its shared libraries, which is better reported now.
"$LLAMA_SERVER" --version > "$OUT_DIR/llama_build.txt" 2>&1 \
  || echo "WARN: '$LLAMA_SERVER --version' failed, see $OUT_DIR/llama_build.txt" >&2

if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.total,power.limit \
             --format=csv > "$OUT_DIR/gpus.csv"
  nvidia-smi topo -m > "$OUT_DIR/topo.txt" 2>/dev/null || true
  if [[ "$LOCK_CLOCKS" == "1" ]]; then
    # needs root; a failure is reported, never silently ignored
    sudo nvidia-smi -pm 1 || echo "WARN: could not enable persistence mode" >&2
    MAXCLK=$(nvidia-smi --query-gpu=clocks.max.sm --format=csv,noheader,nounits | head -1)
    sudo nvidia-smi -lgc "$MAXCLK,$MAXCLK" || echo "WARN: could not lock clocks" >&2
    echo "locked_sm_clock_mhz=$MAXCLK" > "$OUT_DIR/clocks.txt"
  fi
else
  echo "WARN: no nvidia-smi; GPU metadata will be missing from the manifest" >&2
fi

CMD=("$LLAMA_SERVER" "${MODEL_ARGS[@]}" --host "$HOST" --port "$PORT" --metrics "$@")

# The pass-through flags (-ngl, --parallel, -c, ...) decide throughput and
# latency, so the exact command line is part of the run's metadata.
printf '%q ' "${CMD[@]}" > "$OUT_DIR/launch_cmd.txt"
echo >> "$OUT_DIR/launch_cmd.txt"

exec "${CMD[@]}"
