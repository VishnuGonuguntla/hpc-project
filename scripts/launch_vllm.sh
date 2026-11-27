#!/usr/bin/env bash
# Start a vLLM server for a measured run, orchestrator-agnostic.
#
# Two things here are not cosmetic:
#
#   1. CUDA_VISIBLE_DEVICES is set by UUID, not index. Index-based pinning is the
#      classic way to silently mislabel which GPU did the work, because index
#      order depends on CUDA_DEVICE_ORDER and on which devices are visible.
#   2. Clocks are locked and persistence mode enabled, then both are recorded.
#      An A40 in particular will otherwise drift its clocks between runs and the
#      regression looks like a code change.
#
# Slurm:      srun --overlap --gres=gpu:N scripts/launch_vllm.sh ...
# Kubernetes: use this as the container command; the node agent is a DaemonSet.
set -euo pipefail

MODEL="${MODEL:?set MODEL}"
PORT="${PORT:-8000}"
GPU_UUIDS="${GPU_UUIDS:-}"          # comma-separated; empty = all visible
LOCK_CLOCKS="${LOCK_CLOCKS:-0}"
OUT_DIR="${OUT_DIR:-.}"

# Accept --lock-clocks / --gpu-uuids as flags as well as env vars, then stop
# consuming argv so the rest passes through to `vllm serve`.
while [[ $# -gt 0 ]]; do
  case "$1" in
    --lock-clocks) LOCK_CLOCKS=1; shift ;;
    --gpu-uuids)   GPU_UUIDS="$2"; shift 2 ;;
    --out-dir)     OUT_DIR="$2"; shift 2 ;;
    --) shift; break ;;
    *) break ;;
  esac
done

if [[ -n "$GPU_UUIDS" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPU_UUIDS"
fi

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

exec vllm serve "$MODEL" \
  --host 0.0.0.0 --port "$PORT" \
  "$@"
