#!/bin/bash
# One perfstack benchmark on a laptop: start the engine container, wait for /metrics,
# run the load + collectors (perf/) in the python container, stop the engine.
#   bash scripts/bench.sh mock [workload]   # fake vLLM, seconds, no download
#   bash scripts/bench.sh cpu  [workload]   # real vLLM on the CPU (vllm-cpu.sif)
#   bash scripts/bench.sh gpu  [workload]   # real vLLM on an NVIDIA GPU (vllm-gpu.sif)
# Run from the repo root, after `bash setup.sh laptop`. Paths: .env/paths.env. Results: ./runs/<date>/<run>/
# Extra perf flags go after the workload, e.g.: bash scripts/bench.sh cpu smoke --set workload.n_requests=16
set -euo pipefail

engine=${1:?usage: bench.sh mock|cpu|gpu [workload] [perf flags...]}
case $engine in mock|cpu|gpu) ;; *) echo "engine must be mock, cpu or gpu"; exit 2 ;; esac
workload=${2:-smoke}
shift $(( $# < 2 ? $# : 2 ))
repo=$(cd "$(dirname "$0")/.." && pwd)
source "$repo/scripts/env.sh"
load_paths                                          # SIF_DIR, HF_HOME, MODEL_DIRS
MODEL=${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}          # small: runs on a CPU or a 4 GB GPU
MAX_LEN=${MAX_LEN:-2048}

# MODEL is a Hugging Face id, a name from config/laptop-models.txt, a model folder, or the name of a
# folder in MODEL_DIRS. A model pulled with scripts/pull_models.py is served at its pinned commit
# and offline: a run never downloads, and never gets different weights than the last one.
mkdir -p "$HF_HOME"
engine_env=(--env "HF_HOME=$HF_HOME" --bind "$HF_HOME") revision_args=() serve=  # --bind: it may be outside $HOME
lock=$repo/config/laptop-models.lock
folder=
if [ -f "$MODEL/config.json" ]; then
  folder=$(cd "$MODEL" && pwd)
else
  found=$(local_models)
  while read -r m; do [ "${m##*/}" != "$MODEL" ] || { folder=$m; break; }; done <<<"$found"
fi
if [ -n "$folder" ]; then
  MODEL=${folder##*/} serve=/model
  engine_env+=(--env HF_HUB_OFFLINE=1 --bind "$folder:/model:ro")
  revision_args=(--served-model-name "$MODEL")
  echo "model $MODEL from $folder (not pinned), context $MAX_LEN"
elif [ -f "$lock" ] && pinned=$(python3 - "$lock" "$MODEL" <<'EOF'
import json, sys
lock, want = json.load(open(sys.argv[1])), sys.argv[2]
hit = lock.get(want) or next((e for e in lock.values() if e["id"] == want), None)
if not hit:
    sys.exit(1)
print(hit["id"], hit["revision"], hit["context"])
EOF
); then
  read -r MODEL revision context <<<"$pinned"
  engine_env+=(--env HF_HUB_OFFLINE=1)
  revision_args=(--revision "$revision" --tokenizer-revision "$revision")
  [ "$MAX_LEN" -gt "$context" ] && MAX_LEN=$context    # the model cannot take more
  echo "model $MODEL at pinned commit ${revision:0:12}, context $MAX_LEN"
fi
serve=${serve:-$MODEL}
PORT=8000
# --userns: works without setuid installs and on more systems; drop it if your install complains
run=(apptainer exec --userns)

[ -f config/workloads/$workload.toml ] || { echo "run from the repo root (no config/workloads/$workload.toml)"; exit 1; }
for sif in python.sif $([ "$engine" = mock ] || echo "vllm-$engine.sif"); do
  [ -f "$SIF_DIR/$sif" ] || { echo "missing $SIF_DIR/$sif: run bash setup.sh laptop"; exit 1; }
done
[ -d "$pydeps" ] || { echo "missing $pydeps: run bash setup.sh laptop"; exit 1; }
set_harness
mkdir -p logs
log=logs/engine-$engine-$(date +%H%M%S).log

# CPU engine: bfloat16 only where the CPU computes it natively (AVX512_BF16 or AMX). Elsewhere
# (most laptops, e.g. Core 7 240H) oneDNN refuses it and the slow fallback times out vLLM's
# first request after 5 min, so every request fails; float32 is the safe default there.
if [ "$engine" = cpu ] && [ -z "${DTYPE:-}" ]; then
  grep -qE 'avx512_bf16|amx_bf16' /proc/cpuinfo && DTYPE=bfloat16 || DTYPE=float32
fi

case $engine in
  mock) PORT=8100 profile=mock
        "${harness[@]}" -m perf.cli mock --port $PORT > "$log" 2>&1 & ;;
  cpu)  profile=vllm-cpu
        # VLLM_CPU_KVCACHE_SPACE: GB of RAM for the KV cache; keep it well under your free RAM
        "${run[@]}" "${engine_env[@]}" --env VLLM_CPU_KVCACHE_SPACE=${KV_GB:-4} "$SIF_DIR/vllm-cpu.sif" \
          vllm serve "$serve" "${revision_args[@]}" --host 127.0.0.1 --port $PORT --dtype "$DTYPE" \
          --max-model-len "$MAX_LEN" --max-num-seqs 16 --enable-prefix-caching > "$log" 2>&1 & ;;
  gpu)  profile=vllm-cpu  # same model and port; the --set flags below fix the labels
        # --nv: the host's NVIDIA driver into the container. Small GPU: lower the memory share.
        "${run[@]}" "${engine_env[@]}" --nv "$SIF_DIR/vllm-gpu.sif" \
          vllm serve "$serve" "${revision_args[@]}" --host 127.0.0.1 --port $PORT --dtype ${DTYPE:-auto} \
          --max-model-len "$MAX_LEN" --max-num-seqs 16 --enable-prefix-caching \
          --gpu-memory-utilization ${GPU_MEM:-0.80} > "$log" 2>&1 & ;;
esac
engine_pid=$!
# stopping the engine makes `wait` return 143 (SIGTERM), and set -e also applies in this trap:
# `|| true`, then exit with the benchmark's own code
trap 'rc=$?; kill $engine_pid 2>/dev/null; wait $engine_pid 2>/dev/null || true; exit $rc' EXIT
echo "engine $engine starting (log: $log)"

# an unpinned Hugging Face id is downloaded at the first start, so allow up to 20 min
for _ in $(seq 240); do
  kill -0 $engine_pid 2>/dev/null || { echo "engine died:"; tail -30 "$log"; exit 1; }
  curl -sf -m 2 http://127.0.0.1:$PORT/metrics | grep -q 'vllm:' && break
  sleep 5
done
curl -sf -m 2 http://127.0.0.1:$PORT/metrics | grep -q 'vllm:' || { echo "engine not up after 20 min"; tail -30 "$log"; exit 1; }
echo "engine up, running workload $workload"

# the manifest must say what the engine really ran with, not what the profile file says
sets=()
if [ "$engine" != mock ]; then
  sets=(--set "server.name=\"laptop-$engine\"" --set "server.model=\"$MODEL\""
        --set "server.max_model_len=$MAX_LEN" --set "server.max_num_seqs=16")
  sets+=(--set "server.dtype=\"${DTYPE:-auto}\"")
  [ "$engine" = gpu ] && sets+=(--set "server.gpu_memory_utilization=${GPU_MEM:-0.80}")
fi
[ "$engine" = gpu ] && set_harness --nv  # so the GPU agent sees NVML instead of going synthetic
"${harness[@]}" -m perf.cli run --model "$profile" --workload "$workload" \
  --base-url http://127.0.0.1:$PORT "${sets[@]}" "$@"
