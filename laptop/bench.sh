#!/bin/bash
# One perfstack benchmark on a laptop: start the engine container, wait for /metrics,
# run the load + collectors from perfstack.sif, stop the engine.
#   bash laptop/bench.sh mock [workload]   # fake vLLM, seconds, no download
#   bash laptop/bench.sh cpu  [workload]   # real vLLM on the CPU (vllm-cpu.sif)
#   bash laptop/bench.sh gpu  [workload]   # real vLLM on an NVIDIA GPU (vllm-gpu.sif)
# Run from the root of a perf_stack checkout (it needs config/). Results: ./runs/<date>/<run>/
# Extra perf flags go after the workload, e.g.: bash laptop/bench.sh cpu smoke --set workload.n_requests=16
set -euo pipefail

engine=${1:?usage: bench.sh mock|cpu|gpu [workload] [perf flags...]}
workload=${2:-smoke}
shift $(( $# < 2 ? $# : 2 ))
SIF_DIR=${SIF_DIR:-$HOME/sif}                       # where the .sif files are
MODEL=${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}          # small: runs on a CPU or a 4 GB GPU
MAX_LEN=${MAX_LEN:-2048}
PORT=8000
# --userns: works without setuid installs and on more systems; drop it if your install complains
run=(apptainer exec --userns)

[ -f config/workloads/$workload.toml ] || { echo "run from a perf_stack checkout (no config/workloads/$workload.toml)"; exit 1; }
mkdir -p logs
log=logs/engine-$engine-$(date +%H%M%S).log

case $engine in
  mock) PORT=8100 profile=mock
        "${run[@]}" "$SIF_DIR/perfstack.sif" perf mock --port $PORT > "$log" 2>&1 & ;;
  cpu)  profile=vllm-cpu
        # VLLM_CPU_KVCACHE_SPACE: GB of RAM for the KV cache; keep it well under your free RAM
        "${run[@]}" --env VLLM_CPU_KVCACHE_SPACE=${KV_GB:-4} "$SIF_DIR/vllm-cpu.sif" \
          vllm serve "$MODEL" --host 127.0.0.1 --port $PORT --dtype bfloat16 \
          --max-model-len "$MAX_LEN" --max-num-seqs 16 --enable-prefix-caching > "$log" 2>&1 & ;;
  gpu)  profile=vllm-cpu  # same model and port; the --set flags below fix the labels
        # --nv: the host's NVIDIA driver into the container. Small GPU: lower the memory share.
        "${run[@]}" --nv "$SIF_DIR/vllm-gpu.sif" \
          vllm serve "$MODEL" --host 127.0.0.1 --port $PORT --dtype ${DTYPE:-auto} \
          --max-model-len "$MAX_LEN" --max-num-seqs 16 --enable-prefix-caching \
          --gpu-memory-utilization ${GPU_MEM:-0.80} > "$log" 2>&1 & ;;
  *) echo "engine must be mock, cpu or gpu"; exit 2 ;;
esac
engine_pid=$!
# stopping the engine makes `wait` return 143 (SIGTERM), and set -e also applies in this trap:
# `|| true`, then exit with the benchmark's own code
trap 'rc=$?; kill $engine_pid 2>/dev/null; wait $engine_pid 2>/dev/null || true; exit $rc' EXIT
echo "engine $engine starting (log: $log)"

# first start downloads the model to ~/.cache/huggingface, so allow up to 20 min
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
  [ "$engine" = gpu ] && sets+=(--set "server.dtype=\"${DTYPE:-auto}\"" --set "server.gpu_memory_utilization=${GPU_MEM:-0.80}")
fi
gpu_flags=()
[ "$engine" = gpu ] && gpu_flags=(--nv)  # so the GPU agent sees NVML instead of going synthetic
"${run[@]}" "${gpu_flags[@]}" "$SIF_DIR/perfstack.sif" perf run --model "$profile" --workload "$workload" \
  --base-url http://127.0.0.1:$PORT "${sets[@]}" "$@"
