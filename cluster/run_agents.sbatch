#!/bin/bash
# For every model in models.txt: start vLLM on the GPU, run the agents, stop vLLM.
# Submit from the repository root (add --partition=... if your cluster needs it):
#     STORE=/path/to/your/scratch/hpc-agents sbatch cluster/run_agents.sbatch
#SBATCH --job-name=hpc-agents
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out
set -uo pipefail

STORE="${STORE:?Set STORE to the same folder as in setup.sh}"
REPEATS="${REPEATS:-3}"
REPO="$SLURM_SUBMIT_DIR"
OUT="$REPO/results/job-$SLURM_JOB_ID"
PORT=$((20000 + SLURM_JOB_ID % 20000))     # avoids clashes with other users on the node
SERVER=""
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee "$OUT/gpu.csv"

stop_server() {
    if [ -n "$SERVER" ]; then
        kill "$SERVER" 2>/dev/null
        wait "$SERVER" 2>/dev/null
        SERVER=""
    fi
}
trap stop_server EXIT

wait_for_server() {     # loading a model takes minutes; give up after 15
    for _ in $(seq 180); do
        curl --noproxy '*' -sf "http://127.0.0.1:$PORT/health" > /dev/null && return 0
        kill -0 "$SERVER" 2>/dev/null || return 1      # the server process died
        sleep 5
    done
    return 1
}

while read -r model options <&3; do
    case "$model" in ""|\#*) continue ;; esac
    log="$OUT/vllm_${model//\//_}.log"
    echo "=== $model (server log: $log)"

    # --nv gives the container access to the NVIDIA GPU.
    # 127.0.0.1 means: only programs on this node can reach the server.
    # $options is unquoted on purpose: it holds several words.
    apptainer exec --nv --bind "$STORE" \
        --env "HF_HOME=$STORE/hf,HF_HUB_OFFLINE=1,PYTHONNOUSERSITE=1" \
        "$STORE/vllm.sif" vllm serve "$model" --host 127.0.0.1 --port "$PORT" \
        --max-model-len 32768 --enable-auto-tool-choice $options > "$log" 2>&1 &
    SERVER=$!

    if wait_for_server; then
        for mode in native text; do
            # --containall hides your home and environment from the agent.
            # The repository is read-only (:ro); only /results can be written.
            apptainer exec --containall --bind "$REPO:/work:ro,$OUT:/results" \
                "$STORE/agent.sif" python3 -u /work/harness/agent.py \
                --base-url "http://127.0.0.1:$PORT/v1" --model "$model" --mode "$mode" \
                --repeats "$REPEATS" --max-tokens 8192 --out /results
        done
        # vLLM's own measurements (throughput, latency, cache use)
        curl --noproxy '*' -s "http://127.0.0.1:$PORT/metrics" > "${log%.log}.metrics"
    else
        echo "Server did not start. Last lines of its log:"
        tail -20 "$log"
    fi
    stop_server
done 3< "$REPO/cluster/models.txt"

apptainer exec --containall --bind "$REPO:/work:ro,$OUT:/results" \
    "$STORE/agent.sif" python3 /work/harness/summarize.py /results
