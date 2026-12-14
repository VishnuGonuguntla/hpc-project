#!/bin/bash -l
#SBATCH --job-name=void-smoke
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --signal=B:USR1@300
#SBATCH --output=slurm/void-smoke-%j.out
#SBATCH --export=NONE
unset SLURM_EXPORT_ENV
# Job 1 smoke test: vLLM + our proxy on one GPU node, no agent yet. Submit from the repo root, after
# slurm/setup.sh, adding the node or partition for your cluster, e.g.:
#   sbatch -w gracehop1 slurm/job1-smoke.sbatch           # Testcluster
#   sbatch -p a100 slurm/job1-smoke.sbatch                # TinyGPU
# Checks: vLLM answers through the proxy, llm.jsonl gets a line per request, vLLM refuses calls
# without the per-job key, the agent image has no internet and no Slurm commands.
# Results: $WORK/void/runs/<jobid>/ (checks.txt, manifest.json, llm.jsonl, vllm.log, proxy.log).

VLLM_TAG=${VLLM_TAG:-v0.26.0}
MODEL_NAME=${MODEL_NAME:-Qwen3-4B}

started=$(date +%s)
status=failed
fails=0
pids=()

repo=$SLURM_SUBMIT_DIR
root=$WORK/void
case $(uname -m) in aarch64) arch=arm64 ;; x86_64) arch=amd64 ;; *) arch=$(uname -m) ;; esac
images=$root/images/$arch
vllm_sif=$images/vllm-$VLLM_TAG.sif
agent_sif=$images/node22.sif
model_dir=$root/models/$MODEL_NAME
pydeps=$root/pydeps/$arch
run=$root/runs/$SLURM_JOB_ID

for f in "$repo/record/llm_proxy.py" "$vllm_sif" "$agent_sif" "$model_dir/REVISION" "$pydeps/httpx2"; do
  [ -e "$f" ] || { echo "FATAL: missing $f (submit from the repo root, after slurm/setup.sh $arch)"; exit 1; }
done
command -v apptainer >/dev/null || module load apptainer
# --workdir puts each container's /tmp on node disk instead of a 64 MiB tmpfs (probe 158794)
scratch=$(mktemp -d -p "${TMPDIR:-/tmp}" void-smoke.XXXX)
mkdir -p "$run" "$scratch/vllm/home" "$scratch/proxy" "$scratch/agent/home"
echo "run folder: $run"

finish() {  # write the manifest first, then stop everything (the PID namespace takes the children along)
  trap - EXIT USR1
  cat > "$run/manifest.json" <<EOF
{"job": "$SLURM_JOB_ID", "kind": "smoke", "status": "$status", "failed_checks": $fails,
 "node": "$(hostname)", "arch": "$arch", "vllm_tag": "$VLLM_TAG",
 "model": "$MODEL_NAME", "model_revision": "$(cat "$model_dir/REVISION")",
 "started": $started, "ended": $(date +%s), "job_end_time": "${SLURM_JOB_END_TIME:-}"}
EOF
  # bounded stop: vLLM ignored TERM while still starting and wait hung until the walltime (job 161832)
  for p in "${pids[@]}"; do kill -TERM "$p" 2>/dev/null; done
  for _ in $(seq 30); do kill -0 "${pids[@]}" 2>/dev/null || break; sleep 1; done
  for p in "${pids[@]}"; do kill -KILL "$p" 2>/dev/null; wait "$p" 2>/dev/null; done
  rm -rf "$scratch"
  echo "status: $status ($fails failed checks)"
}
trap finish EXIT
trap 'status=timeout; echo "deadline signal at $(date +%T), stopping"; exit' USR1

check() {  # check <name> <command...>: record PASS/FAIL, keep going
  local name=$1; shift
  if "$@"; then echo "PASS $name" | tee -a "$run/checks.txt"
  else echo "FAIL $name" | tee -a "$run/checks.txt"; fails=$((fails + 1)); fi
}

# per-job key: only vLLM and the proxy get it, via APPTAINERENV_* so it never appears on a command line
key=$(head -c 32 /dev/urandom | base64 | tr -dc 'A-Za-z0-9')

echo "===== vLLM $VLLM_TAG, $MODEL_NAME"
# own writable $HOME: vLLM, FlashInfer and Triton write caches under ~ (job 161577 failed on read-only /home/hpc)
APPTAINERENV_VLLM_API_KEY=$key APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_VLLM_NO_USAGE_STATS=1 \
APPTAINERENV_DO_NOT_TRACK=1 \
  apptainer exec --nv --cleanenv --containall --workdir "$scratch/vllm" --home "$scratch/vllm/home:/home/void" \
  --bind "$model_dir:/model:ro" \
  "$vllm_sif" vllm serve /model --served-model-name "$MODEL_NAME" --host 127.0.0.1 --port 8000 \
  --max-model-len 32768 --enable-auto-tool-choice --tool-call-parser hermes \
  > "$run/vllm.log" 2>&1 &
pids+=($!)
vllm_pid=$!

echo "===== proxy"
APPTAINERENV_UPSTREAM_API_KEY=$key APPTAINERENV_PYTHONPATH=/pydeps \
  apptainer exec --cleanenv --containall --workdir "$scratch/proxy" \
  --bind "$repo/record:/record:ro" --bind "$pydeps:/pydeps:ro" --bind "$run:/out" \
  "$vllm_sif" python3 /record/llm_proxy.py --upstream http://127.0.0.1:8000 --port 8400 \
  --log /out/llm.jsonl > "$run/proxy.log" 2>&1 &
pids+=($!)

echo "===== waiting for vLLM (up to 15 min)"
ready=0
for _ in $(seq 180); do
  kill -0 "$vllm_pid" 2>/dev/null || break
  curl -sf -m 2 http://127.0.0.1:8000/health >/dev/null && { ready=1; break; }
  sleep 5 & wait $!  # wait, not sleep, so USR1 is handled at once
done
check "vllm up after $(( $(date +%s) - started )) s" test $ready = 1
[ $ready = 1 ] || { grep -m1 -A40 -E "Traceback|Error" "$run/vllm.log"; exit 1; }  # first error, not the last lines

echo "===== checks"
models=$(curl -s -m 30 -H "Authorization: Bearer void" http://127.0.0.1:8400/v1/models)
check "models via proxy" grep -q "\"$MODEL_NAME\"" <<<"$models"

chat=$(curl -sN -m 120 http://127.0.0.1:8400/v1/chat/completions -H "Authorization: Bearer void" \
  -H 'Content-Type: application/json' \
  -d "{\"model\": \"$MODEL_NAME\", \"stream\": true, \"max_tokens\": 64,
       \"messages\": [{\"role\": \"user\", \"content\": \"Say hello in five words.\"}]}")
check "streamed chat via proxy" grep -q 'data: \[DONE\]' <<<"$chat"

direct=$(curl -s -m 30 -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/v1/models)
check "vLLM refuses calls without the key (got $direct)" test "$direct" = 401

check "llm.jsonl has one line per request" test "$(wc -l < "$run/llm.jsonl")" -eq 2
check "key not in llm.jsonl" bash -c "! grep -qF '$key' '$run/llm.jsonl'"

A=(apptainer exec --cleanenv --containall --workdir "$scratch/agent" --home "$scratch/agent/home:/home/void" "$agent_sif")
# 000 = no connection; anything else is an HTTP answer from outside the node
for url in https://pypi.org https://huggingface.co http://example.com; do
  code=$("${A[@]}" curl -s -m 5 -o /dev/null -w '%{http_code}' "$url")
  check "agent image: no internet ($url -> ${code:-none})" test "${code:-000}" = 000
done
check "agent image: no Slurm commands" bash -c "! ${A[*]} sh -c 'command -v sbatch srun squeue'"

echo "===== versions"
apptainer exec --cleanenv "$vllm_sif" python3 -c \
  'import sys, vllm; print("python", sys.version.split()[0], "| vllm", vllm.__version__)' | tee "$run/versions.txt"
"${A[@]}" sh -c 'echo "node $(node --version) | $(gcc --version | head -1)"' | tee -a "$run/versions.txt"
apptainer exec --nv --cleanenv "$vllm_sif" nvidia-smi --query-gpu=name,memory.total,driver_version \
  --format=csv,noheader | tee -a "$run/versions.txt"

[ $fails = 0 ] && status=ok
