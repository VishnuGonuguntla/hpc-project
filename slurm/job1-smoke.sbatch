#!/bin/bash -l
#SBATCH --job-name=void-smoke
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --signal=B:USR1@300
#SBATCH --output=slurm/void-smoke-%j.out
#SBATCH --export=NONE
unset SLURM_EXPORT_ENV
# Job 1 smoke test: vLLM + our proxy on one GPU node, no agent. Submit from the repo root, after
# slurm/setup.sh, choosing a GPU node:
#   sbatch -w blackultra1 slurm/job1-smoke.sbatch                   # Testcluster (no GPU gres there)
#   sbatch -p a100 --gres=gpu:a100:1 slurm/job1-smoke.sbatch        # TinyGPU
# Checks: vLLM answers through the proxy, llm.jsonl gets a line per request, vLLM refuses calls
# without the per-job key and the proxy without its client key, the key is not logged, the agent
# image has no Slurm commands.
# Results: $WORK/void/runs/<jobid>/ (checks.txt, manifest.json, versions.txt, llm.jsonl, vllm.log, proxy.log).

source "$SLURM_SUBMIT_DIR/slurm/common.sh" || exit 1
fails=null  # no checks ran yet
manifest_extra() { echo "\"kind\": \"smoke\", \"failed_checks\": $fails,"; }

check() {  # check <name> <command...>: record PASS/FAIL, keep going
  local name=$1; shift
  if "$@"; then echo "PASS $name" | tee -a "$run/checks.txt"
  else echo "FAIL $name" | tee -a "$run/checks.txt"; fails=$((fails + 1)); fi
}

proxy_curl() { curl -s -H @<(printf 'Authorization: Bearer %s' "$client_key") "$@"; }  # key not in argv
key_not_logged() { ! grep -qFf <(printf '%s' "$key") "$run/llm.jsonl"; }

require
begin
start_model
fails=0

echo "===== checks"
models=$(proxy_curl -m 30 "http://127.0.0.1:$proxy_port/v1/models")
check "models via proxy" grep -q "\"$MODEL_NAME\"" <<<"$models"

chat=$(proxy_curl -N -m 120 "http://127.0.0.1:$proxy_port/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\": \"$MODEL_NAME\", \"stream\": true, \"max_tokens\": 64,
       \"messages\": [{\"role\": \"user\", \"content\": \"Say hello in five words.\"}]}")
check "streamed chat via proxy" grep -q 'data: \[DONE\]' <<<"$chat"

direct=$(curl -s -m 30 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$vllm_port/v1/models")
check "vLLM refuses calls without the key (got $direct)" test "$direct" = 401
open=$(curl -s -m 30 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$proxy_port/v1/models")
check "proxy refuses calls without the client key (got $open)" test "$open" = 401

check "llm.jsonl has one line per request" test "$(wc -l < "$run/llm.jsonl")" -eq 2
check "key not in llm.jsonl" key_not_logged
check "agent image: no Slurm commands" bash -c "! ${A[*]} $agent_sif sh -c 'command -v sbatch srun squeue'"
probe_internet

echo "===== versions"
apptainer exec --cleanenv "$vllm_sif" python3 -c \
  'import sys, vllm; print("python", sys.version.split()[0], "| vllm", vllm.__version__)' | tee "$run/versions.txt"
"${A[@]}" "$agent_sif" sh -c 'echo "node $(node --version) | $(gcc --version | head -1)"' | tee -a "$run/versions.txt"
apptainer exec --nv --cleanenv "$vllm_sif" nvidia-smi --query-gpu=name,memory.total,driver_version \
  --format=csv,noheader | tee -a "$run/versions.txt"

[ $fails = 0 ] && status=ok
