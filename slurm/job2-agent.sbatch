#!/bin/bash -l
#SBATCH --job-name=void-agent
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --signal=B:USR1@300
#SBATCH --output=slurm/void-agent-%j.out
#SBATCH --export=NONE
unset SLURM_EXPORT_ENV
# Job 2: the agent (Pi) solves one task in its sandbox, model = vLLM through our proxy.
# Submit from the repo root, after slurm/setup.sh, e.g.:
#   sbatch -w gracehop1 slurm/job2-agent.sbatch
#   sbatch -w gracehop1 --export=NONE,TASK=hello-edit slurm/job2-agent.sbatch
# Results in $WORK/void/runs/<jobid>/: manifest.json, llm.jsonl (every model request), pi.jsonl
# (every agent event and tool call), sandbox/ (the files after the run), session/, vllm.log.
# Status: ok (agent finished), failed, or timeout (stopped STOP_BEFORE s before the walltime).
# The task's check.py decides "passed" separately.

VLLM_TAG=${VLLM_TAG:-v0.26.0}
MODEL_NAME=${MODEL_NAME:-Qwen3-4B}
TASK=${TASK:-hello-edit}
STOP_BEFORE=${STOP_BEFORE:-300}  # keep equal to --signal=B:USR1@<s> above

started=$(date +%s)
status=failed
pi_rc=
passed=
internet=unknown
pids=()

repo=$SLURM_SUBMIT_DIR
root=$WORK/void
case $(uname -m) in aarch64) arch=arm64 ;; x86_64) arch=amd64 ;; *) arch=$(uname -m) ;; esac
images=$root/images/$arch
vllm_sif=$images/vllm-$VLLM_TAG.sif
agent_sif=$images/node22.sif
model_dir=$root/models/$MODEL_NAME
pydeps=$root/pydeps/$arch
task_dir=$repo/tasks/$TASK
run=$root/runs/$SLURM_JOB_ID

for f in "$repo/record/llm_proxy.py" "$repo/slurm/agent.md" "$task_dir/prompt.md" "$task_dir/check.py" \
         "$vllm_sif" "$agent_sif" "$model_dir/REVISION" "$pydeps/httpx2" "$root/pi/node_modules/.bin/pi"; do
  [ -e "$f" ] || { echo "FATAL: missing $f (submit from the repo root, after slurm/setup.sh $arch)"; exit 1; }
done
command -v apptainer >/dev/null || module load apptainer
# --workdir puts each container's /tmp on node disk instead of a 64 MiB tmpfs (probe 158794);
# --home gives each container a writable empty $HOME (job 161577 failed on read-only /home/hpc)
scratch=$(mktemp -d -p "${TMPDIR:-/tmp}" void-agent.XXXX)
mkdir -p "$run/sandbox" "$run/session" "$run/pi-config" "$scratch/vllm/home" "$scratch/proxy" "$scratch/agent/home"
echo "run folder: $run"

finish() {  # write the manifest first, then stop everything (the PID namespace takes the children along)
  trap - EXIT USR1
  cat > "$run/manifest.json" <<EOF
{"job": "$SLURM_JOB_ID", "kind": "agent", "status": "$status", "task": "$TASK",
 "passed": ${passed:-null}, "pi_exit": ${pi_rc:-null}, "internet": "$internet",
 "node": "$(hostname)", "arch": "$arch", "vllm_tag": "$VLLM_TAG",
 "model": "$MODEL_NAME", "model_revision": "$(cat "$model_dir/REVISION")",
 "pi": "$(grep -m1 '"version"' "$root/pi/node_modules/@earendil-works/pi-coding-agent/package.json" | tr -dc '0-9.')",
 "started": $started, "ended": $(date +%s), "job_end_time": "${SLURM_JOB_END_TIME:-}"}
EOF
  # bounded stop: vLLM ignored TERM while still starting and wait hung until the walltime (job 161832)
  for p in "${pids[@]}"; do kill -TERM "$p" 2>/dev/null; done
  for _ in $(seq 30); do kill -0 "${pids[@]}" 2>/dev/null || break; sleep 1; done
  for p in "${pids[@]}"; do kill -KILL "$p" 2>/dev/null; wait "$p" 2>/dev/null; done
  rm -rf "$scratch"
  echo "status: $status, passed: ${passed:-null}"
}
trap finish EXIT
trap 'status=timeout; echo "deadline signal at $(date +%T), stopping"; exit' USR1

# per-job key: only vLLM and the proxy get it, via APPTAINERENV_* so it never appears on a command line
key=$(head -c 32 /dev/urandom | base64 | tr -dc 'A-Za-z0-9')

echo "===== vLLM $VLLM_TAG, $MODEL_NAME"
APPTAINERENV_VLLM_API_KEY=$key APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_VLLM_NO_USAGE_STATS=1 \
APPTAINERENV_DO_NOT_TRACK=1 \
  apptainer exec --nv --cleanenv --containall --workdir "$scratch/vllm" --home "$scratch/vllm/home:/home/void" \
  --bind "$model_dir:/model:ro" \
  "$vllm_sif" vllm serve /model --served-model-name "$MODEL_NAME" --host 127.0.0.1 --port 8000 \
  --max-model-len 32768 --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 \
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
[ $ready = 1 ] || { echo "vLLM did not come up:"; grep -m1 -A40 -E "Traceback|Error" "$run/vllm.log"; exit 1; }
echo "vLLM up after $(( $(date +%s) - started )) s"

echo "===== agent: Pi on task $TASK"
cp -r "$task_dir/files/." "$run/sandbox/"
cat > "$run/pi-config/models.json" <<EOF
{"providers": {"void": {"api": "openai-completions", "baseUrl": "http://127.0.0.1:8400/v1", "apiKey": "void",
  "models": [{"id": "$MODEL_NAME", "contextWindow": 32768, "reasoning": true}]}}}
EOF
A=(apptainer exec --cleanenv --containall --workdir "$scratch/agent" --home "$scratch/agent/home:/home/void"
   --bind "$run/sandbox:/sandbox" --bind "$run/session:/session" --bind "$run/pi-config:/pi-config"
   --bind "$root/pi:/opt/pi:ro" --bind "$repo/slurm/agent.md:/void/agent.md:ro" --pwd /sandbox "$agent_sif")

# recorded, not blocked: 000 = no connection
code=$("${A[@]}" curl -s -m 5 -o /dev/null -w '%{http_code}' http://example.com)
[ "${code:-000}" = 000 ] && internet=no || internet="yes (example.com -> $code)"
echo "internet from the agent container: $internet"

# backup for the deadline signal: stop the agent STOP_BEFORE s before the walltime
budget=$(( ${SLURM_JOB_END_TIME:-$(( $(date +%s) + 3600 ))} - $(date +%s) - STOP_BEFORE ))
echo "agent time budget: $budget s"
APPTAINERENV_PI_CODING_AGENT_DIR=/pi-config \
  timeout -k 30 "$budget" "${A[@]}" /opt/pi/node_modules/.bin/pi --provider void --model "$MODEL_NAME" \
  --no-context-files --append-system-prompt /void/agent.md --session-dir /session \
  --mode json "$(cat "$task_dir/prompt.md")" \
  > "$run/pi.jsonl" 2> "$run/pi.stderr.log" &
pi_pid=$!
pids+=($pi_pid)
wait $pi_pid
pi_rc=$?
case $pi_rc in
  0) status=ok ;;
  124|137) status=timeout ;;
  *) status=failed; tail -20 "$run/pi.stderr.log" ;;
esac
echo "Pi exit code $pi_rc, $(wc -l < "$run/llm.jsonl") model requests"

echo "===== check"
apptainer exec --cleanenv --containall --bind "$task_dir:/task:ro" --bind "$run/sandbox:/sandbox:ro" \
  "$vllm_sif" python3 /task/check.py /sandbox | tee "$run/check.txt"
[ "${PIPESTATUS[0]}" = 0 ] && passed=true || passed=false
