#!/bin/bash -l
#SBATCH --job-name=void-agent
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=8
#SBATCH --signal=B:USR1@300
#SBATCH --output=slurm/void-agent-%j.out
#SBATCH --export=NONE
unset SLURM_EXPORT_ENV
# Job 2: the agent (Pi) solves one task in its sandbox, model = vLLM through our proxy.
# Submit from the repo root, after slurm/setup.sh, choosing a GPU node:
#   sbatch -w blackultra1 slurm/job2-agent.sbatch                   # Testcluster (no GPU gres there)
#   sbatch -p a100 --gres=gpu:a100:1 slurm/job2-agent.sbatch        # TinyGPU
#   sbatch ... --export=NONE,TASK=hello-edit slurm/job2-agent.sbatch
# Results in $WORK/void/runs/<jobid>/: manifest.json, llm.jsonl (every model request), pi.jsonl
# (every agent event and tool call), sandbox/ (the files after the run), session/, vllm.log, check.txt.
# Status: ok (agent finished), failed, or timeout (stopped STOP_BEFORE s before the walltime).
# The task's check.py decides "passed" separately.

source "$SLURM_SUBMIT_DIR/slurm/common.sh" || exit 1
TASK=${TASK:-hello-edit}
STOP_BEFORE=${STOP_BEFORE:-300}  # keep equal to --signal=B:USR1@<s> above
task_dir=$repo/tasks/$TASK
pi_pkg=$root/pi/node_modules/@earendil-works/pi-coding-agent/package.json
pi_rc=
passed=
manifest_extra() {
  echo "\"kind\": \"agent\", \"task\": \"$TASK\", \"passed\": ${passed:-null}, \"pi_exit\": ${pi_rc:-null},
 \"pi\": \"$(grep -m1 '"version"' "$pi_pkg" | tr -dc '0-9.')\","
}

require "$repo/slurm/agent.md" "$task_dir/prompt.md" "$task_dir/check.py" "$pi_pkg"
begin
mkdir -p "$run/sandbox" "$run/session" "$run/pi-config"
start_model --reasoning-parser qwen3
probe_internet

echo "===== agent: Pi on task $TASK"
cp -r "$task_dir/files/." "$run/sandbox/"
cat > "$run/pi-config/models.json" <<EOF
{"providers": {"void": {"api": "openai-completions", "baseUrl": "http://127.0.0.1:$proxy_port/v1", "apiKey": "$client_key",
  "models": [{"id": "$MODEL_NAME", "contextWindow": 32768, "reasoning": true}]}}}
EOF
# backup for the deadline signal: stop the agent STOP_BEFORE s before the walltime
budget=$(( ${SLURM_JOB_END_TIME:-$(( $(date +%s) + 3600 ))} - $(date +%s) - STOP_BEFORE ))
echo "agent time budget: $budget s"
APPTAINERENV_PI_CODING_AGENT_DIR=/pi-config \
  timeout -k 30 "$budget" "${A[@]}" \
  --bind "$run/sandbox:/sandbox" --bind "$run/session:/session" --bind "$run/pi-config:/pi-config" \
  --bind "$root/pi:/opt/pi:ro" --bind "$repo/slurm/agent.md:/void/agent.md:ro" --pwd /sandbox \
  "$agent_sif" /opt/pi/node_modules/.bin/pi --provider void --model "$MODEL_NAME" \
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
# time limit: a hanging check would also block the deadline signal
timeout -k 10 120 \
  apptainer exec --cleanenv --containall --bind "$task_dir:/task:ro" --bind "$run/sandbox:/sandbox:ro" \
  "$vllm_sif" python3 /task/check.py /sandbox | tee "$run/check.txt"
[ "${PIPESTATUS[0]}" = 0 ] && passed=true || passed=false
