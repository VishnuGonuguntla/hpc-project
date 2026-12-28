# Shared code of setup.sh, run.sbatch and agent.sh: paths and the steps of a run.
# Engine and agent are switch points (start_engine, run_agent; setup.sh: install_*); add a case there.
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$repo/slurm/config.env"

if [ -z "${arch:-}" ]; then
  case $(uname -m) in aarch64) arch=arm64 ;; x86_64) arch=amd64 ;; *) arch=$(uname -m) ;; esac
fi
PY=3.12  # python of the tools image; pydeps are built for it
root=$WORK/void
images=$root/images/$arch
tools_sif=$images/python$PY.sif  # proxy and task checks
pydeps=$root/pydeps/$arch
model_dir=$root/models/$MODEL_NAME
results=$root/results            # one folder per run, see begin
endpoints=$root/endpoints        # engine port + key of running serve jobs, for agent.sh

case $ENGINE in
  vllm) engine_sif=$images/vllm-$ENGINE_TAG.sif ;;
  *) echo "FATAL: ENGINE=$ENGINE not supported"; exit 1 ;;
esac
case $AGENT in  # npm package; all run in node22.sif (node, gcc, make, python3)
  pi) agent_pkg=@earendil-works/pi-coding-agent ;;
  opencode) agent_pkg=opencode-ai ;;
  codex) agent_pkg=@openai/codex ;;
  *) echo "FATAL: AGENT=$AGENT not supported"; exit 1 ;;
esac
agent_sif=$images/node22.sif agent_dir=$root/agents/$AGENT-$AGENT_VERSION
agent_ready=$agent_dir/node_modules/$agent_pkg/package.json

require() {  # require [file...]: stop at once if setup.sh has not run
  local f
  local perf_deps=
  [ "$PERF" = 1 ] && perf_deps=$pydeps/pyarrow
  for f in "$engine_sif" "$agent_sif" "$agent_ready" "$tools_sif" "$model_dir/REVISION" "$pydeps/httpx2" $perf_deps "$@"; do
    [ -e "$f" ] || { echo "FATAL: missing $f (run slurm/setup.sh $arch first)"; exit 1; }
  done
  command -v apptainer >/dev/null || module load apptainer
  if [ "$CPU_STATS" = 1 ] && ! command -v python3 >/dev/null; then
    echo "no python3 on this host, so no CPU stats (CPU_STATS=0)"; CPU_STATS=0
  fi
}

new_key() { head -c 32 /dev/urandom | base64 | tr -dc 'A-Za-z0-9'; }

free_port() {  # shortcut: another process can take the port before we bind it; the wait then fails
  local p
  while p=$((20000 + RANDOM % 30000)); (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null; do :; done
  echo "$p"
}

box() {  # box <name> <apptainer exec args...>: container with its own /tmp and $HOME under $scratch
  local name=$1; shift
  mkdir -p "$scratch/$name/home"
  # box_wrap (a caller's local): a host command in front, e.g. record/rusage.py
  local cmd=(${box_wrap[@]+"${box_wrap[@]}"} apptainer exec --cleanenv --containall --workdir "$scratch/$name"
             --home "$scratch/$name/home:/home/void" "$@")
  # started with &: replace the subshell, so $! is apptainer itself and the stop signals reach it
  if [ "$BASHPID" != "$$" ]; then exec "${cmd[@]}"; else "${cmd[@]}"; fi
}

begin() {  # begin <mode> <task>: results folder $out, scratch, keys; on exit or stop signal: finish
  mode=$1 task=$2 started=$(date +%s) status=failed internet=unknown pids=() agents=()
  local who=$ENGINE
  case $mode in agent|chat) who=${AGENT}_$ENGINE ;; esac
  mkdir -p "$results"
  # XXXX: agent.sh runs started in the same second get their own folder
  out=$(mktemp -d "$results/$(date +%Y-%m-%d_%H%M%S)_${SLURM_JOB_ID}_${who}_${MODEL_NAME}_${task}_XXXX")
  chmod 755 "$out"  # mktemp makes it 700; the team reads results
  run_id=${out##*/}
  scratch=$(mktemp -d -p "${TMPDIR:-/tmp}" void.XXXX)
  echo "results: $out"
  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
  commit=$(git -C "$repo" describe --always --dirty 2>/dev/null)
  trap finish EXIT
  trap 'status=timeout; echo "deadline signal at $(date +%T), stopping"; exit' USR1
  trap stopped INT TERM
  # never on a command line: upstream_key engine <- proxy (agent.sh gets it from the serve job),
  # client_key proxy <- agent
  upstream_key=${upstream_key:-$(new_key)} client_key=$(new_key)
}

stopped() { status=stopped; echo "stopped (Ctrl-C or scancel) at $(date +%T)"; exit; }

finish() {  # manifest first, then stop: agents, perf_stack, then TERM, up to 30 s, KILL
  trap - EXIT
  trap '' USR1 INT TERM  # a late signal must not kill the cleanup
  case $mode in serve|batch) rm -f "$endpoints/$SLURM_JOB_ID.env" ;; esac
  write_manifest
  # agent.sh runs of a batch stop themselves and write their own manifest: pass on the deadline
  local sig=TERM
  [ "$status" = timeout ] && sig=USR1
  for p in "${agents[@]}"; do kill -"$sig" "$p" 2>/dev/null; done
  for _ in $(seq 45); do kill -0 "${agents[@]}" 2>/dev/null || break; sleep 1; done
  stop_perf && write_manifest
  for p in "${pids[@]}"; do kill -TERM "$p" 2>/dev/null; done  # a starting vLLM ignores TERM
  for _ in $(seq 30); do kill -0 "${pids[@]}" 2>/dev/null || break; sleep 1; done
  for p in "${pids[@]}" "${agents[@]}"; do kill -KILL "$p" 2>/dev/null; wait "$p" 2>/dev/null; done
  rm -rf "$scratch"
  cat "$out/manifest.json"
}

write_manifest() {
  local elog=$out/engine.log  # agent.sh runs: the serve run's log
  [ -n "${serve_run:-}" ] && elog=$results/$serve_run/engine.log
  # vLLM: "GPU KV cache size: 203,504 tokens", "Maximum concurrency for 32,768 tokens per request: 6.21x"
  local kv_tokens kv_conc
  kv_tokens=$(sed -n 's/.*GPU KV cache size: \([0-9,]*\) tokens.*/\1/p' "$elog" 2>/dev/null | tail -1 | tr -d ,)
  kv_conc=$(sed -n 's/.*Maximum concurrency for .*: \([0-9.]*\)x.*/\1/p' "$elog" 2>/dev/null | tail -1)
  cat > "$out/manifest.json" <<EOF
{"run_id": "$run_id", "job": "$SLURM_JOB_ID", "node": "$(hostname)", "arch": "$arch", "gpu": "$gpu",
 "mode": "$mode", "task": "$task", "status": "$status", "passed": ${passed:-null},
 "agent_exit": ${agent_rc:-null}, "failed_checks": ${fails:-null},
 "requests": $(cat "$out/llm.jsonl" 2>/dev/null | wc -l | tr -d ' '),
 "agent": "$AGENT", "agent_version": "$AGENT_VERSION", "engine": "$ENGINE", "engine_tag": "$ENGINE_TAG",
 "engine_args": "$ENGINE_ARGS", "model": "$MODEL", "model_revision": "$(cat "$model_dir/REVISION")",
 "batch": "${batch:-}", "max_len": $MAX_LEN, "kv_cache_tokens": ${kv_tokens:-null}, "kv_max_concurrency": ${kv_conc:-null},
 "internet": "$internet", "serve_run": "${serve_run:-}", "perf": "${perf:-off}", "perf_run": "${perf_run:-}",
 "perf_failed_checks": ${perf_fails:-null}, "commit": "$commit",
 "collectors": "PERF=$PERF PERF_GPU=$PERF_GPU CPU_STATS=$CPU_STATS KV_METRICS=$KV_METRICS HWPERF=$HWPERF",
 "started": $started, "ended": $(date +%s), "job_end_time": "${SLURM_JOB_END_TIME:-}"}
EOF
}

start_engine() {  # GPU; OpenAI API on 127.0.0.1:$engine_port, only with $upstream_key; log engine.log
  engine_port=$(free_port)
  local kv_metrics=
  [ "$KV_METRICS" = 1 ] && kv_metrics=--kv-cache-metrics
  echo "===== $ENGINE $ENGINE_TAG, $MODEL"
  case $ENGINE in
    vllm)
      engine_health=/health
      APPTAINERENV_VLLM_API_KEY=$upstream_key APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_VLLM_NO_USAGE_STATS=1 \
      APPTAINERENV_DO_NOT_TRACK=1 \
        box engine --nv --bind "$model_dir:/model:ro" "$engine_sif" \
        vllm serve /model --served-model-name "$MODEL_NAME" --host 127.0.0.1 --port "$engine_port" \
        --max-model-len "$MAX_LEN" --enable-auto-tool-choice $ENGINE_ARGS $kv_metrics > "$out/engine.log" 2>&1 & ;;
  esac
  engine_pid=$!
  pids+=($!)
}

start_proxy() {  # every request -> $out/llm.jsonl; holds $upstream_key, demands $client_key
  proxy_port=$(free_port)
  echo "===== proxy"
  APPTAINERENV_UPSTREAM_API_KEY=$upstream_key APPTAINERENV_CLIENT_API_KEY=$client_key APPTAINERENV_PYTHONPATH=/pydeps \
    box proxy --bind "$repo/record:/record:ro" --bind "$pydeps:/pydeps:ro" --bind "$out:/out" "$tools_sif" \
    python3 /record/llm_proxy.py --upstream "http://127.0.0.1:$engine_port" --port "$proxy_port" \
    --log /out/llm.jsonl > "$out/proxy.log" 2>&1 &
  proxy_pid=$!
  pids+=($!)
}

start_perf() {  # perf_stack `perf observe`: vLLM /metrics and GPU samples into $out/perf/ until stop_perf
  [ "$PERF" = 1 ] || return 0
  echo "===== perf_stack collectors"
  # perf's stdin: a pipe from this loop alone; EOF (stop_perf) tells perf that the agents are done.
  # Not a FIFO held open by this shell: every later child (proxy, agent) would inherit it.
  { until [ -e "$scratch/perf.stop" ] || [ ! -d "$scratch" ]; do sleep 1; done; } |
  APPTAINERENV_PYTHONPATH=/repo:/pydeps box perf --nv --bind "$repo:/repo:ro" --bind "$pydeps:/pydeps:ro" \
    --bind "$out:/out" --pwd /repo "$tools_sif" python3 -m perf.cli observe --label "$task" \
    --requests /out/perf-requests.jsonl --runs-root /out/perf --base-url "http://127.0.0.1:$engine_port" \
    --set "server.model=\"$MODEL_NAME\"" --set "collect.gpu_backend=\"$PERF_GPU\"" \
    > "$out/perf.log" 2>&1 &
  perf_pid=$!
  pids+=($!)
  for _ in $(seq 60); do
    grep -q '^PERF_READY ' "$out/perf.log" && { perf=collecting; return; }
    kill -0 "$perf_pid" 2>/dev/null || break
    sleep 1 & wait $!
  done
  perf=failed
  touch "$scratch/perf.stop"
  echo "perf_stack collectors did not start (the run goes on): $(tail -1 "$out/perf.log")"
}

start_hwperf() {  # LIKWID L3 and MEM counters on all cores of the job, 1 s steps, until finish stops it
  [ "$HWPERF" = 1 ] || return 0
  command -v likwid-perfctr >/dev/null || module load likwid
  local cpus
  cpus=$(taskset -cp $$ | sed 's/.*: //')
  echo "===== LIKWID on cores $cpus"
  # -c counts on these cores without pinning anything; the two groups take turns each second.
  # Zen2: L3 and MEM counters exist per CCX / socket, so values sit on each one's first core
  likwid-perfctr -c "$cpus" -g L3 -g MEM -t 1s sleep 2147483647 > "$out/likwid.txt" 2>&1 &
  pids+=($!)
}

stop_perf() {  # every model request of this job -> perf; perf drains the engine and writes its run
  [ "${perf:-}" = collecting ] || return 1
  local f files=()
  for f in "$results"/*_"$SLURM_JOB_ID"_*/llm.jsonl; do [ -e "$f" ] && files+=("/results/${f#"$results"/}"); done
  APPTAINERENV_PYTHONPATH=/repo:/pydeps box perfreq --bind "$repo:/repo:ro" --bind "$pydeps:/pydeps:ro" \
    --bind "$results:/results:ro" --pwd /repo "$tools_sif" python3 -m record.perf_requests "${files[@]}" \
    > "$out/perf-requests.jsonl"
  touch "$scratch/perf.stop"
  echo "===== perf_stack: drain the engine, write the run (up to 120 s)"
  for _ in $(seq 120); do kill -0 "$perf_pid" 2>/dev/null || break; sleep 1; done
  perf=failed perf_run=$(sed -n 's#^PERF_RUN .*/perf/#perf/#p' "$out/perf.log")
  [ -n "$perf_run" ] && perf=ok
  perf_fails=$(grep -c '^\[FAIL\]' "$out/perf.log")  # perf's own self-checks (invariants)
  echo "perf_stack: $perf, $perf_fails failed checks, $perf_run"
}

wait_for() {  # wait_for <name> <pid> <command...>: up to 15 min until the command succeeds
  local name=$1 pid=$2; shift 2
  echo "===== waiting for $name"
  for _ in $(seq 180); do
    kill -0 "$pid" 2>/dev/null || break
    "$@" && { echo "$name up after $(( $(date +%s) - started )) s"; return; }
    sleep 5 & wait $!  # wait, not sleep, so a stop signal is handled at once
  done
  echo "$name did not come up, first error:"
  grep -h -m1 -A40 -E "Traceback|Error" "$out"/*.log
  exit 1
}
engine_up() { curl -sf -m 2 "http://127.0.0.1:$engine_port$engine_health" >/dev/null; }
# without the client key the proxy answers 401 and does not log the request
proxy_up() { [ "$(curl -s -m 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$proxy_port/v1/models")" = 401 ]; }

write_endpoint() {  # for agent.sh in this job; removed by finish
  (umask 077; mkdir -p "$endpoints"
   printf 'engine_port=%s\nupstream_key=%s\nserve_run=%s\n' "$engine_port" "$upstream_key" "$run_id" \
     > "$endpoints/$SLURM_JOB_ID.env")
}

probe_internet() {  # recorded, not blocked: the nodes allow no user network namespaces
  local code
  code=$(box agent "$agent_sif" curl -s -m 5 -o /dev/null -w '%{http_code}' http://example.com)
  [ "${code:-000}" = 000 ] && internet=no || internet="yes (example.com -> $code)"
  echo "internet from the agent container: $internet"
}

solve() {  # solve <task>: proxy, agent, check (if the task has one); status ok if the agent finished
  start_proxy
  wait_for proxy "$proxy_pid" proxy_up
  probe_internet
  run_agent "$1"
  # chat: leaving the UI ends the run normally, whatever exit code the agent gives (Ctrl-C: 130)
  [ "$agent_rc" = 0 ] || [ "$mode" = chat ] && status=ok
  [ -n "${agent_timeout:-}" ] && status=timeout  # the check still scores what the sandbox holds
  [ -e "$repo/tasks/$1/check.py" ] && run_check "$1"
}

run_agent() {  # run_agent <task>: agent edits a copy of tasks/<task>/files in $out/sandbox; sets agent_rc
  # in: proxy URL + $client_key + $MODEL_NAME, slurm/agent.md added to the system prompt
  # out: $out/agent.jsonl (events), agent.stderr.log, session/
  # mode chat: the agent's own UI on this terminal, no prompt; the task (if any) only fills the sandbox
  local task_dir=$repo/tasks/$1 cfg=$scratch/agent-config  # cfg holds the client key: not in $out
  local url=http://127.0.0.1:$proxy_port/v1 bin=/opt/agent/node_modules/.bin cmd chat
  echo "===== $AGENT $AGENT_VERSION on task $1"
  mkdir -p "$out/sandbox" "$out/session" "$cfg"
  [ -d "$task_dir/files" ] && cp -r "$task_dir/files/." "$out/sandbox/"
  local mounts=(--bind "$out/sandbox:/sandbox" --bind "$out/session:/session" --bind "$cfg:/agent-config"
                --bind "$agent_dir:/opt/agent:ro" --bind "$repo/slurm/agent.md:/void/agent.md:ro" --pwd /sandbox)
  # the key only in the environment (opencode, codex) or in $cfg; the agent's state goes to /session
  local -x APPTAINERENV_VOID_API_KEY=$client_key
  case $AGENT in  # cmd: one task without a UI, JSON events on stdout (prompt appended); chat: the UI
    pi)
      cat > "$cfg/models.json" <<EOF
{"providers": {"void": {"api": "openai-completions", "baseUrl": "$url", "apiKey": "$client_key",
  "models": [{"id": "$MODEL_NAME", "contextWindow": $MAX_LEN, "reasoning": true}]}}}
EOF
      local -x APPTAINERENV_PI_CODING_AGENT_DIR=/agent-config
      chat=("$bin/pi" --provider void --model "$MODEL_NAME"
            --no-context-files --append-system-prompt /void/agent.md --session-dir /session)
      cmd=("${chat[@]}" --mode json) ;;
    opencode)  # Vercel AI SDK provider for any OpenAI-compatible server; chat/completions
      cat > "$cfg/opencode.json" <<EOF
{"provider": {"void": {"npm": "@ai-sdk/openai-compatible", "name": "void",
  "options": {"baseURL": "$url", "apiKey": "{env:VOID_API_KEY}"},
  "models": {"$MODEL_NAME": {"name": "$MODEL_NAME", "limit": {"context": $MAX_LEN, "output": 16384}}}}},
 "model": "void/$MODEL_NAME", "instructions": ["/void/agent.md"], "autoupdate": false, "share": "disabled"}
EOF
      # no downloads at run time (the nodes have no internet), state (opencode.db) in /session
      local -x APPTAINERENV_OPENCODE_CONFIG=/agent-config/opencode.json APPTAINERENV_XDG_DATA_HOME=/session \
        APPTAINERENV_OPENCODE_DISABLE_MODELS_FETCH=1 APPTAINERENV_OPENCODE_DISABLE_AUTOUPDATE=1 \
        APPTAINERENV_OPENCODE_DISABLE_LSP_DOWNLOAD=1 APPTAINERENV_OPENCODE_DISABLE_DEFAULT_PLUGINS=1 \
        APPTAINERENV_OPENCODE_DISABLE_CLAUDE_CODE=1 APPTAINERENV_OPENCODE_DISABLE_EXTERNAL_SKILLS=1
      chat=("$bin/opencode" -m "void/$MODEL_NAME")
      # --title: no extra model request to name the session; --auto: no permission questions
      cmd=("$bin/opencode" run --format json --auto --title task -m "void/$MODEL_NAME") ;;
    codex)  # Codex speaks only the Responses API (vLLM: /v1/responses); Apptainer is the sandbox
      mkdir -p "$out/session/codex"
      { printf 'model = "%s"\nmodel_provider = "void"\nmodel_context_window = %s\n' "$MODEL_NAME" "$MAX_LEN"
        printf 'check_for_update_on_startup = false\ndeveloper_instructions = %s\n' "'''"
        cat "$repo/slurm/agent.md"
        printf "%s\n\n[analytics]\nenabled = false\n\n" "'''"
        printf '[model_providers.void]\nname = "void"\nbase_url = "%s"\n' "$url"
        printf 'env_key = "VOID_API_KEY"\nwire_api = "responses"\n'
      } > "$out/session/codex/config.toml"
      local -x APPTAINERENV_CODEX_HOME=/session/codex
      chat=("$bin/codex" --dangerously-bypass-approvals-and-sandbox -C /sandbox)
      cmd=("$bin/codex" exec --json --skip-git-repo-check --dangerously-bypass-approvals-and-sandbox -C /sandbox) ;;
  esac
  if [ "$mode" = chat ]; then
    # Ctrl-C belongs to the chat UI (job 1922646: it stopped the whole run); bash waits for the
    # agent anyway and runs this no-op trap after it exits. scancel (TERM) still stops the run.
    trap : INT
    box agent "${mounts[@]}" "$agent_sif" "${chat[@]}"
    agent_rc=$?
    trap stopped INT
  else
    local box_wrap=()  # CPU_STATS: rusage of the agent and every tool process it started
    [ "$CPU_STATS" = 1 ] && box_wrap=(python3 "$repo/record/rusage.py" "$out/cpu-agent.json")
    box agent "${mounts[@]}" "$agent_sif" "${cmd[@]}" "$(cat "$task_dir/prompt.md")" \
      > "$out/agent.jsonl" 2> "$out/agent.stderr.log" < /dev/null &
    local agent_pid=$! watchdog
    pids+=($agent_pid)
    # AGENT_TIMEOUT: a hung tool call must not hold the job (1957585: the agent's ./jacobi ran 100 min)
    { sleep "$AGENT_TIMEOUT"; touch "$scratch/agent-timeout"; kill -TERM "$agent_pid"; } 2>/dev/null &
    watchdog=$!
    wait $agent_pid
    agent_rc=$?
    pkill -P "$watchdog" 2>/dev/null; kill "$watchdog" 2>/dev/null
    [ -e "$scratch/agent-timeout" ] && agent_timeout=1 && echo "agent stopped after AGENT_TIMEOUT=${AGENT_TIMEOUT}s"
  fi
  echo "$AGENT exit code $agent_rc, $(cat "$out/llm.jsonl" 2>/dev/null | wc -l | tr -d ' ') model requests"
  [ "$agent_rc" = 0 ] || tail -20 "$out/agent.stderr.log" 2>/dev/null  # chat: stderr went to the terminal
}

run_batch() {  # run_batch <concurrency> <repeats> <task...>: agent.sh for each task and repeat, N at once
  local n=$1 reps=$2 r t i=0; shift 2
  write_endpoint
  mkdir -p "$out/agents"
  echo "===== batch: $* x $reps, $n at once; agent logs in $out/agents/"
  for r in $(seq "$reps"); do
    for t in "$@"; do
      while [ "$(running)" -ge "$n" ]; do engine_alive; sleep 2 & wait $!; done
      i=$((i + 1))
      echo "$(date +%T) start $i: $t (repeat $r)"
      bash "$repo/slurm/agent.sh" "$t" > "$out/agents/$(printf %03d $i)_$t.log" 2>&1 &
      agents+=($!)
    done
  done
  while [ "$(running)" -gt 0 ]; do engine_alive; sleep 2 & wait $!; done
  echo "$(date +%T) all $i agent runs done"
  status=ok
}
running() { local p c=0; for p in "${agents[@]}"; do kill -0 "$p" 2>/dev/null && c=$((c + 1)); done; echo $c; }
engine_alive() { kill -0 "$engine_pid" 2>/dev/null || { echo "engine died, see $out/engine.log"; exit 1; }; }

run_check() {  # run_check <task>: tasks/<task>/check.py on the sandbox; sets passed
  echo "===== check"
  # agent image: checks build and time the agent's code (gcc, make, OpenMP). One check at a time
  # per job (lock on node-local /tmp), so batch runs do not time their code against each other.
  # Time limit: a hanging check would also hold off the stop signal.
  ( flock 9
    timeout -k 10 900 apptainer exec --cleanenv --containall --bind "$repo/tasks/$1:/task:ro" \
      --bind "$out/sandbox:/sandbox:ro" --pwd /sandbox "$agent_sif" python3 /task/check.py /sandbox
  ) 9> "/tmp/void-check-${SLURM_JOB_ID:-$$}.lock" | tee "$out/check.txt"
  [ "${PIPESTATUS[0]}" = 0 ] && passed=true || passed=false
  sed -n 's/^SCORE //p' "$out/check.txt" | tail -1 > "$out/score.json"  # task metrics, see tasks/*/check.py
  [ -s "$out/score.json" ] || rm -f "$out/score.json"
}

smoke_checks() {  # engine + proxy, no agent; sets fails
  local models chat direct open
  fails=0
  echo "===== checks"
  models=$(proxy_curl -m 30 "http://127.0.0.1:$proxy_port/v1/models")
  check "models via proxy" grep -q "\"$MODEL_NAME\"" <<<"$models"
  chat=$(proxy_curl -N -m 120 "http://127.0.0.1:$proxy_port/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"model\": \"$MODEL_NAME\", \"stream\": true, \"max_tokens\": 64,
         \"messages\": [{\"role\": \"user\", \"content\": \"Say hello in five words.\"}]}")
  check "streamed chat via proxy" grep -q 'data: \[DONE\]' <<<"$chat"
  direct=$(curl -s -m 30 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$engine_port/v1/models")
  check "engine refuses calls without the key (got $direct)" test "$direct" = 401
  open=$(curl -s -m 30 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$proxy_port/v1/models")
  check "proxy refuses calls without the client key (got $open)" test "$open" = 401
  check "llm.jsonl has one line per request" test "$(wc -l < "$out/llm.jsonl")" -eq 2
  check "key not in llm.jsonl" key_not_logged
  check "agent image: no Slurm commands" no_slurm

  echo "===== versions"
  box agent "$agent_sif" sh -c 'echo "node $(node --version) | $(gcc --version | head -1)"' | tee "$out/versions.txt"
  box tools "$tools_sif" python3 --version | tee -a "$out/versions.txt"
  box engine --nv "$engine_sif" nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader \
    | tee -a "$out/versions.txt"
}

check() {  # check <name> <command...>: record PASS/FAIL, keep going
  local name=$1; shift
  if "$@"; then echo "PASS $name" | tee -a "$out/checks.txt"
  else echo "FAIL $name" | tee -a "$out/checks.txt"; fails=$((fails + 1)); fi
}
proxy_curl() { curl -s -H @<(printf 'Authorization: Bearer %s' "$client_key") "$@"; }  # key not in argv
key_not_logged() { [ -s "$out/llm.jsonl" ] && ! grep -qFf <(printf '%s' "$upstream_key") "$out/llm.jsonl"; }
no_slurm() { ! box agent "$agent_sif" sh -c 'command -v sbatch srun squeue' >/dev/null; }
