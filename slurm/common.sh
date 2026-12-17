# Shared part of the void jobs, sourced by job1-smoke.sbatch and job2-agent.sbatch: paths, cleanup
# and manifest, vLLM + proxy. A job defines manifest_extra (its own manifest fields) and calls
# require, begin, start_model.

VLLM_TAG=${VLLM_TAG:-v0.26.0}
MODEL_NAME=${MODEL_NAME:-Qwen3-4B}

started=$(date +%s)
status=failed
internet=unknown
pids=()

repo=$SLURM_SUBMIT_DIR
root=$WORK/void
case $(uname -m) in aarch64) arch=arm64 ;; x86_64) arch=amd64 ;; *) arch=$(uname -m) ;; esac
vllm_sif=$root/images/$arch/vllm-$VLLM_TAG.sif
agent_sif=$root/images/$arch/node22.sif
model_dir=$root/models/$MODEL_NAME
pydeps=$root/pydeps/$arch
run=$root/runs/$SLURM_JOB_ID

require() {  # require [file...]: stop at once if setup is missing or the job was not submitted from the repo root
  for f in "$repo/record/llm_proxy.py" "$vllm_sif" "$agent_sif" "$model_dir/REVISION" "$pydeps/httpx2" "$@"; do
    [ -e "$f" ] || { echo "FATAL: missing $f (submit from the repo root, after slurm/setup.sh $arch)"; exit 1; }
  done
}

begin() {  # run folder, scratch, traps, per-job key, agent container command A
  command -v apptainer >/dev/null || module load apptainer
  # --workdir puts each container's /tmp on node disk instead of a 64 MiB tmpfs (probe 158794);
  # --home gives each container a writable empty $HOME (job 161577 failed on read-only /home/hpc)
  scratch=$(mktemp -d -p "${TMPDIR:-/tmp}" void.XXXX)
  mkdir -p "$run" "$scratch/vllm/home" "$scratch/proxy" "$scratch/agent/home"
  echo "run folder: $run"
  trap finish EXIT
  trap 'status=timeout; echo "deadline signal at $(date +%T), stopping"; exit' USR1
  # only vLLM and the proxy get the key, via APPTAINERENV_* so it never appears on a command line
  key=$(head -c 32 /dev/urandom | base64 | tr -dc 'A-Za-z0-9')
  A=(apptainer exec --cleanenv --containall --workdir "$scratch/agent" --home "$scratch/agent/home:/home/void")
}

finish() {  # write the manifest first, then stop everything (the PID namespace takes the children along)
  trap - EXIT USR1
  cat > "$run/manifest.json" <<EOF
{"job": "$SLURM_JOB_ID", "status": "$status", $(manifest_extra)
 "internet": "$internet", "node": "$(hostname)", "arch": "$arch", "vllm_tag": "$VLLM_TAG",
 "model": "$MODEL_NAME", "model_revision": "$(cat "$model_dir/REVISION")",
 "started": $started, "ended": $(date +%s), "job_end_time": "${SLURM_JOB_END_TIME:-}"}
EOF
  # bounded stop: vLLM ignored TERM while still starting and wait hung until the walltime (job 161832)
  for p in "${pids[@]}"; do kill -TERM "$p" 2>/dev/null; done
  for _ in $(seq 30); do kill -0 "${pids[@]}" 2>/dev/null || break; sleep 1; done
  for p in "${pids[@]}"; do kill -KILL "$p" 2>/dev/null; wait "$p" 2>/dev/null; done
  rm -rf "$scratch"
  cat "$run/manifest.json"
}

start_model() {  # start_model [vllm serve args]: vLLM on :8000 (key only), proxy on :8400 -> llm.jsonl
  echo "===== vLLM $VLLM_TAG, $MODEL_NAME"
  # own writable $HOME: vLLM, FlashInfer and Triton write caches under ~
  APPTAINERENV_VLLM_API_KEY=$key APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_VLLM_NO_USAGE_STATS=1 \
  APPTAINERENV_DO_NOT_TRACK=1 \
    apptainer exec --nv --cleanenv --containall --workdir "$scratch/vllm" --home "$scratch/vllm/home:/home/void" \
    --bind "$model_dir:/model:ro" \
    "$vllm_sif" vllm serve /model --served-model-name "$MODEL_NAME" --host 127.0.0.1 --port 8000 \
    --max-model-len 32768 --enable-auto-tool-choice --tool-call-parser hermes "$@" \
    > "$run/vllm.log" 2>&1 &
  pids+=($!)
  local vllm_pid=$! ready=0

  echo "===== proxy"
  APPTAINERENV_UPSTREAM_API_KEY=$key APPTAINERENV_PYTHONPATH=/pydeps \
    apptainer exec --cleanenv --containall --workdir "$scratch/proxy" \
    --bind "$repo/record:/record:ro" --bind "$pydeps:/pydeps:ro" --bind "$run:/out" \
    "$vllm_sif" python3 /record/llm_proxy.py --upstream http://127.0.0.1:8000 --port 8400 \
    --log /out/llm.jsonl > "$run/proxy.log" 2>&1 &
  pids+=($!)

  echo "===== waiting for vLLM (up to 15 min)"
  for _ in $(seq 180); do
    kill -0 "$vllm_pid" 2>/dev/null || break
    curl -sf -m 2 http://127.0.0.1:8000/health >/dev/null && { ready=1; break; }
    sleep 5 & wait $!  # wait, not sleep, so USR1 is handled at once
  done
  # first error, not the last lines
  [ $ready = 1 ] || { echo "vLLM did not come up:"; grep -m1 -A40 -E "Traceback|Error" "$run/vllm.log"; exit 1; }
  echo "vLLM up after $(( $(date +%s) - started )) s"
}

probe_internet() {  # recorded, not blocked (no user net namespaces on the nodes): 000 = no connection
  local code
  code=$("${A[@]}" "$agent_sif" curl -s -m 5 -o /dev/null -w '%{http_code}' http://example.com)
  [ "${code:-000}" = 000 ] && internet=no || internet="yes (example.com -> $code)"
  echo "internet from the agent container: $internet"
}
