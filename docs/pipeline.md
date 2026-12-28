# How a run works

We run a coding agent (Pi, OpenCode or Codex) next to an inference engine (vLLM) on one GPU node, inside one Slurm
job. A proxy between them logs every model request. Each run gets one results folder that DuckDB
can query.

## The big picture

```mermaid
flowchart LR
  subgraph FE["Frontend (has internet)"]
    S["slurm/setup.sh amd64|arm64"]
  end
  subgraph W["$WORK/void (shared file system)"]
    I["images/&lt;arch&gt;/<br/>vllm-v0.26.0.sif<br/>node22.sif<br/>python3.12.sif"]
    A["agents/&lt;agent&gt;-&lt;version&gt;/"]
    M["models/Qwen3-4B/<br/>+ REVISION"]
    R["results/&lt;run_id&gt;/"]
  end
  subgraph N["GPU node (one Slurm job, no internet)"]
    E["engine container<br/>vLLM on GPU"]
    P["proxy container<br/>llm_proxy.py"]
    G["agent container<br/>agent on CPU, only /sandbox writable"]
    C["check container<br/>tasks/&lt;task&gt;/check.py"]
  end
  S --> I & A & M
  I & A & M --> N
  G -- "client_key" --> P -- "upstream_key" --> E
  P -- "llm.jsonl" --> R
  G -- "agent.jsonl, sandbox/" --> R
  C -- "passed" --> R
```

## 1. Setup (once, on the frontend)

```bash
bash slurm/setup.sh amd64        # CPU type of the GPU node: amd64 (TinyGPU, blackultra1) or arm64 (gracehop1)
MODEL=Qwen/Qwen3-8B bash slurm/setup.sh amd64   # add another model
```

The frontend has internet; the GPU nodes may not. So everything is downloaded once to `$WORK/void`.
Re-running skips what is already there.

| Step | Goes to | What it is |
|---|---|---|
| Engine image | `images/<arch>/vllm-<tag>.sif` | vLLM with CUDA and PyTorch, about 8 GB |
| Agent image | `images/<arch>/node22.sif` | Node.js, gcc, make, python3: the agent's tools |
| Agent | `agents/<agent>-<version>/` | the agent's npm package (for the node's CPU type), mounted read-only into the agent container |
| Tools image | `images/<arch>/python3.12.sif` | small Python for the proxy and the task checks |
| Proxy packages | `pydeps/<arch>/` | httpx2, starlette, uvicorn |
| Model | `models/<name>/` | Hugging Face snapshot at a pinned commit (`REVISION`) |
| Record | `setup-<arch>.txt` | versions and image checksums |

What is used is set in `slurm/config.env`: `ENGINE`, `ENGINE_TAG`, `ENGINE_ARGS`, `AGENT`,
`AGENT_VERSION`, `MODEL`, `MAX_LEN`, `AGENT_TIMEOUT`.

### Agents

```bash
AGENT=opencode bash slurm/setup.sh amd64                                    # once per agent
sbatch -p a100 --gres=gpu:a100:1 --export=NONE,AGENT=opencode slurm/run.sbatch agent hello-edit
```

| `AGENT` | npm package | API to the engine | Our prompt (`slurm/agent.md`) | Its state in `session/` |
|---|---|---|---|---|
| `pi` | `@earendil-works/pi-coding-agent` | `/v1/chat/completions` | `--append-system-prompt` | Pi's session files |
| `opencode` | `opencode-ai` | `/v1/chat/completions` (`@ai-sdk/openai-compatible`) | `instructions` in `opencode.json` | `opencode/opencode.db` |
| `codex` | `@openai/codex` | `/v1/responses` only (`wire_api = "chat"` was removed) | `developer_instructions` in `config.toml` | `codex/` (config, rollouts) |

- The agents run without asking for permission (Apptainer is the sandbox): OpenCode `--auto`,
  Codex `--dangerously-bypass-approvals-and-sandbox`.
- Nothing is downloaded at run time: OpenCode gets `OPENCODE_DISABLE_MODELS_FETCH` and friends;
  Codex `check_for_update_on_startup = false`, analytics off. Tested offline on a laptop.
- OpenCode gets `--title`, else it asks the model for a session title (an extra request).
- The client key reaches OpenCode and Codex only as `VOID_API_KEY` in the environment.
- Codex warns "Model metadata for `Qwen3-4B` not found"; harmless, it then uses defaults.
- `analyze.py` rebuilds tokens for `/v1/chat/completions` only; Codex runs get timings and the
  engine's token counts, not `template_tokens` or `shared_prefix_tokens`.

## 2. One run, step by step

```mermaid
flowchart TD
  A["require: are setup files there?"] --> B["begin: results folder, scratch,<br/>random ports and keys, stop traps"]
  B --> C["start_engine: vLLM on the GPU, model mounted read-only"]
  C --> D["wait_for engine: /health, about 2.5-5 min"]
  D --> E{"mode"}
  E -- smoke --> S1["start_proxy, then 7 checks"]
  E -- agent --> A1["start_proxy, run_agent, run_check"]
  E -- serve --> V1["write endpoint file,<br/>wait for agent.sh calls"]
  S1 & A1 & V1 --> F["finish: manifest.json, stop all containers,<br/>delete scratch"]
```

All functions are in `slurm/lib.sh`. Engine-specific code is only in `start_engine`, and
agent-specific code is only in `run_agent`. To add SGLang or Codex, add a case there and in
`setup.sh` (`install_engine`, `install_agent`).

## 3. The three modes

```bash
sbatch -p a100 --gres=gpu:a100:1 slurm/run.sbatch smoke
sbatch -p a100 --gres=gpu:a100:1 slurm/run.sbatch agent hello-edit
sbatch -p a100 --gres=gpu:a100:1 slurm/run.sbatch agent -c 4 -r 3 hello-edit other-task   # batch
sbatch -p a100 --gres=gpu:a100:1 slurm/run.sbatch serve
```

On the Testcluster, use `-w <node>` instead of `-p/--gres`. Submit from the repo root.

| Mode | Starts | Does | Ends | Use it for |
|---|---|---|---|---|
| `smoke` | engine + proxy | 7 checks: the model answers, streaming works, both keys are enforced, `llm.jsonl` is complete, no key in the log, no Slurm in the agent image | after the checks (~3 min) | a new node, image or model |
| `agent <task>` | engine + proxy + agent | the agent solves `tasks/<task>`, then `check.py` decides `passed` | after the check (~3-4 min) | one task per job |
| `agent [-c N] [-r R] <task>...` | engine, then `agent.sh` per task and repeat | each task R times (`-r`), N agents at once (`-c`); each run has its own proxy and folder, linked by `serve_run`; logs in `<batch run>/agents/` | when all are done, or the deadline (passed on to the agents: status `timeout`) | benchmarks: pass@k, load from N agents |
| `serve` | engine only | writes `$WORK/void/endpoints/<jobid>.env`, then waits | at the deadline, `scancel` or Ctrl-C | many tasks on one engine start |

### Agents in a running serve job

Each `agent.sh` call starts its own proxy and gets its own results folder. Several can run at
once, and each takes about 20-30 s because the engine is already up.

```bash
# from the frontend, into a batch serve job:
until [ -e $WORK/void/endpoints/<jobid>.env ]; do sleep 10; done
srun --jobid=<jobid> --overlap bash slurm/agent.sh hello-edit
srun --jobid=<jobid> --overlap --pty bash slurm/agent.sh --chat [hello-edit]   # the agent's chat UI
scancel <jobid>
```

`--chat` runs the agent's own UI on your terminal, with the same proxy, `llm.jsonl` and results
folder (mode `chat`). The sandbox starts empty, or with `tasks/<task>/files`; that task's check
runs when you leave the chat.

## 4. Interactive

```bash
salloc -p a100 --gres=gpu:a100:1 --time=01:00:00    # shell on the GPU node (check: hostname)
cd ~/hpc-project
bash slurm/run.sbatch serve > slurm/serve-$SLURM_JOB_ID.out 2>&1 &
until [ -e $WORK/void/endpoints/$SLURM_JOB_ID.env ]; do sleep 10; done
bash slurm/agent.sh hello-edit                       # repeat as often as you like
bash slurm/agent.sh --chat hello-edit                # or chat with the agent yourself
pkill -TERM -f "run.sbatch serve"                    # status: stopped
exit
```

`run.sbatch` also works without `sbatch`: the `#SBATCH` lines are then only comments.

## 5. Results

Every run (smoke, agent, serve, each `agent.sh` call) gets its own folder:

```
$WORK/void/results/<date>_<time>_<jobid>_[<agent>_]<engine>_<model>_<task>_<rand>/
  manifest.json      flat: run_id, job, node, arch, gpu, mode, task, status, passed, agent_exit,
                     failed_checks, requests, agent(+version), engine(+tag, args), model(+revision),
                     max_len, kv_cache_tokens, kv_max_concurrency (from engine.log), internet,
                     serve_run, perf (off|ok|failed), perf_run, perf_failed_checks, commit, started, ended
  llm.jsonl          one line per model request: timings, request, raw response, chunk arrival times
  agent.jsonl        the agent's events and tool calls
  engine.log, proxy.log, agent.stderr.log, check.txt, score.json (task metrics), checks.txt (smoke), sandbox/, session/
  perf/<date>/<run>/ perf_stack's run (engine runs only: agent, batch, serve), see below
  perf.log, perf-requests.jsonl
```

| Status | Meaning |
|---|---|
| `ok` | finished (smoke: all checks passed; agent: the agent exited 0) |
| `failed` | something broke; the log shows the first error |
| `timeout` | the deadline signal came (walltime minus 300 s), or an agent run hit `AGENT_TIMEOUT` (config.env, default 1800 s; its check still runs) |
| `stopped` | Ctrl-C or `scancel` |

`passed` (true or false) is separate from the status: it is the task check's verdict.

```sql
-- DuckDB, on a copy of results/
select run_id, mode, task, status, passed, requests, model from read_json('results/*/manifest.json');
select filename, count(*) from read_json('results/*/llm.jsonl', filename=true) group by all;
```

### Metrics: `record/analyze.py`

```bash
uv run --extra analysis python record/analyze.py results/   # -> results/requests.parquet, results/runs.parquet
```

| Table | One row per | Columns (besides run_id) |
|---|---|---|
| `requests.parquet` | model request | t_send/first_token/last_token/end, ttft_s, e2e_s, tpot_mean_s, itl_s (list), prompt_tokens, output_tokens, cached_tokens, template_tokens, shared_prefix_tokens, kept_prev_tokens, history_rewrite, finish_reason, tool_calls, tool_call_list, repeated_tool_calls, messages, success, http_status, engine_run, gap_before_s (time since the previous answer: tools, agent, human); from perf_stack: kv_usage_at_send, running_at_send, waiting_at_send |
| `tools.parquet` | tool call (from `agent.jsonl`) | agent, call_id, tool, t_start_unix, duration_s, error, exit_code (Pi: duration; OpenCode: start + duration; Codex: no times) |
| `runs.parquet` | run | the manifest, plus requests, token sums, cache_hit, shared_prefix, history_rewrites, repeated_tool_calls, token_check_failed, context_max, tool_calls, finish_length, wall_s, model_s (a request in flight), outside_model_s (tools, agent, human), TTFT p50/p95, ITL p50/p99; from perf_stack: gpu_energy_j (over the run's requests); engine runs also perf_* (perf's summary.json: energy_j, power, GPU util, clock droop, J/Mtok, queue/prefill/decode means, Little's law), kv_usage_max, running_max, waiting_max, preemptions, engine_prefix_hit, engine_flops, engine_read_bytes, engine_api_cpu_s, mfu, mbu, kv_block_*_mean_s (`KV_METRICS`), solved, energy_per_solved_j, output_tokens_per_solved; CPU_STATS: agent_user_s, agent_sys_s, agent_max_rss_kb, agent_nivcsw, agent_nvcsw, agent_cpu_util; from tools: tool_calls_logged, tool_errors, tool_s |

- **TTFT and ITL** come from the arrival time of every streamed event (the proxy's `chunks`).
  Runs from before 2026-12-18 14:00 have no `chunks`, so these columns are empty for them.
- **Tokens are rebuilt like vLLM does it:** the model's chat template and tokenizer (Hugging Face,
  at the manifest's revision; downloaded once, so the first run needs internet). `template_tokens`
  must equal vLLM's `prompt_tokens`; `token_check_failed` counts the requests where it does not.
  Pi's `developer` messages count as `system`, as in vLLM.
- **cached_tokens** (realized reuse): prompt tokens vLLM took from its prefix cache. Needs
  `--enable-prompt-tokens-details` (in `ENGINE_ARGS`). vLLM caches whole blocks of 16 tokens, so
  it is at most the shared prefix rounded down to 16.
- **shared_prefix_tokens:** the longest token prefix shared with any earlier prompt to the same
  engine (`engine_run` = the serve or batch run), so across agents too. `cached > shared`: the
  engine also reused the tokens it generated, or a parallel agent's prompt got there first.
  `cached < shared - 16`: the cache had evicted it.
- **kept_prev_tokens / history_rewrite:** how much of the previous prompt of the same run is kept.
  A rewrite means the agent or the chat template changed earlier context, and the cache misses
  everything after that point. Example: Qwen3's template drops old reasoning at each new user
  message (job 1922646: cached 1584 of 1917 tokens right after the user typed).
- **repeated_tool_calls:** tool calls identical (name and arguments) to an earlier call of the
  run. A high count means the agent is stuck in a loop (job 1922646: 29 of 36 calls).
- **perf_stack columns** come from the engine run's `perf/` tables (`PERF=1`). `gpu_energy_j`
  is the GPU's energy counter over a run's requests; on a shared GPU overlapping agent runs each
  count all of it, so compare energy per engine run (`perf_energy_j`) or per solved task across jobs.
  `engine_flops` / `engine_read_bytes` are vLLM's own estimates (`--enable-mfu-metrics`).
- **mfu / mbu:** vLLM's own FLOP and read-byte estimates (`--enable-mfu-metrics`) per GPU over
  perf's window, divided by the GPU's peak from `config/gpus.toml`. Decode is memory-bound, so
  MBU (15-37 % in the first sweep) matters more than MFU (< 1 %).
- **agent_nivcsw:** involuntary context switches of the agent and its tools: the kernel took the
  CPU away for another runnable task. Rising with N agents means CPU contention.
- Column names follow perf_stack's `REQUESTS` schema (`perf/ingest/schema.py`) where they overlap.
- The proxy sets `stream_options.include_usage` on streamed requests that lack it, so every
  response carries token counts; such records list it in `injected`. Pi sets it itself.

### Collectors: what is measured, each on or off

Set in `slurm/config.env`, or per job: `sbatch --export=NONE,HWPERF=1 ...`. The manifest's
`collectors` records what was on. Off costs nothing; turn a collector off if it slows runs.

| Switch | Default | Measures | Cost | Output |
|---|---|---|---|---|
| `PERF` | 1 | vLLM `/metrics` every 250 ms, GPU every 100 ms (perf_stack) | one small process; drains the engine at start and end | `perf/`, `perf.log` |
| `PERF_GPU` | `nvml` | GPU sampler: `nvml`, `dcgm` (real SM/tensor/DRAM activity; needs DCGM bindings on the node), `synthetic` (tests) | DCGM profiling adds GPU overhead | in `perf/` |
| `CPU_STATS` | 1 | the agent's CPU time incl. all its tool processes, peak RSS, context switches (`record/rusage.py`, host python) | a wrapper process, no sampling | `cpu-agent.json` |
| `KV_METRICS` | 0 | vLLM `--kv-cache-metrics`: KV block lifetime, idle time before eviction, reuse gap (sampled) | vLLM work per block | in `perf/` |
| `HWPERF` | 0 | LIKWID L3 + MEM counters on all the job's cores, 1 s steps; needs `sbatch --exclusive --constraint=hwperf` | counter reads every second; whole node | `likwid.txt` |

Always on, at no run-time cost (computed by `analyze.py` from the logs): tokens, cache, timing,
tool calls, time between requests, energy per solved task, MFU/MBU.

### perf_stack collectors (`PERF=1`, the default)

In every `agent`, `batch` and `serve` job, `perf observe` (perf_stack, `docs/perfstack.md`) runs
next to the engine, in the tools image with `--nv`:

1. after the engine is up: checks vLLM's metric names, waits until the engine is idle, then scrapes
   `/metrics` every 250 ms and samples the GPU every 100 ms (`PERF_GPU=nvml`; `dcgm` if available)
2. at the end, after all agents of the job are done: `record/perf_requests.py` turns every
   `llm.jsonl` of this job into `perf-requests.jsonl`; perf waits until the engine is idle again,
   then writes its tables to `perf/<date>/<run>/` and checks itself
3. manifest: `perf` = `ok` (tables written), `failed` (see `perf.log`; the run itself goes on) or
   `off` (`PERF=0`); `perf_failed_checks` = perf's failed self-checks (`[FAIL]` in `perf.log`)

| File in `perf/<date>/<run>/` | What |
|---|---|
| `server_samples.parquet` | every vLLM metric of every scrape (KV cache use, running/waiting requests, prefix cache hits/queries, token counters, histograms) |
| `gpu_samples.parquet`, `devices.parquet` | per GPU and sample: power, energy counter, clocks, temperature, throttling, memory (NVML); SM/tensor/DRAM activity with DCGM |
| `hist_windows.parquet` | server-side TTFT, ITL, E2E, queue, prefill and decode time over the agents' window (histogram diffs) |
| `requests.parquet` | our requests as perf sees them (from `perf-requests.jsonl`) |
| `grid.parquet`, `summary.json` | 1 s timeline of all of it; derived numbers (energy, goodput, ...) |

Self-check worth watching: "histogram count delta == client successful request count". It
passes only if vLLM served exactly the requests our proxies logged, nothing else.

```sql
-- DuckDB: KV cache use over time in all runs
select filename, t_unix, value from read_parquet('results/*/perf/*/*/server_samples.parquet', filename=true)
where metric = 'vllm:kv_cache_usage_perc' order by all;
```

## 6. Isolation and keys

- **Containers:** each one runs with `--cleanenv --containall`, so it sees no host files except
  what is bound in. Paths like `/sandbox`, `/model` or `/opt/agent` exist only inside the
  container and point to folders in `$WORK` or node scratch.
- **The agent:** it can write only `/sandbox` and has no GPU and no Slurm. Its internet access
  is probed and recorded, but not blocked (the nodes allow no user network namespaces).
- **`upstream_key`:** only the proxy can call the engine, so no request skips the log.
- **`client_key`:** only our agent can call the proxy, so other users of the node cannot add lines
  to our log.
- **Ports:** both are random free ports, so several jobs can share a node.

## 7. Files

| File | Role |
|---|---|
| `slurm/config.env` | engine, agent, model, versions |
| `slurm/setup.sh` | the downloads (frontend) |
| `slurm/lib.sh` | all steps of a run |
| `slurm/run.sbatch` | the job: `smoke` / `agent <task>` / `serve` |
| `slurm/agent.sh` | an agent in a running serve job (a task, or `--chat`) |
| `record/analyze.py` | `requests.parquet`, `runs.parquet` from the results folders |
| `record/perf_requests.py` | a job's `llm.jsonl` files -> perf_stack's request log |
| `slurm/fake/` | fake apptainer, engine and agent for `slurm/test_jobs.py` |
| `slurm/agent.md` | the system prompt we add for the agent |
| `record/llm_proxy.py` | the logging proxy |
| `tasks/<name>/` | `prompt.md`, `files/` (the agent's sandbox), `check.py`, optional `ref/` (reference solution, never shown to the agent) |

A check runs in the agent image (gcc, make, OpenMP), one at a time per job, after the agent has
finished; it gets the sandbox read-only as `argv[1]`, exits 0 for passed, and may print a last
line `SCORE {json}`, saved as `score.json` and joined into `runs.parquet` as `score_*` columns.
`tasks/jacobi-omp`: OpenMP version of a serial 2D Jacobi; scores MLUP/s and GB/s (24 B per
update) of the agent's code, the serial code and our hand-tuned `ref/` on the same cores, timed as
the difference of 2k and k iterations (`of_ref` = agent / reference).
