# How a run works

We run a coding agent (Pi) next to an inference engine (vLLM) on one GPU node, inside one Slurm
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
    A["agents/pi-1.4.0/"]
    M["models/Qwen3-4B/<br/>+ REVISION"]
    R["results/&lt;run_id&gt;/"]
  end
  subgraph N["GPU node (one Slurm job, no internet)"]
    E["engine container<br/>vLLM on GPU"]
    P["proxy container<br/>llm_proxy.py"]
    G["agent container<br/>Pi on CPU, only /sandbox writable"]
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
| Agent | `agents/pi-<version>/` | Pi from npm, mounted read-only into the agent container |
| Tools image | `images/<arch>/python3.12.sif` | small Python for the proxy and the task checks |
| Proxy packages | `pydeps/<arch>/` | httpx2, starlette, uvicorn |
| Model | `models/<name>/` | Hugging Face snapshot at a pinned commit (`REVISION`) |
| Record | `setup-<arch>.txt` | versions and image checksums |

What is used is set in `slurm/config.env`: `ENGINE`, `ENGINE_TAG`, `ENGINE_ARGS`, `AGENT`,
`AGENT_VERSION`, `MODEL`, `MAX_LEN`.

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
sbatch -p a100 --gres=gpu:a100:1 slurm/run.sbatch serve
```

On the Testcluster, use `-w <node>` instead of `-p/--gres`. Submit from the repo root.

| Mode | Starts | Does | Ends | Use it for |
|---|---|---|---|---|
| `smoke` | engine + proxy | 7 checks: the model answers, streaming works, both keys are enforced, `llm.jsonl` is complete, no key in the log, no Slurm in the agent image | after the checks (~3 min) | a new node, image or model |
| `agent <task>` | engine + proxy + agent | Pi solves `tasks/<task>`, then `check.py` decides `passed` | after the check (~3-4 min) | one task per job |
| `serve` | engine only | writes `$WORK/void/endpoints/<jobid>.env`, then waits | at the deadline, `scancel` or Ctrl-C | many tasks on one engine start |

### Agents in a running serve job

Each `agent.sh` call starts its own proxy and gets its own results folder. Several can run at
once, and each takes about 20-30 s because the engine is already up.

```bash
# from the frontend, into a batch serve job:
until [ -e $WORK/void/endpoints/<jobid>.env ]; do sleep 10; done
srun --jobid=<jobid> --overlap bash slurm/agent.sh hello-edit
scancel <jobid>
```

## 4. Interactive

```bash
salloc -p a100 --gres=gpu:a100:1 --time=01:00:00    # shell on the GPU node (check: hostname)
cd ~/hpc-project
bash slurm/run.sbatch serve > slurm/serve-$SLURM_JOB_ID.out 2>&1 &
until [ -e $WORK/void/endpoints/$SLURM_JOB_ID.env ]; do sleep 10; done
bash slurm/agent.sh hello-edit                       # repeat as often as you like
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
                     max_len, internet, serve_run, commit, started, ended
  llm.jsonl          one line per model request: timings, request, raw response
  agent.jsonl        the agent's events and tool calls
  engine.log, proxy.log, agent.stderr.log, check.txt, checks.txt (smoke), sandbox/, session/
```

| Status | Meaning |
|---|---|
| `ok` | finished (smoke: all checks passed; agent: the agent exited 0) |
| `failed` | something broke; the log shows the first error |
| `timeout` | the deadline signal came (walltime minus 300 s) |
| `stopped` | Ctrl-C or `scancel` |

`passed` (true or false) is separate from the status: it is the task check's verdict.

```sql
-- DuckDB, on a copy of results/
select run_id, mode, task, status, passed, requests, model from read_json('results/*/manifest.json');
select filename, count(*) from read_json('results/*/llm.jsonl', filename=true) group by all;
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
| `slurm/agent.sh` | an agent in a running serve job |
| `slurm/agent.md` | the system prompt we add for the agent |
| `record/llm_proxy.py` | the logging proxy |
| `tasks/<name>/` | `prompt.md`, `files/`, `check.py` |
