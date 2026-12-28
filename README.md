# void-agents

A coding agent (Pi, OpenCode or Codex: `AGENT` in `slurm/config.env`) and an inference engine (vLLM today) run in one Slurm job on an HPC GPU node. Our proxy
records every model request.

```
engine (GPU) <- record/llm_proxy.py -> llm.jsonl <- agent (CPU, only /sandbox writable)
```

## Setup

```bash
bash setup.sh cluster amd64    # on a frontend: TinyGPU, blackultra1;  arm64 for gracehop1
bash setup.sh laptop           # on a Linux laptop or WSL2;  --check only reports what is there
```

Engine, agent, model and versions are set in `slurm/config.env`. On the cluster everything goes to
`$WORK/void`; on a laptop, set the paths of your agents and models in `.env/paths.env`.
Details: [docs/setup.md](docs/setup.md).

## Benchmark on a laptop

```bash
bash scripts/bench.sh mock smoke                              # test the pipeline, no model
MODEL=tinyllama-1.1b bash scripts/bench.sh cpu cpu-smoke      # or gpu
```

## Run agents on the cluster (from the repo root)

```bash
sbatch -p a100 --gres=gpu:a100:1 slurm/run.sbatch agent hello-edit   # agent solves tasks/hello-edit
sbatch -p a100 --gres=gpu:a100:1 slurm/run.sbatch smoke              # check engine + proxy only
sbatch -p a100 --gres=gpu:a100:1 slurm/run.sbatch serve              # engine only, until the deadline
sbatch -p a100 --gres=gpu:a100:1 slurm/run.sbatch agent -c 4 -r 3 t1 t2   # each task 3x, 4 agents at once
srun --jobid=<jobid> --overlap bash slurm/agent.sh hello-edit        # agent in a running serve job
srun --jobid=<jobid> --overlap --pty bash slurm/agent.sh --chat      # chat with the agent yourself
uv run python record/analyze.py results/                             # requests.parquet, runs.parquet
```

On the Testcluster, use `-w <node>` instead of `-p/--gres`. Every run gets its own folder in
`$WORK/void/results/<date>_<time>_<jobid>_<agent>_<engine>_<model>_<task>_<rand>/` with
`manifest.json` (status ok, failed or timeout; passed; versions; node; GPU; commit), `llm.jsonl`,
`agent.jsonl`, the logs and the sandbox. Query them with DuckDB:
`select * from read_json('results/*/manifest.json')`.

New engine or agent: add a case in `slurm/config.env` (agent package and version), `slurm/lib.sh`
(`start_engine`, `run_agent`) and `setup.sh` (`install_engine`, `install_agent`).

A task is `tasks/<name>/` with `prompt.md`, `files/` and `check.py`.

## Docs

| File | Content |
|---|---|
| [docs/setup.md](docs/setup.md) | setup on the cluster and on a laptop, troubleshooting |
| [docs/agents.md](docs/agents.md) | how an agent run works, results, metrics, collectors |
| [docs/perf.md](docs/perf.md) | the performance stack in `perf/`: what it records and why |
| [docs/benchmarking.md](docs/benchmarking.md) | laptop benchmarks, workloads, agent tasks, ParEval |

Tests: `uv run pytest`.
