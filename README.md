# void-agents (branch `node`)

Run an open AI coding agent (Pi) on an HPC GPU node, next to its own model server (vLLM), in one
Slurm job, and record every model request it makes.

```
sbatch slurm/job2-agent.sbatch  one node, one GPU, fixed walltime
├─ vLLM container (--nv)        127.0.0.1, port and API key per job, offline
├─ record/llm_proxy.py          127.0.0.1 -> vLLM, holds the key, has its own client key, writes llm.jsonl
└─ Pi container (--containall)  only /sandbox writable, model = the proxy
-> $WORK/void/runs/<jobid>/
```

The agent sees only its sandbox, cannot see or stop the other processes, and reaches the model
only through the proxy. Everything stops a fixed time before the walltime; the run is then marked
`timeout`.

The earlier MCP setup (agent on a laptop, cluster reached over MCP) is on branch `pipeline`.

## Files

| Path | Contents |
|---|---|
| `record/llm_proxy.py` | LLM proxy: forwards any path, streams unbuffered, one JSONL line per request |
| `record/test_record.py` | proxy tests: `uv run pytest` |
| `slurm/test_jobs.py` | deadline test of job 2 with a fake `apptainer` (same command) |
| `slurm/setup.sh` | one-time downloads on a frontend: images, Pi, proxy dependencies, model |
| `slurm/common.sh` | shared part of the jobs: paths, cleanup + manifest, vLLM + proxy |
| `slurm/job1-smoke.sbatch` | Job 1: vLLM + proxy checks, no agent |
| `slurm/job2-agent.sbatch` | Job 2: Pi solves `tasks/<TASK>`, `check.py` decides `passed` |
| `slurm/agent.md` | system prompt addition for Pi (its environment and rules) |
| `tasks/hello-edit/` | smallest task: prompt, starting files, `check.py` |

## Setup

On an AlmaLinux frontend (e.g. Woody), with the CPU type of the GPU node:

```bash
bash slurm/setup.sh arm64     # gracehop1 (Testcluster)
bash slurm/setup.sh amd64     # TinyGPU / Alex
```

Everything goes to `$WORK/void`; `setup-<arch>.txt` records versions and image checksums.

## Run

From the repo root; results in `$WORK/void/runs/<jobid>/`. Pick a GPU node:

```bash
sbatch -w blackultra1 slurm/job1-smoke.sbatch                 # Testcluster (no GPU gres there)
sbatch -p a100 --gres=gpu:a100:1 slurm/job2-agent.sbatch      # TinyGPU
sbatch -p a100 --gres=gpu:a100:1 --time=00:08:00 slurm/job2-agent.sbatch   # deadline test -> status timeout
```
