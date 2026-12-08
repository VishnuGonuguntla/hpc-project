# void-agents (branch `node`)

Run an open AI coding agent (Pi) on an HPC GPU node, next to its own model server (vLLM), in one
Slurm job, and record every model request it makes.

```
sbatch slurm/void.sbatch      one node, one GPU, fixed walltime
├─ vLLM container (--nv)        127.0.0.1:8000, per-job API key, offline
├─ record/llm_proxy.py          127.0.0.1:8400 -> vLLM, holds the key, writes llm.jsonl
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
| `slurm/setup.sh` | one-time downloads on a frontend: images, Pi, proxy dependencies, model |
| `slurm/probe.sbatch` | probe of what Apptainer allows on a compute node; result in `void-probe-158794.out` |
| `tasks/hello-edit/` | smallest task: prompt, starting files, `check.py` |

## Setup

On an AlmaLinux frontend (e.g. Woody), with the CPU type of the GPU node:

```bash
bash slurm/setup.sh arm64     # gracehop1 (Testcluster)
bash slurm/setup.sh amd64     # TinyGPU / Alex
```

Everything goes to `$WORK/void`; `setup-<arch>.txt` records versions and image checksums.
