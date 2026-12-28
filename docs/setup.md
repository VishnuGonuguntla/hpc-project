# Setup

One script, `setup.sh` in the repo root, for the cluster and for a laptop. Re-running it skips what is
already there. Versions of engine and agents come from `slurm/config.env` in both cases.

```bash
bash setup.sh cluster amd64|arm64                  # on a frontend, into $WORK/void
bash setup.sh laptop [--check] [--engine cpu|gpu]  # on a Linux machine without Slurm
```

## Cluster

```bash
bash setup.sh cluster amd64      # CPU type of the GPU node: amd64 (TinyGPU, blackultra1) or arm64 (gracehop1)
MODEL=Qwen/Qwen3-8B bash setup.sh cluster amd64 # add another model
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

## Laptop

Linux only for now; on Windows, use a WSL2 shell (Ubuntu). You need:

- [Apptainer](https://apptainer.org/docs/admin/main/installation.html), `python3` and `curl`
- about 15 GB of free disk for the GPU engine image, plus about 3 GB for the models
  and up to 1.5 GB for the Python packages
- for the GPU engine: a working `nvidia-smi` (no CUDA install; `--nv` passes the driver into the container)

```bash
bash setup.sh laptop --check     # what is here, what is missing; downloads nothing
bash setup.sh laptop             # downloads what is missing
```

The engine is `gpu` if `nvidia-smi` works, else `cpu`; `--engine` overrides this.

| Item | Goes to | What it is |
|---|---|---|
| `python.sif` | `~/sif` | plain Python 3.12, the same image the cluster uses for proxy and perf |
| Python packages | `~/sif/pydeps` | what `perf/`, the proxy and `record/analyze.py` need; versions pinned in `setup.sh` |
| `vllm-cpu.sif` or `vllm-gpu.sif` | `~/sif` | the engine, same vLLM version as on the cluster |
| models | Hugging Face cache | those in `config/laptop-models.txt`, each at a pinned commit |

Nothing is built: the repo and the packages are mounted into the Python container, so a code change needs no
new setup. Setup imports every package once and then runs `perf doctor`.

Coding agents (Pi, OpenCode, Codex) are found and reported, not installed; setup prints the `npm`
command for the cluster's version. They are not used on a laptop yet: `slurm/lib.sh` needs a Slurm job.

### Your paths: `.env/paths.env`

The first run creates `.env/paths.env` from `config/paths.env.example`. It is gitignored and yours to
edit; setup never overwrites it.

| Variable | Default | What |
|---|---|---|
| `PI_BIN`, `OPENCODE_BIN`, `CODEX_BIN` | found on `PATH` | the agents' programs |
| `MODEL_DIRS` | none | folders with models you already have, separated by `:`; each model is a subfolder with a `config.json` |
| `HF_HOME` | `~/.cache/huggingface` | Hugging Face cache |
| `SIF_DIR` | `~/sif` | Apptainer images and Python packages |

A wrong agent or model path is an error. `HF_HOME` and `SIF_DIR` are created if missing. Variables set in
your shell win over the file.

### Models

`config/laptop-models.txt` lists the models, one per line: short name, Hugging Face id, revision, context length.
To add one, add a line and run setup again. `config/laptop-models.lock` records the commit of each model, because a
Hugging Face repo can change under the same name and two runs would then not be comparable. Commit both files.

| Command | Does |
|---|---|
| `python3 scripts/pull_models.py --list` | pinned commits, sizes, what is on disk |
| `python3 scripts/pull_models.py tinyllama-1.1b` | downloads only this one |
| `python3 scripts/pull_models.py --update` | moves models marked `latest` to the newest commit |

Run directly, `pull_models.py` does not read `.env/paths.env`: export `HF_HOME` and `SIF_DIR` if you changed them.
Gated models (Llama, Gemma) need `export HF_TOKEN=<your token>` first.

### Run Python in the container

`scripts/python.sh` is Python with all packages and this repo:

```bash
bash scripts/python.sh -m perf.cli doctor
bash scripts/python.sh record/analyze.py results/    # a copy of the cluster's results
```

### Troubleshooting

| What you see | What to do |
|---|---|
| `FATAL: ... failed to open /dev/fuse` or a capability error | add `--userns`: `apptainer exec --userns ...` (`bench.sh` already does) |
| pull runs out of space | images unpack in `$SIF_DIR/tmp`; to use another disk, set `APPTAINER_TMPDIR` and `APPTAINER_CACHEDIR` |
| CPU engine: `Illegal instruction` | the prebuilt CPU image needs newer CPU instructions than this laptop has; use the GPU path or another laptop |
| setup says `is not a program` or `no folder` | a path in `.env/paths.env` is wrong |
| GPU engine: *CUDA driver version is insufficient* | update the NVIDIA driver, or pull an older `vllm/vllm-openai` tag |
| GPU engine: out of memory at start | lower `GPU_MEM` and `MAX_LEN`, or use a smaller `MODEL` |
| engine log: 401 or a gated-model error from Hugging Face | the Qwen models need no token; for a gated model, `export APPTAINERENV_HF_TOKEN=<your token>` first |
| `MetricContractError: missing required metrics` | the vLLM version serves different metric names; this check exists on purpose, so report it instead of working around it |

Next: [run a benchmark](benchmarking.md#on-a-laptop).
