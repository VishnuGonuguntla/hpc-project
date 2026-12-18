# perfstack on a laptop, with Apptainer

This guide runs the `perf_stack` benchmark pipeline in Apptainer containers on one laptop. It
follows the `node` branch's idea of one container for the engine and a separate one for the
tools. It does not use `node`'s `setup.sh`, because that script is written for the cluster
(see [the end of this guide](#why-not-slurmsetupsh-from-node)).

```
 vllm-cpu.sif or vllm-gpu.sif           perfstack.sif
 ┌──────────────────────────┐   HTTP   ┌──────────────────────────────┐
 │ vllm serve <model> :8000 │◀────────│ perf run: load, /metrics     │──▶ ./runs/<date>/<run>/
 └──────────────────────────┘          │ scraper, GPU agent, analysis │      *.parquet, summary.json
                                       └──────────────────────────────┘
```

You will have three files in `~/sif/`:

| File | Comes from | Size | What it is |
|---|---|---|---|
| `perfstack.sif` | built from `laptop/perfstack.def` | ~200 MB | the harness: `perf doctor / mock / run / sweep / analyze` |
| `vllm-cpu.sif` | pulled, prebuilt vLLM CPU image | several GB | the engine, for a laptop without an NVIDIA GPU |
| `vllm-gpu.sif` | pulled, `vllm/vllm-openai` | ~8-10 GB | the engine, for a laptop with an NVIDIA GPU |

You need only one of the two engine images.

## 0. Before you start

- **Linux.** Apptainer runs only on Linux. On Windows, install it inside WSL2 (Ubuntu) and run
  everything below in the WSL shell. On a Mac it needs a Linux VM (Lima), and there is no GPU path.
- Check the install: `apptainer --version`.
- **Disk:** about 15 GB free for the GPU image, plus about 1 GB for the model. Pulling a large
  image unpacks it in `/tmp` first. If `/tmp` is small, point Apptainer elsewhere before pulling:
  ```bash
  export APPTAINER_CACHEDIR=$HOME/.apptainer/cache APPTAINER_TMPDIR=$HOME/.apptainer/tmp
  mkdir -p $APPTAINER_CACHEDIR $APPTAINER_TMPDIR
  ```
- **GPU laptops:** `nvidia-smi` must work on the host. Apptainer's `--nv` passes the host driver
  into the container, so there is no CUDA to install.

## 1. Get the code

```bash
git clone https://github.com/VishnuGonuguntla/hpc-project.git
cd hpc-project
git checkout perf_stack
git checkout origin/claude/brave-edison-u12kgb -- laptop   # this guide, the .def and bench.sh
mkdir -p ~/sif
```

Run every command below from this folder, the root of the `perf_stack` checkout. `perf` reads
`config/` from the current folder and writes `runs/` there.

## 2. Build the harness image

```bash
apptainer build ~/sif/perfstack.sif laptop/perfstack.def
```

This takes 1-2 minutes. It starts from `python:3.12-slim`, copies `perf/`, `config/` and
`tests/` in, and installs perfstack with `nvidia-ml-py` (GPU agent), `duckdb` and `matplotlib`.

If the build stops with *"you must be root"* or a fakeroot error, use one of these:

```bash
apptainer build --fakeroot ~/sif/perfstack.sif laptop/perfstack.def
```

```bash
sudo apptainer build ~/sif/perfstack.sif laptop/perfstack.def
```

`--fakeroot` needs a line for your user in `/etc/subuid` and `/etc/subgid`. Most distributions
add it when the user is created; if yours didn't, run `sudo apptainer config fakeroot --add $USER`.

Check the image:

```bash
apptainer exec ~/sif/perfstack.sif perf doctor
```

```bash
apptainer exec --pwd /opt/perfstack ~/sif/perfstack.sif python -m pytest -q -p no:cacheprovider
```

The second command runs the test suite inside the container; it should end with `71 passed`.

## 3. Test the whole pipeline first, with no engine download

perfstack includes a fake vLLM server (`perf mock`) with a real batching scheduler. Use it to
check that the harness, the scraper and the analysis all work before you download gigabytes:

```bash
bash laptop/bench.sh mock smoke
```

The run ends with an `=== invariants ===` block in which every line reads `[PASS]`. The run is
in `runs/<date>/<time>_mock-..._smoke_<hash>/`. Without a GPU, the GPU columns come from a
synthetic backend, so their numbers are placeholders.

## 4. Get an engine image

Use the same vLLM version as `node` (`ENGINE_TAG=v0.26.0` in `slurm/config.env`), so numbers from
the laptop and the cluster come from the same engine.

**No NVIDIA GPU: vLLM on the CPU**

```bash
apptainer pull ~/sif/vllm-cpu.sif docker://public.ecr.aws/q9t5s3a7/vllm-cpu-release-repo:v0.26.0
```

`docker/vllm-cpu.Dockerfile` on `perf_stack` pins `v0.11.0`, but that tag does not exist in this
repository (there are `v0.11.1` and `v0.11.2`). Use `v0.26.0` or another tag that exists.
Timings on a CPU are useful only to check that the pipeline works and that the metric names are
right; they say nothing about GPU performance.

**NVIDIA GPU**

```bash
apptainer pull ~/sif/vllm-gpu.sif docker://vllm/vllm-openai:v0.26.0
```

This is the same image the cluster uses (`node` pulls it through the university's Docker Hub
mirror). Quick check that the container can see the GPU:

```bash
apptainer exec --nv ~/sif/vllm-gpu.sif nvidia-smi
```

## 5. Run a real benchmark

```bash
bash laptop/bench.sh cpu smoke      # or: gpu
```

`bench.sh` does four things:

1. It starts `vllm serve Qwen/Qwen2.5-0.5B-Instruct` in the engine container on 127.0.0.1:8000.
   The first start downloads the model (~1 GB) to `~/.cache/huggingface`, so it can take several
   minutes. The engine's output goes to `logs/engine-*.log`.
2. It waits until `/metrics` serves `vllm:` lines.
3. It runs `perf run` from `perfstack.sif` against the engine. For the GPU run it adds `--nv`, so
   the GPU agent reads the real GPU through NVML instead of the synthetic backend.
4. It stops the engine when the run ends, including after a failure or Ctrl-C.

Settings you can change for one run:

| Variable | Default | Change it when |
|---|---|---|
| `MODEL` | `Qwen/Qwen2.5-0.5B-Instruct` | you have room for a bigger model, e.g. `MODEL=Qwen/Qwen3-1.7B` |
| `MAX_LEN` | `2048` | your workload needs longer prompts and outputs |
| `GPU_MEM` | `0.80` | the GPU runs out of memory (lower it) or the desktop uses part of the GPU |
| `DTYPE` | `auto` | the GPU has no bfloat16 (GTX 16xx, RTX 20xx): `DTYPE=half` |
| `KV_GB` | `4` | CPU engine: RAM for the KV cache; keep it well below your free RAM |
| `SIF_DIR` | `~/sif` | your `.sif` files are somewhere else |

Example: `MODEL=Qwen/Qwen3-1.7B GPU_MEM=0.7 bash laptop/bench.sh gpu smoke`

Everything after the workload name goes to `perf run`:

```bash
bash laptop/bench.sh gpu smoke --set workload.n_requests=32 --set workload.output_len=64
```

`rate-sweep` (300 requests at 1024 input tokens) is far too heavy for a CPU engine; on a CPU,
stay with `smoke` and make it smaller with `--set`.

### The same steps without bench.sh

These are the steps `bench.sh` runs. Use them when you want to keep the engine running between
several runs (a warm engine and a warm prefix cache change the results, so keep that in mind).

Terminal 1, the engine:

```bash
apptainer exec --nv ~/sif/vllm-gpu.sif vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --host 127.0.0.1 --port 8000 --max-model-len 2048 --max-num-seqs 16 \
  --enable-prefix-caching --gpu-memory-utilization 0.8
```

Terminal 2, the benchmark (wait until terminal 1 prints *"Application startup complete"*):

```bash
apptainer exec --nv ~/sif/perfstack.sif perf run --model vllm-cpu --workload smoke \
  --base-url http://127.0.0.1:8000 --set 'server.name="laptop-gpu"' --set 'server.dtype="auto"' \
  --set server.max_model_len=2048 --set server.max_num_seqs=16 --set server.gpu_memory_utilization=0.8
```

```bash
apptainer exec --nv ~/sif/perfstack.sif perf sweep --model vllm-cpu --workload rate-sweep \
  --base-url http://127.0.0.1:8000 --rates 1,2,4,8 --set 'server.name="laptop-gpu"'
```

The `--set server.*` flags make the run's manifest say what the engine really ran with, because
the `vllm-cpu` profile describes the CPU container. For the CPU engine, use the same commands
without `--nv` and with `vllm-cpu.sif`.

## 6. Look at the results

```bash
apptainer exec ~/sif/perfstack.sif perf list
```

```bash
apptainer exec ~/sif/perfstack.sif perf analyze
```

```bash
apptainer exec ~/sif/perfstack.sif perf validate
```

`perf analyze` and `perf validate` use the most recent run; pass a run folder to choose another.
Every run is a folder of Parquet files. To query all of them with DuckDB, which is in the image:

```bash
apptainer exec ~/sif/perfstack.sif python -c "import duckdb; print(duckdb.sql(\"\"\"
  select phase, count(*) n, quantile(ttft_s, 0.95) ttft_p95, quantile(e2e_s, 0.95) e2e_p95
  from 'runs/*/*/requests.parquet' group by 1\"\"\"))"
```

## Troubleshooting

| What you see | What to do |
|---|---|
| `FATAL: ... failed to open /dev/fuse` or a capability error | add `--userns`: `apptainer exec --userns ...` (`bench.sh` already does) |
| build: *no mapping entry found in /etc/subuid* | `sudo apptainer config fakeroot --add $USER`, or build with `sudo` |
| pull runs out of space | set `APPTAINER_TMPDIR` and `APPTAINER_CACHEDIR` as in [step 0](#0-before-you-start) |
| CPU engine: `Illegal instruction` | the prebuilt CPU image needs newer CPU instructions than this laptop has; use the GPU path or another laptop |
| GPU engine: *CUDA driver version is insufficient* | update the NVIDIA driver, or pull an older `vllm/vllm-openai` tag |
| GPU engine: out of memory at start | lower `GPU_MEM` and `MAX_LEN`, or use a smaller `MODEL` |
| engine log: 401 or a gated-model error from Hugging Face | the Qwen models need no token; for a gated model, `export APPTAINERENV_HF_TOKEN=<your token>` first |
| run ends with `ArrowInvalid: Could not convert nan ... to int64` | a `perf_stack` bug, see below. The measured data is already saved |
| `MetricContractError: missing required metrics` | the vLLM version serves different metric names; this check exists on purpose, so report it instead of working around it |

### Known bug in perf_stack: about 1 run in 6 crashes at the end

The crash comes from the analysis step after the run (`write_derived` in `perf/analysis/run.py`).
On the 1-second timeline (`grid.parquet`), a second with no GPU sample gets NaN in an int64
column such as `mem_used_bytes_max`, and `perf/ingest/writer.py` cannot store NaN in an int64
column. `requests.parquet`, the server and GPU samples and `raw/` are already written; only
`grid.parquet` and `summary.json` are missing. Re-running does not help, because the NaN is in
that run's data. In testing it happened in 1 of 6 mock runs. The fix belongs in `to_table` in
`writer.py`: turn NaN into None before building the column.

## Why not slurm/setup.sh from node?

`node` solves the same problem on the cluster: `setup.sh` pulls `vllm/vllm-openai:v0.26.0` as a
`.sif`, and `lib.sh` starts it with `apptainer exec --nv --cleanenv --containall`. On a laptop
that script does not work as it is:

- it needs `$WORK` (the cluster's work file system) and puts everything in `$WORK/void`;
- it pulls through `dockerhub-mirror.rrze.uni-erlangen.de`, which may not be reachable from
  outside the university network;
- `run.sbatch` expects Slurm (`$SLURM_SUBMIT_DIR`, `$SLURM_JOB_ID`, `module load`);
- the default model and context (`Qwen3-4B`, 32768 tokens) don't fit on most laptop GPUs.

It also measures something different: `node` runs a coding agent through a logging proxy and
records `llm.jsonl`, while `perf_stack` generates synthetic load and records `/metrics` and GPU
counters. This guide reuses `node`'s engine image and version, so the two can be compared.

## What was tested

- Building `perfstack.sif` from `perfstack.def` with Apptainer 1.4.5 (amd64), the test suite in
  the container (71 passed), `perf doctor`, and `bench.sh mock smoke` with all invariants passing.
- Not tested: pulling and running `vllm-cpu.sif` and `vllm-gpu.sif`, and the model download.
  The test machine's network did not allow those downloads, and it has no GPU. The engine
  commands follow vLLM's CLI and `node`'s `lib.sh`. Expect the first real run to need small
  adjustments.
