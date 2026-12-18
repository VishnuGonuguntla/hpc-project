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
git checkout perf_stack        # has laptop/: this guide, perfstack.def and bench.sh
```

Run every command below from this folder, the root of the `perf_stack` checkout. `perf` reads
`config/` from the current folder and writes `runs/` there.

## 2. Build the harness image

Apptainer does not create the output folder, so make it first:

```bash
mkdir -p ~/sif
```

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

## 5. Download the models

The models for laptop runs are listed in [models.txt](models.txt), one per line: a short name,
the Hugging Face id, the revision and the context length. Download them all with:

```bash
python3 laptop/pull_models.py
```

| Command | Does |
|---|---|
| `python3 laptop/pull_models.py` | downloads every model in `models.txt`; already downloaded ones are skipped |
| `python3 laptop/pull_models.py tinyllama-1.1b` | only this one |
| `python3 laptop/pull_models.py --list` | which commit each model is pinned to, its size, whether it is on disk |
| `python3 laptop/pull_models.py --update` | moves models marked `latest` to the newest commit |

To add a model, add a line to `models.txt` and run the script again. Each model is pinned to one
commit of its Hugging Face repo, recorded in `laptop/models.lock`: a repo can change under the
same name (new weights, a new chat template), and then two runs of "the same model" would not be
comparable. `latest` in `models.txt` is pinned at the first download and only moves with
`--update`.

The files go to the normal Hugging Face cache (`~/.cache/huggingface`). The script uses the `hf`
tool inside `vllm-cpu.sif`, so nothing has to be installed. Models that need a login (Llama,
Gemma) need `export HF_TOKEN=<your token>` first.

## 6. Run a real benchmark

```bash
MODEL=tinyllama-1.1b bash laptop/bench.sh cpu cpu-smoke      # or: gpu smoke
```

Give `MODEL` a name from `models.txt`, and `bench.sh` serves exactly the pinned commit, offline,
and limits the context to what the model can take. A Hugging Face id that is not in `models.txt`
also works; vLLM then downloads its newest version on the first start.

On a CPU, use the `cpu-smoke` workload: 16 requests with prompts that fit a 2048-token
context. `smoke` sends prompts of about 3,000 tokens (see
[Known problems](#known-problems)), which small models such as TinyLlama reject.

`bench.sh` does four things:

1. It starts `vllm serve <model>` in the engine container on 127.0.0.1:8000 (default
   `Qwen/Qwen2.5-0.5B-Instruct`). The engine's output goes to `logs/engine-*.log`.
2. It waits until `/metrics` serves `vllm:` lines.
3. It runs `perf run` from `perfstack.sif` against the engine. For the GPU run it adds `--nv`, so
   the GPU agent reads the real GPU through NVML instead of the synthetic backend.
4. It stops the engine when the run ends, including after a failure or Ctrl-C.

Settings you can change for one run:

| Variable | Default | Change it when |
|---|---|---|
| `MODEL` | `Qwen/Qwen2.5-0.5B-Instruct` | another model: a name from `models.txt` (pinned, offline) or a Hugging Face id |
| `MAX_LEN` | `2048` | your workload needs longer prompts and outputs |
| `GPU_MEM` | `0.80` | the GPU runs out of memory (lower it) or the desktop uses part of the GPU |
| `DTYPE` | GPU: `auto`; CPU: `bfloat16` if the CPU has AVX512_BF16 or AMX, else `float32` | the GPU has no bfloat16 (GTX 16xx, RTX 20xx): `DTYPE=half` |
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

## 7. Look at the results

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

## Known problems

- **Prompts are about 6 times longer than requested.** The built-in load generator builds
  prompts from made-up words such as `w48213`, and tokenizers split each into about 6 tokens.
  `smoke` asks for 512 tokens and sends about 3,000. Use `cpu-smoke` on small models, or lower
  `workload.input_len` with `--set`.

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
| `MetricContractError: missing required metrics` | the vLLM version serves different metric names; this check exists on purpose, so report it instead of working around it |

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
