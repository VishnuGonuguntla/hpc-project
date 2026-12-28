# Benchmarking

| What | Measures | Where it runs |
|---|---|---|
| [perf load generator](#on-a-laptop) | engine speed under synthetic load: TTFT, ITL, throughput, GPU | laptop, or any vLLM server |
| [agent tasks](#agent-tasks) | whether an agent solves a task, and how fast its code is | cluster |
| [ParEval](#pareval) | how correct and fast generated parallel code is | not merged yet |

What the numbers mean: [perf.md](perf.md). What an agent run records: [agents.md](agents.md).

## On a laptop

After [setup](setup.md#laptop), from the repo root:

```bash
bash scripts/bench.sh mock smoke                              # fake vLLM: tests the pipeline in seconds
MODEL=tinyllama-1.1b bash scripts/bench.sh cpu cpu-smoke      # real vLLM on the CPU
MODEL=tinyllama-1.1b bash scripts/bench.sh gpu cpu-smoke      # real vLLM on an NVIDIA GPU
```

`bench.sh` starts the engine container, waits for `/metrics`, runs `perf run` from `perfstack.sif`, and stops
the engine, also after a failure or Ctrl-C. The engine's output is in `logs/engine-*.log`. A run ends with an
`=== invariants ===` block, where every line should read `[PASS]`.

Timings on a CPU only show that the pipeline works; they say nothing about GPU performance. Without a GPU,
the GPU columns come from a synthetic backend and are placeholders.

| Variable | Default | Change it when |
|---|---|---|
| `MODEL` | `Qwen/Qwen2.5-0.5B-Instruct` | another model, see below |
| `MAX_LEN` | `2048` | your workload needs longer prompts and outputs |
| `GPU_MEM` | `0.80` | the GPU runs out of memory (lower it) or the desktop uses part of it |
| `DTYPE` | GPU: `auto`; CPU: `bfloat16` with AVX512_BF16 or AMX, else `float32` | the GPU has no bfloat16 (GTX 16xx, RTX 20xx): `DTYPE=half` |
| `KV_GB` | `4` | CPU engine: RAM for the KV cache; keep it well below your free RAM |

`MODEL` can be:

- a name from `config/laptop-models.txt`: served offline at its pinned commit
- a model folder, or the name of one in `MODEL_DIRS`: served offline, but not pinned
- any other Hugging Face id: vLLM downloads the newest version at the first start

Everything after the workload name goes to `perf run`:

```bash
bash scripts/bench.sh gpu cpu-smoke --set workload.n_requests=32 --set workload.output_len=64
```

### Workloads

They are in `config/workloads/`. Prompts are about 6 times longer than `input_len` says: the load generator
builds them from made-up words such as `w48213`, and tokenizers split each into about 6 tokens. So `smoke`
sends about 3,000 tokens, more than the default `MAX_LEN` of 2048.

| Workload | Use it for |
|---|---|
| `cpu-smoke` | laptops and small models: 16 requests that fit a 2048-token context |
| `smoke` | the mock; a real engine needs a larger `MAX_LEN` |
| `rate-sweep` | request rates on a GPU server; far too heavy for a CPU |
| `prefix-heavy` | prefix-cache behaviour: long shared prefix |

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
apptainer exec --nv ~/sif/perfstack.sif perf run --model vllm-cpu --workload cpu-smoke \
  --base-url http://127.0.0.1:8000 --set 'server.name="laptop-gpu"' --set 'server.dtype="auto"' \
  --set server.max_model_len=2048 --set server.max_num_seqs=16 --set server.gpu_memory_utilization=0.8
```

```bash
apptainer exec --nv ~/sif/perfstack.sif perf sweep --model vllm-cpu --workload cpu-smoke \
  --base-url http://127.0.0.1:8000 --rates 1,2,4,8 --set 'server.name="laptop-gpu"'
```

The `--set server.*` flags make the run's manifest say what the engine really ran with, because
the `vllm-cpu` profile describes the CPU container. For the CPU engine, use the same commands
without `--nv` and with `vllm-cpu.sif`.

### Look at the results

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

## Agent tasks

A task is `tasks/<name>/` with `prompt.md`, `files/` (the agent's sandbox), `check.py`, and optionally `ref/`
(a reference solution, never shown to the agent). Run one, or a batch, with `slurm/run.sbatch`:
[agents.md](agents.md#3-the-three-modes).

| Task | What the agent does | Score |
|---|---|---|
| `hello-edit` | edits a text file | passed or not |
| `jacobi-omp` | parallelizes a serial 2D Jacobi with OpenMP | passed, MLUP/s, GB/s, ratio to our hand-tuned code |

A check runs in the agent image (gcc, make, OpenMP), one at a time per job, after the agent has
finished; it gets the sandbox read-only as `argv[1]`, exits 0 for passed, and may print a last
line `SCORE {json}`, saved as `score.json` and joined into `runs.parquet` as `score_*` columns.
`tasks/jacobi-omp`: OpenMP version of a serial 2D Jacobi; scores MLUP/s and GB/s (24 B per
update) of the agent's code, the serial code and our hand-tuned `ref/` on the same cores, timed as
the difference of 2k and k iterations (`of_ref` = agent / reference).

## ParEval

The adapter (prompts, output format, scoring) is on the branch `implement_benchmarker`, in `benchmarker/`;
its README describes it. It is not part of this branch yet.
