# perfstack

A performance stack for serving open-weight LLMs locally with **vLLM** on a GPU
cluster, and for measuring what the server and the GPUs are actually doing.

It records the **application side** (TTFT, TPOT/ITL, end-to-end latency, queue
time, KV-cache pressure, prefix-cache hit rate, throughput) alongside the
**system side** (real SM activity, memory bandwidth pressure, power, clocks,
thermals, throttling), and puts both on one timeline so they can be read
together. Every run is a folder of Parquet files you can query directly.

Target fleet: **NVIDIA A40, A100 and H100**, which differ enough that the
differences are a design constraint rather than a footnote — see
[Fleet](#the-fleet-a40-a100-h100).

```
          ┌──────────────┐   HTTP   ┌───────────────────┐
 load ───▶│ load         │─────────▶│  vLLM             │
          │ generator    │          │  (own venv/image) │
          └──────┬───────┘          └─────────┬─────────┘
                 │ per-request                │ /metrics
                 │ timings                    │ (scraped, 250 ms)
                 ▼                            ▼
          ┌───────────────────────────────────────────┐
          │  runs/<date>/<run>/  *.parquet + raw/     │
          └───────────────────────────────────────────┘
                 ▲
                 │ 100 ms samples (DCGM, else NVML)
          ┌──────┴────────┐
          │ node GPU agent│  one per node, stdlib only
          └───────────────┘
```

---

## Quick start

No GPU and no vLLM needed to run the whole thing — there is a built-in mock
server that runs a real continuous-batching scheduler.

```bash
python -m venv .venv && .venv/bin/pip install -e .          # or: uv sync
.venv/bin/python -m perf.cli doctor                         # what can this box collect?

.venv/bin/python -m perf.cli mock --port 8100 &             # fake vLLM
.venv/bin/python -m perf.cli run --model mock --workload smoke
```

`perf run` prints a summary and then checks its own invariants:

```
=== invariants ===
[PASS] histogram count delta == client successful request count -- histogram dn=120, client=120
[PASS] client/server mean e2e agree within the client-overhead budget -- gap=7.7ms (1.83%)
[PASS] cumulative counters never decrease
[PASS] scrape interval p99 < 2x requested -- ratio=1.01
[PASS] gpu sample interval p99 < 2x requested -- ratio=1.13, skipped=0
[PASS] Little's law residual < 10% -- residual=1.58%
```

Against a real server:

```bash
vllm serve Qwen/Qwen3-8B --port 8000 --enable-prefix-caching     # in its own env
perf run --model qwen3-8b-a100 --workload rate-sweep
perf sweep --model qwen3-8b-a100 --workload rate-sweep --rates 2,4,8,16,32
perf analyze                     # most recent run
perf validate                    # just the invariants
perf list
```

In Apptainer containers on a laptop (harness image, vLLM on CPU or GPU, one-command
benchmark): [benchmarking.md](benchmarking.md#on-a-laptop).

Useful flags: `--set workload.output_len=256` overrides any spec field;
`--no-collect` runs the load with the collectors off, so you can measure the
harness's own cost.

---

## The metrics worth recording

This is the heart of the project, so it is worth being explicit about *why* each
metric is here. All names are vLLM's **V1** names — see
[renamed metrics](#renamed-and-removed-metrics), because the old ones do not
error, they silently return nothing.

### 1. Latency, as a user experiences it

| Metric | vLLM metric | Why it matters |
|---|---|---|
| Time to first token | `vllm:time_to_first_token_seconds` | Perceived responsiveness. It is prefill plus queueing, so it is the first thing to degrade under load. |
| Inter-token latency | `vllm:inter_token_latency_seconds` | The gap between streamed tokens — how smooth output feels. Spikes expose preemption and batch churn. |
| Time per output token | `vllm:request_time_per_output_token_seconds` | Per request, `(e2e − TTFT) / (output_tokens − 1)`. **vLLM records 0 for requests of ≤1 token**, so filter those before averaging or they drag the mean down. |
| End-to-end latency | `vllm:e2e_request_latency_seconds` | The SLO that actually matters. Meaningless without the output length next to it. |
| Queue time | `vllm:request_queue_time_seconds` | Separates "the server is slow" from "the server is oversubscribed". The most useful single number for capacity planning. |
| Prefill time | `vllm:request_prefill_time_seconds` | The compute-bound phase. Scales with prompt length. |
| Decode time | `vllm:request_decode_time_seconds` | The memory-bandwidth-bound phase. Scales with output length and batch size. |

Two points that are easy to get wrong:

**Record distributions, not means.** The tail is the product requirement. A mean
TTFT hides the p99 that people complain about. We keep p50/p90/p95/p99 and max.

**TPOT and ITL are not the same thing.** TPOT is a per-request average across its
decode phase; ITL is the distribution of individual gaps. A request can have a
perfectly healthy TPOT and still stutter badly. We record both, and
`itl_jitter_ratio` (p99/p50) plus a count of stalls over 3× the median.

### 2. Throughput and efficiency

| Metric | vLLM metric | Why it matters |
|---|---|---|
| Prompt tokens | `vllm:prompt_tokens_total` | Prefill work done. A counter — take a rate. |
| Generated tokens | `vllm:generation_tokens_total` | **Output tokens/sec is the headline throughput number.** |
| Finished requests | `vllm:request_success_total{finished_reason}` | Split by `stop` / `length` / `abort`. A rising `length` share means truncation; rising `abort` means clients giving up. Either one invalidates your latency stats. |
| Prompt / generation length | `vllm:request_prompt_tokens`, `vllm:request_generation_tokens` | The workload shape. Latency figures mean nothing without it. |

The trade-off this stack exists to measure: **throughput and latency are in
tension.** Bigger batches raise tokens/sec and worsen TTFT. The goal is to find
the knee — which is why **goodput** (requests/sec actually meeting an SLO) is a
better objective than raw throughput, and why `perf` reports it by default.

### 3. KV cache and memory pressure — the heart of vLLM

| Metric | vLLM metric | Why it matters |
|---|---|---|
| KV-cache utilization | `vllm:kv_cache_usage_perc` | Fraction (0–1) of KV blocks in use. **The primary saturation signal.** As it approaches 1 the scheduler starts preempting and TTFT collapses. |
| Prefix-cache hits / queries | `vllm:prefix_cache_hits`, `vllm:prefix_cache_queries` | Their ratio is the hit rate. Cuts prefill cost directly — the biggest cheap win for a shared system prompt or multi-turn chat. |
| Cache configuration | `vllm:cache_config_info` | Labels carry `block_size`, `enable_prefix_caching`, `gpu_memory_utilization`. Needed to make a run reproducible. |
| Block lifetime / idle / reuse gap | `vllm:kv_block_lifetime_seconds`, `..._idle_before_evict_seconds`, `..._reuse_gap_seconds` | Optional (`--kv-cache-metrics-sample`). Shows whether eviction is destroying reuse — i.e. whether more KV space would actually help. Note it perturbs what it measures, so it is part of the spec hash. |

KV utilization is what makes everything else legible. Plotting TTFT p95 against
KV utilization is what turns *"it got slow"* into *"we ran out of cache blocks"*.
`Run.kv_pressure_curve()` bins TTFT by KV-utilization decile at send time.

Note that `mem_used_bytes` from NVML is **not** the KV pressure signal: vLLM
pre-allocates its pool, so that number is near-flat all run. It is a check that
`gpu_memory_utilization` left enough room — a configuration check, not a load
signal.

### 4. Scheduler and admission

| Metric | vLLM metric | Why it matters |
|---|---|---|
| Running requests | `vllm:num_requests_running` | The effective batch size. Explains where you sit on the throughput/latency curve. |
| Waiting requests | `vllm:num_requests_waiting` | Queue depth. Sustained growth means you are past capacity: add replicas, not bigger batches. |
| Admission rejections | `vllm:admission_rejections_total{reason}` | Load shedding. Without it, rejected requests look like a client bug. |

**Preemption** is the thing to watch for. A preempted request goes back to the
waiting queue and **restarts its prefill**, so the work already done is thrown
away. The signature is an ITL spike with KV utilization near 1. A V1 preemption
counter is not confirmed to exist, so we scrape it if present and otherwise infer
preemption from ITL stall counts and anomalous decode-time tails.

### 5. The system side — and the trap in it

> **`nvidia-smi` / NVML `utilization.gpu` is not utilization.**

It reports only whether *any* kernel was resident during the sample window. It
says nothing about how much of the GPU the work used. A documented H100 inference
case showed `GPU_UTIL` at **100%** while `SM_ACTIVE` was **0.18** and tensor-pipe
activity **0.04**. The dashboard said "full"; the tensor cores were 4% busy.

So DCGM profiling fields are the primary source:

| Metric | DCGM field | Why it matters |
|---|---|---|
| SM activity | `DCGM_FI_PROF_SM_ACTIVE` | How busy the SMs really are. NVIDIA's guidance: ≥0.8 is necessary but not sufficient; <0.5 means ineffective use. |
| SM occupancy | `DCGM_FI_PROF_SM_OCCUPANCY` | Needed *alongside* the above, because `SM_ACTIVE` goes high even with one resident warp per SM. The pair is the real story. |
| Tensor-core activity | `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE` | Whether the matmuls are hitting tensor cores at all. Low means the wrong kernel or dtype. |
| DRAM activity | `DCGM_FI_PROF_DRAM_ACTIVE` | Memory-bandwidth pressure. **Decode is bandwidth-bound, so this is what explains decode speed.** |
| Interconnect | `DCGM_FI_PROF_PCIE_*`, `DCGM_FI_PROF_NVLINK_*` | Tensor-parallel communication cost. This is why TP=8 is not 8× throughput. |

Taken together, `SM_ACTIVE` / `PIPE_TENSOR_ACTIVE` / `DRAM_ACTIVE` answer
**"bound by what?"** — the question a performance stack exists to answer. Caveat:
a warp stalled on memory still counts as SM-active, so `SM_ACTIVE` over-reports
on its own.

NVML is the always-available fallback and the right source for a few things DCGM
is not needed for:

- **Energy** — `nvmlDeviceGetTotalEnergyConsumption` is a monotone mJ counter.
  **Diff it; do not integrate power.** Power samples are internally averaged, lag,
  and under-report transients, so integrating them under-reports energy.
- **Power draw** against the board limit — the denominator for tokens/joule.
- **SM and memory clocks** — reveal downclocking (`clock_droop`).
- **Temperature and throttle reasons** — a thermally throttled node silently
  produces worse latency and otherwise looks like an unexplained regression.

The agent uses DCGM when present and degrades to NVML when not, recording which
in the manifest. With no GPU at all it uses a synthetic backend, so the pipeline
is testable on a laptop.

### 6. Derived metrics

Computed in analysis, not collected. These are what make the dataset useful
rather than merely large.

| Metric | What it tells you |
|---|---|
| `goodput_requests_per_s` | Requests/sec meeting the SLO. The real capacity number. |
| `goodput_output_tokens_per_s` | Tokens/sec counted **only** from SLO-compliant requests. |
| `output_tokens_per_s_per_gpu` | Normalized, so TP/PP configurations and model sizes compare fairly. |
| `tokens_per_s_per_tbps` | Decode throughput per TB/s of peak bandwidth. Should be ~constant across A40/A100/H100 for one model and dtype. A deviation is a finding. |
| `util_illusion` | `util_gpu_pct/100 − sm_active`. How much your dashboard is lying. |
| `bound_by` | `memory_bandwidth_bound` / `compute_bound` / `starvation` / `mixed`. Expect decode bandwidth-bound and prefill compute-bound; a violation is worth investigating. |
| `joules_per_mtok`, `kwh_per_mtok` | Energy per million output tokens, from the energy counter. |
| `usd_per_mtok`, `usd_per_mtok_goodput` | Cost, and cost per *SLO-compliant* million tokens. |
| `clock_droop`, `throttled_sample_fraction` | Whether the hardware was quietly holding back. |
| `sm_active_spread` | p95−p5 across owned GPUs. Under pipeline parallelism, asymmetry is expected — so never report a bare mean. |
| `itl_jitter_ratio` | ITL p99/p50. Output smoothness, which TPOT hides. |
| `littles_law_residual` | A self-check, see [below](#how-the-stack-checks-itself). |

Several of these are **guarded**: where an input is missing or two runs are not
comparable, the metric is omitted with a stated reason rather than estimated.
`perf analyze` prints these under `unavailable`:

```
-- unavailable (stated, not estimated)
   mfu: dense peak FLOPS for bfloat16 is not published for 'NVIDIA A40';
        fill config/gpus.toml from the datasheet before reporting MFU
   cost: slo.usd_per_gpu_hour is 0: set it to enable cost metrics
```

---

## Renamed and removed metrics

A stale tutorial will hand you names that **do not error** — they just return
nothing, and you get blank panels. These are the current mappings:

| Dead name | Use instead |
|---|---|
| `vllm:gpu_cache_usage_perc` | `vllm:kv_cache_usage_perc` |
| `vllm:time_per_output_token_seconds` | `vllm:inter_token_latency_seconds` |
| `vllm:time_in_queue_requests` | `vllm:request_queue_time_seconds` |
| `vllm:num_requests_swapped`, `vllm:cpu_cache_usage_perc` | Gone — swap preemption is unused in V1 |
| `vllm:avg_prompt_throughput_toks_per_s` | Gone — derive a rate from `vllm:prompt_tokens_total` |
| `vllm:tokens_total` | Never implemented |

So the scraper **asserts the metric contract on startup** and refuses to run
otherwise:

```
MetricContractError: missing required metrics: vllm:kv_cache_usage_perc
deprecated metric 'vllm:gpu_cache_usage_perc' is being served;
  use vllm:kv_cache_usage_perc
```

The full registry is [perf/collectors/registry.py](../perf/collectors/registry.py).

---

## The fleet: A40, A100, H100

Figures from NVIDIA's product pages. **Dense values are derived by halving
NVIDIA's published sparse figures** — NVIDIA prints "with sparsity" by default,
and using those numbers is the most common error in tables like this.

| | A40 | A100 80GB PCIe | A100 80GB SXM | H100 80GB SXM |
|---|---|---|---|---|
| Memory | 48 GB GDDR6 | 80 GB HBM2e | 80 GB HBM2e | 80 GB HBM3 |
| Peak bandwidth | **696 GB/s** | **1,935 GB/s** | **2,039 GB/s** | **3,350 GB/s** |
| BF16 dense | *not published* | 312 TFLOPS | 312 TFLOPS | 989 TFLOPS |
| FP8 | **no** | **no** | **no** | **yes**, 1,979 TFLOPS |
| NVLink | 112.5 GB/s, **bridge only** | 600 GB/s, bridge | 600 GB/s | 900 GB/s |
| TDP | 300 W | 300 W | 400 W (→500) | up to 700 W |
| MIG | **no** | 7 | 7 | 7 |

What follows from that, and is enforced in code:

1. **Bandwidth spans ~4.8×.** Decode is bandwidth-bound, so decode tokens/sec
   should track peak bandwidth almost linearly. That is a falsifiable prediction,
   and checking it is the best early validation that the stack measures what it
   claims to — hence `tokens_per_s_per_tbps`.
2. **FP8 is H100-only.** An FP8 H100 run against a BF16 A100 run looks like a 2×
   hardware win that is really a dtype change. `derive.compare_guard()` refuses
   the comparison, and `validate` fails a run that requests FP8 on a GPU without
   it.
3. **A40 has no NVLink fabric**, only a two-slot bridge. TP beyond 2 A40s crosses
   PCIe and falls off a cliff. `nvidia-smi topo -m` is recorded per node because
   it is what explains a TP scaling failure.
4. **DCGM watch groups must be per GPU model.** DCGM rejects a whole group's
   watch if *any* member GPU lacks a requested profiling field, and
   dcgm-exporter is known to probe GPU 0 and apply that field set to all GPUs. On
   a mixed fleet that silently breaks collection.
5. **MIG profiling ratios are not trustworthy.** `SM_ACTIVE` has a known open
   defect reporting above 100% per MIG instance, so under MIG the profiling
   ratios are suppressed rather than fed into roofline math.

Peak specs live in [config/gpus.toml](../config/gpus.toml). **A40's dense BF16
figure is absent on purpose** — it is not on NVIDIA's product page, so it is held
as null and A40 MFU reports as unavailable rather than guessed. Fill it from the
datasheet if you need it.

Also recorded for reproducibility, because they silently change results:
the **applied** power limit (TDP is configurable on H100 and A100 SXM), and
whether clocks were locked (`scripts/launch_vllm.sh --lock-clocks`).

---

## How the stack checks itself

Measurement code that is quietly wrong is worse than none, so every run is
self-checked and a failure refuses to report numbers.

**Drain barriers make histogram diffs exact.** `/metrics` histograms are
cumulative since server start, so a per-run distribution needs
snapshot-and-diff. At each phase boundary the harness stops submitting, polls
until `num_requests_running == 0 and num_requests_waiting == 0`, and only then
takes a forced out-of-band snapshot. Diffing two *quiesced* snapshots makes the
bracket error **zero** rather than "one scrape interval of in-flight requests".

**The keystone check.** The histogram's count delta must equal the client's
successful-request count, exactly. That one integer comparison ties together the
client clock, the server clock, the Prometheus parser, the drain barriers and the
diffing arithmetic:

```
[PASS] histogram count delta == client successful request count -- histogram dn=120, client=120
```

**A counter that goes backwards is a reset, not rounding.** It is raised, never
clamped to zero, and the run is marked invalid — because the cause is a server
restart mid-run or, nastier, two vLLM processes behind one port, where you are
diffing across replicas. An invalid run **emits no run-level numbers at all**;
they would look entirely plausible, which is exactly the problem.

**Percentiles from buckets are intervals.** We emit `p99_lower`, `p99_upper` and
`p99_interp`, never a single number pretending to precision. If the target falls
in the `+Inf` bucket, the upper bound is reported as infinite, because it is.

**Division of labour.** Client-side per-request arrays are ground truth for
TTFT/ITL/TPOT/E2E percentiles. Histogram diffs are the *only* source for
queue/prefill/decode time, so for those the mean is exact and percentiles are
intervals. Cross-checking the two is informative in itself: the gap between
histogram mean E2E and client mean E2E **is** your client-side overhead.

**Little's law.** Mean in-flight work should equal arrival rate × time in system.
The useful form compares the server's sampled `running + waiting` gauges against
rate × the server's own histogram mean — two entirely different mechanisms, so
the residual tests our sampling and window arithmetic. It runs on every run.

**Sampling health.** Achieved intervals (p50/p99) and skipped samples are
recorded. A sampler that silently fell behind is a silently wrong run.

**Bucket edges are hashed.** `hist_schema_hash` refuses cross-run percentile
comparison when vLLM changes its bucket edges between versions.

```bash
.venv/bin/python -m pytest tests/ -q      # 71 tests, no GPU required
```

---

## Run artifacts

Layout matches the `void-agents` convention on the `pipeline` branch, so
artifacts from both can share one `runs/` tree.

```
runs/<YYYY-MM-DD>/<HH-MM-SS>_<model>_<workload>_<spec_hash>/
  manifest.json          the reproducibility contract
  requests.parquet       one row per request (client-side ground truth)
  server_samples.parquet long format: every scraped series
  gpu_samples.parquet    per (sample, gpu_uuid)
  devices.parquet        static per GPU — the attribution table
  events.parquet         phase boundaries and anomalies
  hist_windows.parquet   derived: diffed distributions per phase
  grid.parquet           derived: the 1 s unified timeline
  summary.json           derived: the numbers, or a refusal
  raw/
    metrics/*.prom.gz    every scrape, verbatim
    client_records.jsonl per-request records with per-chunk timings
```

`spec_hash` is derived from the resolved run spec, so a sweep produces one
distinct hash per cell and "same config, different time" is detectable. Where the
server happens to listen is deliberately excluded from it.

The **raw `/metrics` archive matters**: when the parser turns out to have been
wrong six weeks later, it is the only recourse. `perf ingest --rebuild`
regenerates every derived table from `raw/`.

Files are the source of truth and can be queried directly:

```sql
-- duckdb
SELECT phase, count(*), quantile(ttft_s, 0.95) AS ttft_p95
FROM 'runs/*/*/requests.parquet' GROUP BY 1;
```

```python
from perf.analysis.run import open_run
run = open_run()                                   # most recent
run.derived().values["util_illusion"]
run.kv_pressure_curve()                            # TTFT vs KV pressure
run.requests_with_server_state()                   # as-of joined
```

### Three clocks, one timeline

Positions use `t_unix` (UTC epoch seconds); **durations always come from the
monotonic clock of whichever host measured them**, never from differences of
`t_unix`.

Prometheus text carries no timestamp, so a scrape's true instant lies in
`[t_send, t_recv]`. We store `t_send + rtt/2` and keep `rtt_s` so analysis can
widen its error bars — and a rising `rtt_s` is itself a signal that the engine
loop is blocked.

For a remote node the agent exposes `/ping`, and clock skew is **measured**
(NTP four-timestamp method, min-delay of a 20-sample burst, drift fitted across
three bursts) rather than assumed. NTP on a cluster is routinely 1–50 ms off,
which is the same order as the sampling interval — enough to make "GPU power
spiked *before* the request arrived".

Three joins, and canonical tables are never resampled:
`asof_attach` (server state a request entered, with a tolerance, nulls rather
than forward-fill across a gap), `window_agg` (GPU state over a request's
lifetime — *co-occurrence, not causation*, since under concurrency windows
overlap heavily), and `to_grid` (the 1 s timeline). GPU samples are never joined
directly onto server samples; both go onto the grid, so neither inherits the
other's jitter.

---

## Two measurement modes

Both write the same `requests.parquet` schema, with a `loadgen` column recording
which produced the row.

**Synthetic.** [`vllm bench serve`](https://docs.vllm.ai/en/latest/cli/bench/serve.html)
is reused rather than reimplemented, and gives comparability with published
numbers. Two caveats: it ships with vLLM so it must run in the *server's* env,
and if you run it on the GPU node its async client competes for CPU with vLLM's
scheduler and inflates TTFT — run it on a client node, or pin it to separate
cores and record that. Also, `--save-detailed` emits index-aligned arrays with
**no request IDs**, so its rows cannot be joined to anything server-side.

**Built-in client.** [perf/load/async_client.py](../perf/load/async_client.py) sets
`X-Request-Id` and timestamps every streamed chunk, so ITL is measured rather
than inferred, and request-level joins are possible. Use it when you need those
or a workload shape bench cannot express.

**Agent traffic: `perf observe`.** A coding agent sends the requests instead of
our load generator. `perf observe` starts the collectors, drains the server, prints
`PERF_READY <run folder>`, and waits until its stdin is closed. Then it drains
again, reads the agent's request log (`--requests`, one JSON line per request, keys
from `requests.parquet`; see [perf/observe.py](../perf/observe.py)) and writes and
checks the run as usual. The drains bracket exactly the agent's requests, so the
keystone check still holds, and it fails if anything else used the server. A
non-streaming agent gives no client-side TTFT or ITL; the server's own
distributions (`server_*` in the summary: TTFT, queue, prefill, decode, ITL) are
then the source. `agent-harness` uses it with `python harness/agent.py ... --perf`.

**Other recorded agent traffic** (planned): `void-agents` on the `pipeline` branch already
records `t_start` / `t_first_byte` / `t_end` per model request in `llm.jsonl`,
which gives TTFT and E2E for free. Its proxy accumulates chunks without
per-chunk timestamps, though, so **ITL and TPOT are not recoverable from it as
written** — recording a per-chunk timestamp array is a small upstream change.

---

## Layout

| Path | Contents |
|---|---|
| `perf/cli.py` | `doctor`, `mock`, `run`, `sweep`, `observe`, `analyze`, `validate`, `list` |
| `perf/observe.py` | `perf observe`: collect around another client's requests (a coding agent) |
| `perf/runner.py` | phases, drain barriers, manifest assembly |
| `perf/collectors/` | `registry.py` (the metric contract), `promtext.py`, `vllm_metrics.py`, `gpu_agent.py` |
| `perf/load/` | the built-in streaming client and workload shapes |
| `perf/ingest/` | `schema.py` (the single source of truth), `histdiff.py`, `writer.py`, `validate.py` |
| `perf/analysis/` | `align.py`, `derive.py`, `run.py` |
| `perf/mock/` | the fake vLLM server |
| `perf/gpus.py`, `config/gpus.toml` | the static peak table |
| `config/models/`, `config/workloads/`, `config/clusters/` | profiles, as in `void-agents` |
| `perf/transport.py`, `perf/discovery.py` | local / SSH / Docker / srun, and static / Slurm / K8s discovery |
| `perf/load/bench_serve.py` | `vllm bench serve` wrapper and result parser |
| `docker/compose.cpu.yaml` | real vLLM on CPU, for pinning metric names |
| `scripts/launch_vllm.sh` | UUID-pinned launch, topology and clock capture |
| `docker/perfstack.def` | this stack as an Apptainer image |
| `scripts/bench.sh` | one-command benchmark on a laptop (`scripts/env.sh`: its paths) |
| `scripts/pull_models.py`, `config/laptop-models.txt` | the laptop models, pinned to a commit |

Orchestrator-agnostic by design: Slurm and Kubernetes specifics are confined to
`perf/transport.py` and `perf/discovery.py` (Slurm = `SLURM_JOB_NODELIST` +
`srun --overlap`; K8s = service discovery + `kubectl exec`, agent as a DaemonSet).
Nothing else moves.

---

## Status

| Stage | What | State |
|---|---|---|
| 0 | Schemas, config, run identity, `doctor` | **done** |
| 1 | GPU-less end-to-end: mock engine, both collectors, all tables, analysis, 71 tests | **done** |
| 2 | Real vLLM on CPU in Docker; capture metric-name and bucket-edge fixtures | compose file in place, fixtures not yet captured |
| 3 | `vllm bench serve` integration and real sweeps | wrapper + result parser written and unit-tested; not yet run against a real server |
| 4 | Real GPU path: NVML/DCGM agent over SSH, clock sync, UUID attribution, MIG | designed, not implemented |
| 5 | Notebooks, cross-run comparison, agent-traffic ingestion, optional OTel tracing | not started |

### Known gaps, stated plainly

- **The mock is self-confirming by construction.** A `/metrics` we wrote agrees
  with a parser we wrote. Stage 1 proves the plumbing, *not* the metric names.
  Only Stage 2 can do that, and until it runs, no metric name here is verified
  against a real server.
- **Stage 4 is unimplemented**, so nothing has been measured on real hardware
  yet. The NVML and DCGM backends are written but exercised only against the
  synthetic path.
- **Per-request server-side timings are not obtainable from `/metrics` at all.**
  Scraping gives distributions, never "this request waited 40 ms". That needs
  vLLM's OpenTelemetry tracing joined on `X-Request-Id`; the client already sets
  the header in preparation.
- **Warm prefix caches break run-over-run reproducibility** — run 1 slow, run 5
  fast, nothing changed. Mitigate by restarting the server between sweep cells,
  randomizing prefixes unless you are studying prefix caching, and always reading
  the Δ-based hit rate to detect contamination after the fact.

---

## Sources

- [vLLM metrics design](https://docs.vllm.ai/en/stable/design/metrics/) — the authoritative V1 metric list
- [`vllm bench serve`](https://docs.vllm.ai/en/latest/cli/bench/serve.html) — load generator flags
- [Real SM utilization: when nvidia-smi lies](https://baeseokjae.github.io/posts/real-sm-utilization-nvidia-smi/) · [DCGM + Prometheus: the metrics that actually matter](https://devopsbeast.com/blog/dcgm-prometheus-gpu-observability) — the utilization trap
- [Your GPUs are lying to you](https://dev.to/alialp/your-gpus-are-lying-to-you-the-brutal-economics-of-ai-on-kubernetes-id6) — the H100 `GPU_UTIL` 100% / `SM_ACTIVE` 0.18 case
- [DCGM exporter metrics](https://docs.nvidia.com/datacenter/dcgm/latest/reference/dcgm-exporter-metrics.html) · [dcgm-exporter #764](https://github.com/NVIDIA/dcgm-exporter/pull/764) (per-model watch groups) · [DCGM #152](https://github.com/NVIDIA/DCGM/issues/152) (MIG `SM_ACTIVE` >100%)
- [NVIDIA A40](https://www.nvidia.com/en-us/data-center/a40/) · [A100](https://www.nvidia.com/en-us/data-center/a100/) · [H100](https://www.nvidia.com/en-us/data-center/h100/) product pages
