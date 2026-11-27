"""pyarrow schemas: the single source of truth for every table in a run folder.

Every writer validates against these, and `tests/test_schema.py` round-trips each
one, so a dtype drift fails a test rather than silently producing an unreadable
column six weeks later.

Conventions
-----------
* ``t_unix``   -- float64 UTC epoch seconds. The canonical axis for *positions*.
* ``t_mono_ns`` -- int64 monotonic clock of the host that produced the row.
  All *durations* come from this, never from differences of ``t_unix``.
* Low-cardinality strings are ``dictionary<int32, string>`` to keep files small.
* Unknown Prometheus labels land in a JSON catch-all so a vLLM upgrade adds rows
  rather than breaking ingest.
"""
from __future__ import annotations

import pyarrow as pa

DICT = pa.dictionary(pa.int32(), pa.string())

#: One row per request. Client-side ground truth for TTFT/ITL/TPOT/E2E.
REQUESTS = pa.schema([
    ("run_id", DICT),
    ("request_id", pa.string()),
    ("phase", DICT),
    ("loadgen", DICT),                      # "builtin" | "vllm-bench"
    ("client_worker", pa.int16()),
    ("t_send_unix", pa.float64()),
    ("t_first_token_unix", pa.float64()),
    ("t_last_token_unix", pa.float64()),
    ("ttft_s", pa.float64()),
    ("e2e_s", pa.float64()),
    ("tpot_mean_s", pa.float64()),          # computed by us, not read from bench JSON
    ("itl_s", pa.list_(pa.float64())),
    ("prompt_tokens", pa.int32()),
    ("output_tokens", pa.int32()),
    ("success", pa.bool_()),
    ("finish_reason", DICT),
    ("http_status", pa.int16()),
    ("error", pa.string()),
])

#: Long format. One row per (scrape, metric, label-set). Survives vLLM renames.
SERVER_SAMPLES = pa.schema([
    ("run_id", DICT),
    ("scrape_seq", pa.int32()),
    ("t_unix", pa.float64()),               # t_send + rtt/2
    ("t_mono_ns", pa.int64()),
    ("rtt_s", pa.float64()),                # rising rtt == engine loop blocked
    ("scrape_kind", DICT),                  # "periodic" | "boundary"
    ("phase", DICT),
    ("metric", DICT),                       # full name incl. _bucket/_sum/_count
    ("kind", DICT),                         # gauge|counter|histogram_bucket|...
    ("model_name", DICT),
    ("le", pa.float64()),                   # null unless a bucket; +Inf -> inf
    ("finished_reason", DICT),
    ("reason", DICT),
    ("labels_extra", pa.string()),          # JSON catch-all
    ("value", pa.float64()),
])

#: Per (sample, gpu_uuid). DCGM columns are null under the NVML fallback.
GPU_SAMPLES = pa.schema([
    ("run_id", DICT),
    ("node", DICT),
    ("gpu_uuid", DICT),                     # the join key -- never gpu_index
    ("gpu_index", pa.int16()),              # informational only
    ("source", DICT),                       # "dcgm" | "nvml" | "synthetic"
    ("t_unix_node", pa.float64()),          # as measured on the node
    ("t_mono_ns", pa.int64()),
    ("t_unix", pa.float64()),               # skew/drift corrected; analysis uses this
    # DCGM profiling fields -- null on NVML
    ("sm_active", pa.float64()),
    ("sm_occupancy", pa.float64()),
    ("pipe_tensor_active", pa.float64()),
    ("dram_active", pa.float64()),
    ("pcie_tx_bps", pa.float64()),
    ("pcie_rx_bps", pa.float64()),
    ("nvlink_tx_bps", pa.float64()),
    ("nvlink_rx_bps", pa.float64()),
    # NVML -- always available
    ("util_gpu_pct", pa.float64()),         # kept only to compute the illusion metric
    ("util_mem_pct", pa.float64()),
    ("mem_used_bytes", pa.int64()),
    ("power_w", pa.float64()),
    ("energy_mj", pa.int64()),              # monotone counter -- diff, don't integrate
    ("sm_clock_mhz", pa.int32()),
    ("mem_clock_mhz", pa.int32()),
    ("temp_gpu_c", pa.int16()),
    ("throttle_mask", pa.int64()),
    ("thr_sw_power", pa.bool_()),
    ("thr_hw_slowdown", pa.bool_()),
    ("thr_thermal", pa.bool_()),
    ("pstate", pa.int16()),
])

#: Static per (run, gpu). The attribution table, and where fleet heterogeneity lives.
DEVICES = pa.schema([
    ("run_id", DICT),
    ("node", DICT),
    ("gpu_uuid", DICT),
    ("gpu_index", pa.int16()),
    ("gpu_name", DICT),
    ("sku_key", DICT),                      # key into config/gpus.toml
    ("pci_bus_id", pa.string()),
    ("mem_total_bytes", pa.int64()),
    ("driver_version", DICT),
    ("cuda_version", DICT),
    # ownership / attribution
    ("server_id", DICT),
    ("owned_by_server", pa.bool_()),
    ("tp_rank", pa.int16()),
    ("pp_rank", pa.int16()),
    ("rank_inferred", pa.bool_()),
    ("attribution_method", DICT),           # uuid_contract_verified|nvml_pid_match|config_only
    ("exclusive", pa.bool_()),              # false -> refuse per-GPU energy/cost
    # fleet heterogeneity (A40 / A100 / H100)
    ("peak_hbm_bw_gbps", pa.float64()),
    ("peak_flops_bf16", pa.float64()),      # DENSE, never sparse
    ("peak_flops_fp8", pa.float64()),       # null on A40 and A100
    ("supports_fp8", pa.bool_()),
    ("mig_mode", pa.bool_()),               # true -> profiling ratios unreliable
    ("mig_instances", pa.int16()),
    ("nvlink_bw_gbps", pa.float64()),
    ("nvlink_is_bridge_only", pa.bool_()),  # A40: TP>2 crosses PCIe
    ("topo_matrix", pa.string()),           # nvidia-smi topo -m, verbatim
    ("power_limit_w", pa.float64()),        # configurable TDP -- must be recorded
    ("max_power_limit_w", pa.float64()),
    ("max_sm_clock_mhz", pa.int32()),
    ("sm_clock_locked", pa.bool_()),
])

#: Phase boundaries and anomalies.
EVENTS = pa.schema([
    ("run_id", DICT),
    ("t_unix", pa.float64()),
    ("t_mono_ns", pa.int64()),
    ("name", DICT),
    ("phase", DICT),
    ("attrs_json", pa.string()),
])

#: Derived: one row per (phase, histogram metric), from diffing boundary snapshots.
HIST_WINDOWS = pa.schema([
    ("run_id", DICT),
    ("phase", DICT),
    ("metric", DICT),
    ("n", pa.float64()),                    # delta count
    ("sum_s", pa.float64()),
    ("mean_s", pa.float64()),               # exact: sum/n
    ("p50_lower", pa.float64()), ("p50_upper", pa.float64()), ("p50_interp", pa.float64()),
    ("p90_lower", pa.float64()), ("p90_upper", pa.float64()), ("p90_interp", pa.float64()),
    ("p95_lower", pa.float64()), ("p95_upper", pa.float64()), ("p95_interp", pa.float64()),
    ("p99_lower", pa.float64()), ("p99_upper", pa.float64()), ("p99_interp", pa.float64()),
    ("le_set_hash", pa.string()),           # refuse cross-run compare if this differs
])

#: Derived: the 1 s unified timeline notebooks actually plot.
GRID = pa.schema([
    ("run_id", DICT),
    ("t_unix", pa.float64()),               # left edge of the bin
    ("phase", DICT),
    # server, from counter deltas / dt
    ("prompt_tokens_per_s", pa.float64()),
    ("generation_tokens_per_s", pa.float64()),
    ("requests_finished_per_s", pa.float64()),
    ("prefix_cache_hit_rate", pa.float64()),
    # server gauges, time-weighted
    ("num_requests_running_mean", pa.float64()),
    ("num_requests_waiting_mean", pa.float64()),
    ("kv_cache_usage_mean", pa.float64()),
    ("kv_cache_usage_p95", pa.float64()),
    # client
    ("achieved_concurrency", pa.float64()),
    ("requests_sent", pa.int32()),
    ("requests_completed", pa.int32()),
    ("errors", pa.int32()),
    # gpu, aggregated over owned GPUs
    ("sm_active_mean", pa.float64()),
    ("sm_active_spread", pa.float64()),     # p95-p5 across GPUs: pipeline bubbles
    ("pipe_tensor_active_mean", pa.float64()),
    ("dram_active_mean", pa.float64()),
    ("util_gpu_pct_mean", pa.float64()),
    ("power_w_sum", pa.float64()),
    ("mem_used_bytes_max", pa.int64()),
    ("sm_clock_mhz_mean", pa.float64()),
    ("any_throttle", pa.bool_()),
])

ALL: dict[str, pa.Schema] = {
    "requests": REQUESTS,
    "server_samples": SERVER_SAMPLES,
    "gpu_samples": GPU_SAMPLES,
    "devices": DEVICES,
    "events": EVENTS,
    "hist_windows": HIST_WINDOWS,
    "grid": GRID,
}
