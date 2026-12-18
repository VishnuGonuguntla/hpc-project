"""What we expect on vLLM's ``/metrics``, and what must never appear.

A stale metric name does not error -- it silently returns nothing, which is the
most common failure of this kind of tooling. So the scraper asserts the expected
set is present at startup and fails loudly otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass

P = "vllm:"

# --- gauges -----------------------------------------------------------------
NUM_RUNNING = P + "num_requests_running"
NUM_WAITING = P + "num_requests_waiting"
KV_CACHE_USAGE = P + "kv_cache_usage_perc"
CACHE_CONFIG_INFO = P + "cache_config_info"

# --- counters ---------------------------------------------------------------
PROMPT_TOKENS = P + "prompt_tokens_total"
GENERATION_TOKENS = P + "generation_tokens_total"
REQUEST_SUCCESS = P + "request_success_total"
PREFIX_CACHE_QUERIES = P + "prefix_cache_queries"
PREFIX_CACHE_HITS = P + "prefix_cache_hits"
ADMISSION_REJECTIONS = P + "admission_rejections_total"

# --- histograms -------------------------------------------------------------
TTFT = P + "time_to_first_token_seconds"
ITL = P + "inter_token_latency_seconds"
TPOT = P + "request_time_per_output_token_seconds"
E2E = P + "e2e_request_latency_seconds"
QUEUE_TIME = P + "request_queue_time_seconds"
PREFILL_TIME = P + "request_prefill_time_seconds"
DECODE_TIME = P + "request_decode_time_seconds"
REQ_PROMPT_TOKENS = P + "request_prompt_tokens"
REQ_GENERATION_TOKENS = P + "request_generation_tokens"

#: Must be present, or the run is not measurable at all.
REQUIRED_GAUGES = (NUM_RUNNING, NUM_WAITING, KV_CACHE_USAGE)
REQUIRED_COUNTERS = (PROMPT_TOKENS, GENERATION_TOKENS, REQUEST_SUCCESS)
REQUIRED_HISTOGRAMS = (TTFT, E2E)

#: Wanted, but absent on some builds/versions. Collected if present; never required.
OPTIONAL_HISTOGRAMS = (
    ITL, TPOT, QUEUE_TIME, PREFILL_TIME, DECODE_TIME,
    REQ_PROMPT_TOKENS, REQ_GENERATION_TOKENS,
    P + "kv_block_lifetime_seconds",          # needs --kv-cache-metrics-sample
    P + "kv_block_idle_before_evict_seconds",
    P + "kv_block_reuse_gap_seconds",
)
OPTIONAL_COUNTERS = (PREFIX_CACHE_QUERIES, PREFIX_CACHE_HITS, ADMISSION_REJECTIONS)

#: Histograms we diff across phase boundaries to get this run's distributions.
DIFFED_HISTOGRAMS = (TTFT, E2E, ITL, TPOT, QUEUE_TIME, PREFILL_TIME, DECODE_TIME,
                     REQ_PROMPT_TOKENS, REQ_GENERATION_TOKENS)

#: Renamed or removed upstream. Seeing one means the docs or the server are stale.
DEPRECATED: dict[str, str] = {
    P + "gpu_cache_usage_perc": KV_CACHE_USAGE,
    P + "time_per_output_token_seconds": ITL,
    P + "time_in_queue_requests": QUEUE_TIME,
    P + "num_requests_swapped": "(removed: swap preemption is unused in V1)",
    P + "cpu_cache_usage_perc": "(removed: swap preemption is unused in V1)",
    P + "avg_prompt_throughput_toks_per_s": f"(removed: derive a rate from {PROMPT_TOKENS})",
    P + "avg_generation_throughput_toks_per_s": f"(removed: derive a rate from {GENERATION_TOKENS})",
    P + "tokens_total": "(never implemented)",
}


class MetricContractError(RuntimeError):
    """The endpoint does not expose what this stack needs, or exposes dead names."""


@dataclass
class ContractReport:
    present: set[str]
    missing_required: list[str]
    deprecated_seen: list[str]
    optional_absent: list[str]

    @property
    def ok(self) -> bool:
        return not self.missing_required and not self.deprecated_seen

    def describe(self) -> str:
        lines = []
        if self.missing_required:
            lines.append("missing required metrics: " + ", ".join(sorted(self.missing_required)))
        for name in sorted(self.deprecated_seen):
            lines.append(f"deprecated metric {name!r} is being served; use {DEPRECATED[name]}")
        if self.optional_absent:
            lines.append("optional metrics absent (collection continues): "
                         + ", ".join(sorted(self.optional_absent)))
        return "\n".join(lines) or "metric contract satisfied"


def check(base_names: set[str]) -> ContractReport:
    """Validate the set of metric *family* names seen on one scrape."""
    required = set(REQUIRED_GAUGES) | set(REQUIRED_COUNTERS) | set(REQUIRED_HISTOGRAMS)
    optional = set(OPTIONAL_HISTOGRAMS) | set(OPTIONAL_COUNTERS) | {CACHE_CONFIG_INFO}
    return ContractReport(
        present=base_names,
        missing_required=sorted(required - base_names),
        deprecated_seen=sorted(set(DEPRECATED) & base_names),
        optional_absent=sorted(optional - base_names),
    )


def assert_contract(base_names: set[str]) -> ContractReport:
    report = check(base_names)
    if not report.ok:
        raise MetricContractError(report.describe())
    return report
