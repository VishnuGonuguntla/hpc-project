"""
interface for accessing data of running inference server like vllm or llama.cpp
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from perf.collectors.promtext import parse


class InferenceServerAdapter(ABC):
    def __init__(self, base_url: str):
        super().__init__()
        self.base_url = base_url.rstrip("/")     # e.g. "http://127.0.0.1:8000"

    @abstractmethod
    def _metrics(self) -> dict:
        """
        field -> name on /metrics, only what the server offers
        """
        pass

    def available_metrics(self) -> frozenset:
        return frozenset(self._metrics())

    @abstractmethod
    async def snapshot(self) -> MetricsSnapshot:
        """Query the server once and return its current metrics.

        Fields not in available_metrics() are None.
        """

    def _snapshot_from_text(self, text: str, t_unix: float, rtt_s: float) -> MetricsSnapshot:
        """Build a MetricsSnapshot from Prometheus text, using _metrics() as mapping.

        No network: usable by every adapter whose server serves Prometheus text,
        and testable with a saved /metrics response. A supported metric that is
        missing from the text stays None.
        """
        served = {}
        for sample in parse(text):
            # counters with labels appear once per label set -> sum them
            served[sample.name] = served.get(sample.name, 0.0) + sample.value
        values = {field.__name__: served.get(server_name)
                  for field, server_name in self._metrics().items()}
        return MetricsSnapshot(t_unix=t_unix, rtt_s=rtt_s, **values)

@dataclass(frozen=True, slots=True)
class MetricsSnapshot:
    t_unix : float # when the server produces the values (midpoint of the request), seconds since epoch
    rtt_s : float # duration of the request

    prompt_tokens_total : float | None = None # number of processed tokens, does not include cached tokens
    prompt_tokens_cached_total : float | None = None # number of cached tokens
    prompt_seconds_total : float | None = None # total time spend processing prompts
    tokens_predicted_total : float | None = None # Number of generation tokens processed
    tokens_predicted_seconds_total : float | None = None # total time spend generating tokens
    n_decode_total : float | None = None # total number of llama_decode() calls, excluding speculative decoding and multimodal decoding
    n_tokens_max : float | None = None # largest observerd sequence length (prompt + generation) since sever start
    spec_decode_num_draft_tokens_total : float | None = None # speculative: total draft tokens generated
    spec_decode_num_accepted_tokens_total : float | None = None # total draft tokens accepted by the target model
    spec_decode_num_drafts_total : float | None = None # speculative: total speculative decoding verification steps
    prompt_tokens_seconds : float | None = None # average prompt throughput in tokens/s since last call to snapshot()
    predicted_tokens_seconds : float | None = None # average generation throughput in tokens/s since last call to snapshot()
    requests_processing : float | None = None # number of requests processing
    requests_deferred : float | None = None # number of requests deferred (waiting requests)
    n_busy_slots_per_decode : float | None = None # average number of busy slots per llama_decode() call since server start
