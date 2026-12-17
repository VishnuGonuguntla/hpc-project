"""
interface for accessing data of running inference server like vllm or llama.cpp
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx

from perf.collectors.promtext import parse


class InferenceServerAdapter(ABC):
    METRICS_PATH = "/metrics"     # where the server serves Prometheus text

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

    async def snapshot(self) -> MetricsSnapshot:
        """Query the server once and return its current metrics.

        Fields not in available_metrics() are None. Override only if a server
        does not serve Prometheus text at METRICS_PATH.
        """
        async with httpx.AsyncClient(base_url=self.base_url, timeout=10.0) as client:
            t_send = time.time()
            response = await client.get(self.METRICS_PATH)
            t_recv = time.time()
        # 404/501 here usually means the metrics endpoint is disabled,
        # e.g. llama-server started without --metrics
        response.raise_for_status()
        return self._snapshot_from_text(response.text, t_unix=(t_send + t_recv) / 2,
                                        rtt_s=t_recv - t_send)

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

    @abstractmethod
    def _server_info(self) -> dict:
        """
        ServerInfo field -> (endpoint, key, key, ...): where the value is in the
        server's JSON, e.g. ("/props", "default_generation_settings", "n_ctx").
        Only what the server offers.
        """
        pass

    def available_server_info(self) -> frozenset:
        return frozenset(self._server_info())

    async def server_info(self) -> ServerInfo:
        """Query the server's info endpoints once and return its static configuration.

        Each endpoint is requested only once, however many fields it provides.
        Fields not in available_server_info() are None.
        """
        endpoints = {path[0] for path in self._server_info().values()}
        responses = {}
        async with httpx.AsyncClient(base_url=self.base_url, timeout=10.0) as client:
            for endpoint in endpoints:
                response = await client.get(endpoint)
                response.raise_for_status()
                responses[endpoint] = response.json()
        return self._server_info_from_json(responses)

    def _server_info_from_json(self, responses: dict) -> ServerInfo:
        """Build a ServerInfo from the endpoints' JSON responses ({endpoint: json}).

        No network: testable with saved responses. A field the adapter declares
        but the response does not contain raises KeyError, so a changed server
        version fails at startup instead of silently producing None.
        """
        values = {}
        for field, (endpoint, *keys) in self._server_info().items():
            value = responses[endpoint]
            for key in keys:
                try:
                    value = value[key]
                except (KeyError, IndexError, TypeError):
                    raise KeyError(f"{field.__name__}: {endpoint} has no "
                                   f"{'.'.join(map(str, keys))}") from None
            # JSON lists -> tuples: ServerInfo is frozen and should stay hashable
            values[field.__name__] = tuple(value) if isinstance(value, list) else value
        return ServerInfo(**values)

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

@dataclass(frozen=True, slots=True)
class ServerInfo:
    context_len : int | None = None # max toekens (prompt + output) per request/slot, not total
    max_concurrency : int | None = None # requesets processed at once; llama: number of slots
    model : str | None = None

    version: str | None = None # server build, llama: "b13267-fe1563f36"
    quantization : str | None = None # server-specific format, llama: "Q4_K - Medium"
    model_size_bytes : int | None = None # size of the weights
    n_params : int | None = None

    # server defaults, used only if a request does not set them
    default_temperature: float | None = None
    default_top_k : int | None = None
    default_top_p : float | None = None
    default_max_tokens : int | None = None # llama: -1 = unlimited

    speculative_types: tuple[str, ...] | None = None
