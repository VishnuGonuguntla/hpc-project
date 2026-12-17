import asyncio
from types import MemberDescriptorType

from perf.inference_server_adapter.inference_server_adapter import (
    InferenceServerAdapter,
    MetricsSnapshot,
    ServerInfo,
)

class LlamaAdapter(InferenceServerAdapter):
    # llama-server serves each of these under its field name, prefixed with
    # "llamacpp:" (requires starting the server with --metrics)
    PREFIX = "llamacpp:"

    # Listed explicitly: a field added to MetricsSnapshot later is NOT supported
    # by llama.cpp until it is added here.
    SUPPORTED = (
        MetricsSnapshot.prompt_tokens_total,
        MetricsSnapshot.prompt_tokens_cached_total,
        MetricsSnapshot.prompt_seconds_total,
        MetricsSnapshot.tokens_predicted_total,
        MetricsSnapshot.tokens_predicted_seconds_total,
        MetricsSnapshot.n_decode_total,
        MetricsSnapshot.n_tokens_max,
        MetricsSnapshot.spec_decode_num_draft_tokens_total,
        MetricsSnapshot.spec_decode_num_accepted_tokens_total,
        MetricsSnapshot.spec_decode_num_drafts_total,
        MetricsSnapshot.prompt_tokens_seconds,
        MetricsSnapshot.predicted_tokens_seconds,
        MetricsSnapshot.requests_processing,
        MetricsSnapshot.requests_deferred,
        MetricsSnapshot.n_busy_slots_per_decode,
    )

    def _metrics(self) -> dict[MemberDescriptorType, str]:
        return {field: self.PREFIX + field.__name__ for field in self.SUPPORTED}

    def _server_info(self) -> dict[MemberDescriptorType, tuple]:
        settings = ("/props", "default_generation_settings")
        params = (*settings, "params")
        meta = ("/v1/models", "data", 0, "meta")
        return {
            ServerInfo.context_len:         (*settings, "n_ctx"),    # per slot
            ServerInfo.max_concurrency:     ("/props", "total_slots"),
            ServerInfo.model:               ("/props", "model_alias"),
            ServerInfo.version:             ("/props", "build_info"),
            ServerInfo.quantization:        ("/props", "model_ftype"),
            ServerInfo.model_size_bytes:    (*meta, "size"),
            ServerInfo.n_params:            (*meta, "n_params"),
            ServerInfo.default_temperature: (*params, "temperature"),
            ServerInfo.default_top_k:       (*params, "top_k"),
            ServerInfo.default_top_p:       (*params, "top_p"),
            ServerInfo.default_max_tokens:  (*params, "max_tokens"),
            # one key with a dot in its name, not a nested path
            ServerInfo.speculative_types:   (*params, "speculative.types"),
        }

async def main():
    llama = LlamaAdapter(base_url="http://127.0.0.1:8000")
    snapshot = await llama.snapshot()
    info = await llama.server_info()
    print(snapshot)
    print(info)

if __name__ == '__main__':
    asyncio.run(main())
