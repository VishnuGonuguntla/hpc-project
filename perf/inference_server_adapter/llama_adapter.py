from types import MemberDescriptorType

import httpx
import asyncio
import time

from perf.inference_server_adapter.inference_server_adapter import (
    InferenceServerAdapter,
    MetricsSnapshot,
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

    async def snapshot(self) -> MetricsSnapshot:
        async with httpx.AsyncClient(base_url=self.base_url, timeout=10.0) as client:
            t_send = time.time()
            response = await client.get("/metrics")
            t_recv = time.time()
        # 404/501 here usually means llama-server was started without --metrics
        response.raise_for_status()
        return self._snapshot_from_text(response.text, t_unix=(t_send + t_recv) / 2, rtt_s=t_recv - t_send)

async def main():
    llama = LlamaAdapter(base_url="http://127.0.0.1:8000")
    snapshot = await llama.snapshot()
    print(snapshot)


if __name__ == '__main__':
    asyncio.run(main())
