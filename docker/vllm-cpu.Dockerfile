# Real vLLM on CPU, for Stage 2.
#
# This image exists to confirm the things a mock cannot: the exact metric names
# vLLM serves, its histogram bucket edges, and the key names in
# `vllm bench serve --save-result`. Capture those as fixtures, then regenerate
# the mock's /metrics from them -- otherwise the mock only ever confirms the
# parser we wrote to match it.
#
# Pin the tag: the whole point is a reproducible metric-name snapshot.
ARG VLLM_VERSION=v0.11.0
FROM public.ecr.aws/q9t5s3a7/vllm-cpu-release-repo:${VLLM_VERSION}

ENV VLLM_TARGET_DEVICE=cpu \
    VLLM_CPU_KVCACHE_SPACE=4 \
    HF_HUB_DISABLE_TELEMETRY=1

EXPOSE 8000
# A tiny model: we are measuring the metrics pipeline, not the model.
ENV MODEL=Qwen/Qwen2.5-0.5B-Instruct
ENTRYPOINT ["/bin/sh", "-c", "\
  vllm serve \"$MODEL\" \
    --host 0.0.0.0 --port 8000 \
    --dtype bfloat16 \
    --max-model-len 2048 \
    --max-num-seqs 16 \
    --enable-prefix-caching \
    \"$@\"", "--"]
