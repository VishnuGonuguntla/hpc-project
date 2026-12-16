#!/bin/bash
# Run ONCE on the login node (it needs internet), from the repository root:
#     STORE=/path/to/your/scratch/hpc-agents bash cluster/setup.sh
# Needs about 50 GB in $STORE. Safe to run again: finished parts are skipped.
set -euo pipefail

STORE="${STORE:?Set STORE to a folder on scratch or work storage, not your small home}"
VLLM_IMAGE="docker://vllm/vllm-openai:v0.35.0"     # fixed version = repeatable results
mkdir -p "$STORE/hf" "$STORE/apptainer-cache" "$STORE/tmp"
export APPTAINER_CACHEDIR="$STORE/apptainer-cache" APPTAINER_TMPDIR="$STORE/tmp"

echo "1/3 Inference server container (about 10 GB, slow)"
[ -f "$STORE/vllm.sif" ] || apptainer pull "$STORE/vllm.sif" "$VLLM_IMAGE"

echo "2/3 Sandbox container for the agent"
[ -f "$STORE/agent.sif" ] || apptainer build "$STORE/agent.sif" cluster/agent.def

echo "3/3 Model weights from Hugging Face"
grep -v '^#' cluster/models.txt | while read -r model _; do
    [ -n "$model" ] || continue
    apptainer exec --bind "$STORE" --env "HF_HOME=$STORE/hf,PYTHONNOUSERSITE=1" \
        "$STORE/vllm.sif" hf download "$model" < /dev/null
done
echo "Done. Next: STORE=$STORE sbatch cluster/run_agents.sbatch"
