#!/bin/bash
# The agent on one task, against the engine of a running `run.sbatch serve` job, from the repo root:
#   srun --jobid=<jobid> --overlap bash slurm/agent.sh hello-edit
# Own proxy and results folder per call, so several can run at once; manifest.json names the serve run.
source "$(dirname "$0")/lib.sh" || exit 1
task=${1:?usage: agent.sh <task>}
ep=$endpoints/${SLURM_JOB_ID:-none}.env
[ -r "$ep" ] || { echo "no $ep: run inside a serve job (srun --jobid=<id> --overlap ...)"; exit 1; }
source "$ep"  # engine_port, upstream_key, serve_run
require "$repo/tasks/$task/prompt.md" "$repo/tasks/$task/check.py"

begin agent "$task"
solve "$task"
