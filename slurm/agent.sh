#!/bin/bash
# The agent against the engine of a running `run.sbatch serve` job, from the repo root:
#   srun --jobid=<jobid> --overlap bash slurm/agent.sh hello-edit          # one task, then its check
#   srun --jobid=<jobid> --overlap --pty bash slurm/agent.sh --chat [task]  # the agent's chat UI
# Own proxy and results folder per call, so several can run at once; manifest.json names the serve run.
# --chat: the sandbox starts empty or with tasks/<task>/files; the task's check runs after the chat.
source "$(dirname "$0")/lib.sh" || exit 1
mode=agent
[ "${1:-}" = --chat ] && { mode=chat; shift; }
task=${1:-}
[ -n "$task" ] || [ "$mode" = chat ] || { echo "usage: agent.sh <task> | agent.sh --chat [task]"; exit 2; }
ep=$endpoints/${SLURM_JOB_ID:-none}.env
[ -r "$ep" ] || { echo "no $ep: run inside a serve job (srun --jobid=<id> --overlap ...)"; exit 1; }
source "$ep"  # engine_port, upstream_key, serve_run
if [ "$mode" = chat ]; then
  [ -z "$task" ] || [ -d "$repo/tasks/$task" ] || { echo "no tasks/$task"; exit 1; }
  require
else
  require "$repo/tasks/$task/prompt.md" "$repo/tasks/$task/check.py"
fi

begin "$mode" "${task:-chat}"
solve "${task:-chat}"
