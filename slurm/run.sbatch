#!/bin/bash -l
#SBATCH --job-name=void
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=8
#SBATCH --signal=B:USR1@300
#SBATCH --output=slurm/void-%j.out
#SBATCH --export=NONE
unset SLURM_EXPORT_ENV
# One GPU job: inference engine (config.env), then
#   agent <task>   proxy + agent on tasks/<task>, its check.py decides "passed" (default: agent hello-edit)
#   smoke          proxy + checks, no agent
#   serve          engine only, until the deadline; run agents in it with slurm/agent.sh
# From the repo root, after slurm/setup.sh:
#   sbatch -p a100 --gres=gpu:a100:1 slurm/run.sbatch agent hello-edit   # TinyGPU
#   sbatch -w blackultra1 slurm/run.sbatch smoke                         # Testcluster
# Results in $WORK/void/results/<run_id>/; manifest.json: status ok | failed | timeout (deadline)
# | stopped (Ctrl-C, scancel).

source "$SLURM_SUBMIT_DIR/slurm/lib.sh" || exit 1
mode=${1:-agent}
case $mode in
  agent) task=${2:-hello-edit}; require "$repo/tasks/$task/prompt.md" "$repo/tasks/$task/check.py" ;;
  smoke|serve) task=$mode; require ;;
  *) echo "usage: run.sbatch agent <task> | smoke | serve"; exit 2 ;;
esac

begin "$mode" "$task"
start_engine
wait_for "$ENGINE" "$engine_pid" engine_up

case $mode in
  agent) solve "$task" ;;
  smoke) start_proxy
         wait_for proxy "$proxy_pid" proxy_up
         probe_internet
         smoke_checks
         [ "$fails" = 0 ] && status=ok ;;
  serve) write_endpoint
         echo "serving; run agents with: srun --jobid=$SLURM_JOB_ID --overlap bash slurm/agent.sh <task>"
         wait "$engine_pid" ;;  # until the deadline, Ctrl-C or scancel, or the engine dies (failed)
esac
