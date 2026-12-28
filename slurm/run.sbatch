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
#   agent [-c N] [-r R] <task>...   several tasks on one engine start: each task R times, N agents at
#                  once; one results folder per agent run (slurm/agent.sh), linked by serve_run
#   smoke          proxy + checks, no agent
#   serve          engine only, until the deadline; run agents in it with slurm/agent.sh
# From the repo root, after setup.sh cluster:
#   sbatch -p a100 --gres=gpu:a100:1 slurm/run.sbatch agent hello-edit   # TinyGPU
#   sbatch -w blackultra1 slurm/run.sbatch smoke                         # Testcluster
# Results in $WORK/void/results/<run_id>/; manifest.json: status ok | failed | timeout (deadline)
# | stopped (Ctrl-C, scancel).

source "$SLURM_SUBMIT_DIR/slurm/lib.sh" || exit 1
mode=${1:-agent}
usage() { echo "usage: run.sbatch agent [-c N] [-r R] <task>... | smoke | serve"; exit 2; }
case $mode in
  agent) shift; conc=1 reps=1
         while getopts c:r: o; do case $o in c) conc=$OPTARG ;; r) reps=$OPTARG ;; *) usage ;; esac; done
         shift $((OPTIND - 1))
         tasks=("${@:-hello-edit}") task=${tasks[0]}
         [[ $conc =~ ^[1-9][0-9]*$ && $reps =~ ^[1-9][0-9]*$ ]] || usage
         for t in "${tasks[@]}"; do require "$repo/tasks/$t/prompt.md" "$repo/tasks/$t/check.py"; done
         if [ ${#tasks[@]} -gt 1 ] || [ "$conc" -gt 1 ] || [ "$reps" -gt 1 ]; then
           mode=batch task=batch batch="-c $conc -r $reps ${tasks[*]}"
         fi ;;
  smoke|serve) task=$mode; require ;;
  *) usage ;;
esac

begin "$mode" "$task"
start_engine
wait_for "$ENGINE" "$engine_pid" engine_up
[ "$mode" = smoke ] || { start_perf; start_hwperf; }

case $mode in
  agent) solve "$task" ;;
  batch) run_batch "$conc" "$reps" "${tasks[@]}" ;;
  smoke) start_proxy
         wait_for proxy "$proxy_pid" proxy_up
         probe_internet
         smoke_checks
         [ "$fails" = 0 ] && status=ok ;;
  serve) write_endpoint
         echo "serving; run agents with: srun --jobid=$SLURM_JOB_ID --overlap bash slurm/agent.sh <task>"
         wait "$engine_pid" ;;  # until the deadline, Ctrl-C or scancel, or the engine dies (failed)
esac
