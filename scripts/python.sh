#!/bin/bash
# Python with everything this repo needs, in the container of `bash setup.sh laptop`.
# Runs in the repo root, with the GPU if there is one:
#   bash scripts/python.sh -m perf.cli list                 # perf: doctor, run, sweep, analyze, validate, list
#   bash scripts/python.sh record/analyze.py results/       # tables from a copy of the cluster's results
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
source "$repo/scripts/env.sh"
load_paths
[ -f "$python_sif" ] && [ -d "$pydeps" ] || { echo "no $python_sif or $pydeps: run bash setup.sh laptop" >&2; exit 1; }
nv=()
if nvidia-smi -L >/dev/null 2>&1; then nv=(--nv); fi
set_harness ${nv[@]+"${nv[@]}"}
exec "${harness[@]}" "$@"
