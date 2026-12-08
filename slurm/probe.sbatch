#!/bin/bash -l
#SBATCH --job-name=void-probe
#SBATCH --time=00:10:00
#SBATCH --nodes=1
#SBATCH -w gracehop1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --signal=B:USR1@420
#SBATCH --output=void-probe-%j.out
#SBATCH --export=NONE
unset SLURM_EXPORT_ENV
# Step 0 probe: what Apptainer allows on a compute node. No network access; writes only to $TMPDIR.
# Targets TinyGPU / Testcluster (Ubuntu). Pull the base image beforehand on an AlmaLinux frontend (e.g. Woody;
# Ubuntu systems cannot build), via the RRZE mirror, with the Ubuntu version from /etc/os-release on the target:
#   export APPTAINER_CACHEDIR=$WORK/void/apptainer-cache; mkdir -p $WORK/void/images
#   apptainer pull --arch arm64 $WORK/void/images/base.sif docker://dockerhub-mirror.rrze.uni-erlangen.de/library/ubuntu:22.04
# gracehop1 is Grace Hopper (aarch64): every image must be arm64, an amd64 image fails with "exec format error".
# This probe does not need the GPU (Step 1 will likely need --nv: auto-binding is documented only for Alex/Helma/TinyGPU).
# Other path: sbatch --export=NONE,BASE_SIF=/path/to.sif slurm/probe.sbatch

section() { printf '\n===== %s =====\n' "$*"; }
got_signal=0
trap 'got_signal=1; echo "USR1 received at $(date +%T)"' USR1

section "node"
hostname; date; nproc
grep -E '^(ID|VERSION_ID|PRETTY_NAME)=' /etc/os-release
echo "SLURM_JOB_END_TIME=${SLURM_JOB_END_TIME:-unset}"
squeue -h -j "$SLURM_JOB_ID" -o 'end=%e timelimit=%l'

section "apptainer"
command -v apptainer >/dev/null || module load apptainer 2>/dev/null
command -v apptainer || { echo "FATAL: no apptainer"; exit 1; }
apptainer --version
sif=${BASE_SIF:-$WORK/void/images/base.sif}
[ -f "$sif" ] || { echo "FATAL: no image at $sif, pull it on the login node first"; exit 1; }
echo "image: $sif"; sha256sum "$sif"

scratch=$(mktemp -d -p "${TMPDIR:-/tmp}" void-probe.XXXX); mkdir -p "$scratch/sandbox"; echo hello > "$scratch/sandbox/hello.txt"  # TMPDIR not documented on the Testcluster
A=(apptainer exec --containall --cleanenv --no-home --bind "$scratch/sandbox:/sandbox" --pwd /sandbox)
echo "--- image OS (should match the node):"; "${A[@]}" "$sif" grep -E '^(ID|VERSION_ID)=' /etc/os-release

section "1. mounts with --containall + one bind"
"${A[@]}" "$sif" cat /proc/mounts
echo "--- sandbox:"; "${A[@]}" "$sif" sh -c 'ls -l /sandbox && echo written > /sandbox/w.txt' && cat "$scratch/sandbox/w.txt"
for p in "$HOME" "$WORK" "${TMPDIR:-/tmp/void-none}"; do
  "${A[@]}" "$sif" test -e "$p" && echo "VISIBLE inside: $p" || echo "hidden inside: $p"
done
echo "--- env inside:"; "${A[@]}" "$sif" env | sort

section "2. network interfaces (no connections made)"
echo "--- default:"; "${A[@]}" "$sif" ls /sys/class/net
echo "--- --net --network none:"; "${A[@]}" --net --network none "$sif" ls /sys/class/net \
  && echo "NETWORK NONE: allowed" || echo "NETWORK NONE: refused (exit $?)"

section "3. module load inside (option A)"
echo "MODULESHOME=$MODULESHOME"; echo "LMOD_CMD=$LMOD_CMD"; echo "MODULEPATH=$MODULEPATH"
# bind exactly the module dirs read-only, never whole top-level dirs like /usr
binds=(); for d in "$MODULESHOME" ${MODULEPATH//:/ }; do [ -d "$d" ] && binds+=(--bind "$d:$d:ro"); done
echo "binds: ${binds[*]}"
"${A[@]}" "${binds[@]}" --env "MODULEPATH=$MODULEPATH,LMOD_CMD=$LMOD_CMD,MODULESHOME=$MODULESHOME" "$sif" bash -c '
  source "$MODULESHOME/init/bash" && module avail 2>&1 | head -20 && module load gcc && gcc --version | head -1 \
  && printf "int main(){return 0;}\n" > /tmp/t.c && gcc /tmp/t.c -o /tmp/t && /tmp/t && echo "COMPILE+RUN OK"' \
  || echo "MODULE LOAD FAILED (exit $?)"

section "4. ghost processes"
ghosts() { pgrep -u "$USER" -af "sleep 999[0-9]" || echo "none"; }
echo "--- a) container exits normally, children were backgrounded:"
"${A[@]}" "$sif" bash -c 'sleep 9991 & nohup sleep 9992 >/dev/null 2>&1 & setsid sleep 9993 & echo started; sleep 1'
sleep 2; echo "left over:"; ghosts
echo "--- b) container killed (TERM) while running:"
"${A[@]}" "$sif" bash -c 'sleep 9994 & setsid sleep 9995 & exec sleep 300' & cpid=$!
sleep 3; kill -TERM $cpid; wait $cpid; sleep 2; echo "left over:"; ghosts
echo "--- c) comparison without --containall (no PID namespace):"
apptainer exec --cleanenv --no-home "$sif" bash -c 'setsid sleep 9996 & echo started'; sleep 2; echo "left over:"; ghosts
pkill -u "$USER" -f "sleep 999[0-9]"  # clean up our own test sleeps

section "5. deadline signal (--signal=B:USR1@420, arrives ~3 min into the job)"
for _ in $(seq 60); do [ $got_signal = 1 ] && break; sleep 5 & wait $!; done
[ $got_signal = 1 ] && echo "SIGNAL: received" || echo "SIGNAL: not received within 5 min"

section "done"
date; rm -rf "$scratch"
