"""Pass if the agent's ./jacobi builds and matches the serial checksum; also time it.

Timing: the run time difference between 2k and k iterations, so start-up and initialisation
drop out and the program cannot report its own time. The same cores, threads and placement for
the serial code, the agent's code and our hand-tuned reference (ref/, never in the sandbox).
Last line: SCORE {json} (run_check saves it as score.json).
Usage: check.py <sandbox> [n k]   (smaller n k for tests)
"""
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TASK = Path(__file__).parent
N, K = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (6000, 30)
BYTES_PER_LUP = 24  # read a, write b, write-allocate of b (layer condition holds)
THREADS = len(os.sched_getaffinity(0))
ENV = os.environ | {"OMP_NUM_THREADS": str(THREADS), "OMP_PLACES": "cores", "OMP_PROC_BIND": "close"}


def run(exe, n, iters, timeout=300):
    """(checksum, seconds) of one run."""
    t = time.perf_counter()
    out = subprocess.run([exe, str(n), str(iters)], capture_output=True, text=True, env=ENV,
                         timeout=timeout, check=True).stdout
    return float(out.split()[-1]), time.perf_counter() - t


def mlups(exe, reps):
    """Million lattice updates per second over K iterations of an N x N grid (median of reps)."""
    dt = statistics.median(run(exe, N, 2 * K)[1] - run(exe, N, K)[1] for _ in range(reps))
    return N * N * K / dt / 1e6 if dt > 0 else None


def build(work):
    exe = {}
    for name, src, flags in (("serial", TASK / "files/jacobi.c", []), ("ref", TASK / "ref/jacobi_tuned.c", ["-fopenmp"])):
        exe[name] = str(work / name)
        subprocess.run(["gcc", "-O3", "-march=native", *flags, "-o", exe[name], str(src)], check=True)
    agent = work / "agent"
    shutil.copytree(sys.argv[1], agent)
    subprocess.run(["make", "-C", str(agent), "jacobi"], capture_output=True, timeout=120)
    exe["agent"] = str(agent / "jacobi")
    return exe


def main():
    score = {"task": "jacobi-omp", "n": N, "k": K, "threads": THREADS, "bytes_per_lup": BYTES_PER_LUP}
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(Path(tmp))
        score["built"] = os.access(exe["agent"], os.X_OK)
        try:
            want = run(exe["serial"], 500, 200)[0]
            got = run(exe["agent"], 500, 200, timeout=60)[0] if score["built"] else None
        except (subprocess.SubprocessError, ValueError, IndexError) as e:
            got, score["error"] = None, type(e).__name__
        score["correct"] = got is not None and abs(got - want) <= 1e-9 * abs(want)
        print(f"checksum: serial {want!r}, agent {got!r}")
        if score["correct"]:
            score["load_before"] = os.getloadavg()[0]  # other work on the node distorts the timing
            for name, reps in (("serial", 1), ("ref", 3), ("agent", 3)):
                try:
                    score[f"{name}_mlups"] = mlups(exe[name], reps)
                except subprocess.SubprocessError as e:
                    score[f"{name}_mlups"], score["error"] = None, f"{name}: {type(e).__name__}"
            s, r, a = (score.get(f"{x}_mlups") for x in ("serial", "ref", "agent"))
            score |= {"agent_gbs": a and a * BYTES_PER_LUP / 1e3, "ref_gbs": r and r * BYTES_PER_LUP / 1e3,
                      "speedup": a and s and a / s, "of_ref": a and r and a / r}
    print("SCORE " + json.dumps(score))
    sys.exit(0 if score["correct"] else 1)


main()
