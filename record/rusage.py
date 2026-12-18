"""Run a command, pass on stop signals, then write its CPU use, with all its descendants, as JSON.

    python3 rusage.py <out.json> <command...>          # host python, standard library only

user_s, sys_s   CPU time of the command and of every process below it that was waited for
                (an agent's tool calls: compilers, tests, shells)
max_rss_kb      peak memory of the largest single process
nivcsw          involuntary context switches: the kernel took the CPU away for another runnable
                task, the sign of CPU contention between agents
nvcsw           voluntary context switches (waiting for I/O, the model, a child)
wall_s, exit_code
"""
import ctypes
import json
import os
import signal
import subprocess
import sys
import time


def die_with_parent():
    """Killed by the job's last-resort SIGKILL, this wrapper must not leave the command running."""
    try:
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    except OSError:
        pass  # not Linux (tests on macOS)


def main():
    out, cmd = sys.argv[1], sys.argv[2:]
    t0 = time.time()
    proc = subprocess.Popen(cmd, preexec_fn=die_with_parent)
    # not SIGINT: Ctrl-C reaches the whole foreground group, the command gets it directly
    for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGUSR1):
        signal.signal(s, lambda n, _: proc.send_signal(n))
    _, status, ru = os.wait4(proc.pid, 0)  # retried after a handled signal (PEP 475)
    rc = os.waitstatus_to_exitcode(status)
    with open(out, "w") as f:
        json.dump({"user_s": ru.ru_utime, "sys_s": ru.ru_stime,
                   "max_rss_kb": ru.ru_maxrss if sys.platform == "linux" else ru.ru_maxrss // 1024,
                   "nivcsw": ru.ru_nivcsw, "nvcsw": ru.ru_nvcsw, "wall_s": time.time() - t0,
                   "exit_code": rc}, f)
    sys.exit(rc if rc >= 0 else 128 - rc)


if __name__ == "__main__":
    main()
