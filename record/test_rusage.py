import json
import signal
import subprocess
import sys
import time
from pathlib import Path

RUSAGE = Path(__file__).parent / "rusage.py"
BUSY = "import time; t = time.time()\nwhile time.time() - t < 0.5: pass"


def test_counts_cpu_of_grandchildren_and_keeps_the_exit_code(tmp_path):
    out = tmp_path / "cpu.json"
    # the busy loop runs in a grandchild, like a compiler started by the agent's shell
    rc = subprocess.run([sys.executable, str(RUSAGE), str(out), "sh", "-c",
                         f'{sys.executable} -c "{BUSY}"; exit 3']).returncode
    cpu = json.loads(out.read_text())
    assert rc == 3 and cpu["exit_code"] == 3
    assert cpu["user_s"] + cpu["sys_s"] >= 0.4 and cpu["wall_s"] >= 0.5 and cpu["max_rss_kb"] > 0


def test_passes_term_on_and_reports_the_signal(tmp_path):
    out = tmp_path / "cpu.json"
    p = subprocess.Popen([sys.executable, str(RUSAGE), str(out), "sleep", "30"])
    time.sleep(0.5)
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=10) == 128 + signal.SIGTERM
    assert json.loads(out.read_text())["exit_code"] == -signal.SIGTERM
