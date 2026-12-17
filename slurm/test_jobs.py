"""Run slurm/run.sbatch here with a fake apptainer; the real containers need a GPU node."""
import json
import os
import signal
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).parent.parent
ARCH = {"aarch64": "arm64", "x86_64": "amd64"}.get(os.uname().machine, os.uname().machine)
# every container is one that never gets ready and ignores TERM, like a starting vLLM (job 161832)
APPTAINER = """#!/bin/bash
trap '' TERM
echo $$ >> "$WORK/pids"
while :; do /bin/sleep 0.2; done
"""


def wait_until(condition, timeout=20):
    end = time.time() + timeout
    while not condition():
        assert time.time() < end, "timed out"
        time.sleep(0.02)


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def test_deadline_writes_manifest_and_stops_everything(tmp_path):
    root, bin_dir, scratch = tmp_path / "void", tmp_path / "bin", tmp_path / "scratch"
    for f in [f"images/{ARCH}/vllm-v0.26.0.sif", f"images/{ARCH}/node22.sif", f"images/{ARCH}/python3.12.sif",
              "models/Qwen3-4B/REVISION", f"pydeps/{ARCH}/httpx2",
              "agents/pi-1.4.0/node_modules/@earendil-works/pi-coding-agent/package.json"]:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text('"version": "1.4.0"\n' if f.endswith(".json") else "abc\n")
    bin_dir.mkdir()
    scratch.mkdir()
    # the script's sleeps are shortened, so the 30 s stop limit passes quickly
    for name, text in {"apptainer": APPTAINER, "sleep": "#!/bin/bash\nexec /bin/sleep 0.05\n"}.items():
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    env = os.environ | {"PATH": f"{bin_dir}:{os.environ['PATH']}", "WORK": str(tmp_path), "TMPDIR": str(scratch),
                        "SLURM_SUBMIT_DIR": str(REPO), "SLURM_JOB_ID": "42"}
    pids = tmp_path / "pids"

    job = subprocess.Popen(["bash", str(REPO / "slurm/run.sbatch"), "agent", "hello-edit"], env=env)
    try:
        wait_until(lambda: pids.exists() and len(pids.read_text().split()) == 1)  # the engine, never ready
        job.send_signal(signal.SIGUSR1)
        wait_until(lambda: len(list(root.glob("results/*/manifest.json"))) == 1)
        manifest = next(root.glob("results/*/manifest.json"))
        wait_until(lambda: manifest.read_text().endswith("}\n"))
        job.send_signal(signal.SIGUSR1)  # a second signal must not break the cleanup
        job.wait(timeout=20)
        m = json.loads(manifest.read_text())
        assert (m["status"], m["agent"], m["engine"], m["task"], m["job"]) == ("timeout", "pi", "vllm", "hello-edit", "42")
        assert manifest.parent.name.rsplit("_", 1)[0].endswith("_42_pi_vllm_Qwen3-4B_hello-edit")
        assert list(scratch.iterdir()) == []
        assert not any(alive(int(p)) for p in pids.read_text().split())
    finally:
        job.kill()
        for p in pids.read_text().split() if pids.exists() else []:
            if alive(int(p)):
                os.kill(int(p), signal.SIGKILL)
