"""Run slurm/run.sbatch here with a fake apptainer; the real containers need a GPU node."""
import json
import os
import signal
import subprocess
import sys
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
              "models/Qwen3-4B/REVISION", f"pydeps/{ARCH}/httpx2", f"pydeps/{ARCH}/pyarrow",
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
                        "SLURM_SUBMIT_DIR": str(REPO), "SLURM_JOB_ID": "42",
                        "MODEL": "Qwen/Qwen3-4B"}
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


def fake_job_env(tmp_path, job_id, tool_s=0.3):
    """$WORK with setup files, and PATH with the fake apptainer (fake engine and Pi, real proxy and checks)."""
    root = tmp_path / "void"
    for f in [f"images/{ARCH}/vllm-v0.26.0.sif", f"images/{ARCH}/node22.sif", f"images/{ARCH}/python3.12.sif",
              "models/Qwen3-4B/REVISION", f"pydeps/{ARCH}/httpx2", f"pydeps/{ARCH}/pyarrow",
              "agents/pi-1.4.0/node_modules/@earendil-works/pi-coding-agent/package.json"]:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text("abc\n")
    (tmp_path / "scratch").mkdir()
    return root, os.environ | {"PATH": f"{REPO / 'slurm/fake'}:{os.environ['PATH']}", "WORK": str(tmp_path),
                               "TMPDIR": str(tmp_path / "scratch"), "FAKE_PY": sys.executable,
                               "FAKE_TOOL_S": str(tool_s), "PERF_GPU": "synthetic", "SLURM_SUBMIT_DIR": str(REPO), "SLURM_JOB_ID": job_id,
                               "MODEL": "Qwen/Qwen3-4B"}


def manifests(root):
    return {p.parent.name: json.loads(p.read_text()) for p in root.glob("results/*/manifest.json")}


def no_leftovers(tmp_path):
    assert list((tmp_path / "scratch").iterdir()) == []
    endpoints = tmp_path / "void/endpoints"  # only serve and batch jobs write one
    assert not endpoints.exists() or list(endpoints.iterdir()) == []
    ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    assert str(tmp_path) not in ps  # no fake engine, proxy or agent of this test still runs


def test_batch_runs_each_task_and_repeat_on_one_engine(tmp_path):
    root, env = fake_job_env(tmp_path, "43")
    job = subprocess.run(["bash", str(REPO / "slurm/run.sbatch"), "agent", "-c", "2", "-r", "2", "hello-edit"],
                         env=env, capture_output=True, text=True, timeout=120)
    assert job.returncode == 0, job.stdout + job.stderr
    runs = manifests(root)
    (batch,) = [m for m in runs.values() if m["mode"] == "batch"]
    agents = [m for m in runs.values() if m["mode"] == "agent"]
    assert batch["status"] == "ok" and batch["batch"] == "-c 2 -r 2 hello-edit" and batch["kv_cache_tokens"] == 203504
    assert len(agents) == 2 and all(m["serve_run"] == batch["run_id"] for m in agents)
    assert all((m["status"], m["passed"], m["requests"]) == ("ok", True, 2) for m in agents)
    # CPU_STATS (on by default): the agent's rusage, incl. its tools; the switches are in the manifest
    cpu = [json.loads(f.read_text()) for f in root.glob("results/*hello-edit*/cpu-agent.json")]
    assert len(cpu) == 2 and all(c["exit_code"] == 0 and c["user_s"] > 0 for c in cpu)
    assert "CPU_STATS=1 KV_METRICS=0 HWPERF=0" in batch["collectors"]
    # perf_stack ran next to the engine and saw exactly the agents' 4 model requests
    perf_log = next(root.glob("results/*batch*/perf.log")).read_text()
    assert batch["perf"] == "ok" and batch["perf_run"].startswith("perf/")
    assert "[PASS] histogram count delta == client successful request count -- histogram dn=4, client=4" in perf_log
    no_leftovers(tmp_path)


def test_batch_deadline_reaches_the_running_agents(tmp_path):
    root, env = fake_job_env(tmp_path, "44", tool_s=60)
    job = subprocess.Popen(["bash", str(REPO / "slurm/run.sbatch"), "agent", "-c", "2", "hello-edit", "hello-edit",
                            "hello-edit"], env=env, stdout=subprocess.DEVNULL)
    try:
        wait_until(lambda: len([m for m in root.glob("results/*/llm.jsonl") if m.read_text()]) == 2, timeout=60)
        job.send_signal(signal.SIGUSR1)
        job.wait(timeout=60)
        runs = manifests(root).values()
        assert sorted((m["mode"], m["status"]) for m in runs) == [("agent", "timeout")] * 2 + [("batch", "timeout")]
        no_leftovers(tmp_path)
    finally:
        job.kill()


def test_agent_timeout_stops_a_hung_agent_and_still_checks(tmp_path):
    root, env = fake_job_env(tmp_path, "47", tool_s=60)
    job = subprocess.run(["bash", str(REPO / "slurm/run.sbatch"), "agent", "hello-edit"],
                         env=env | {"AGENT_TIMEOUT": "3"}, capture_output=True, text=True, timeout=120)
    (m,) = [m for m in manifests(root).values() if m["mode"] == "agent"]
    assert m["status"] == "timeout" and m["passed"] is False, job.stdout  # the fake Pi had not written yet
    assert next(root.glob("results/*hello-edit*/check.txt")).exists()
    no_leftovers(tmp_path)


def test_chat_in_a_serve_job(tmp_path):
    root, env = fake_job_env(tmp_path, "45")
    serve = subprocess.Popen(["bash", str(REPO / "slurm/run.sbatch"), "serve"], env=env, stdout=subprocess.DEVNULL)
    try:
        wait_until(lambda: (root / "endpoints/45.env").exists(), timeout=60)
        for args in (["--chat", "hello-edit"], ["--chat"]):
            subprocess.run(["bash", str(REPO / "slurm/agent.sh"), *args], env=env, capture_output=True, timeout=60)
        serve.terminate()
        serve.wait(timeout=60)
        runs = sorted((m["mode"], m["task"], m["status"], m["passed"]) for m in manifests(root).values())
        assert runs == [("chat", "chat", "ok", None), ("chat", "hello-edit", "ok", True), ("serve", "serve", "stopped", None)]
        no_leftovers(tmp_path)
    finally:
        serve.kill()


def test_ctrl_c_in_chat_ends_only_the_agent(tmp_path):
    root, env = fake_job_env(tmp_path, "46", tool_s=5)
    serve = subprocess.Popen(["bash", str(REPO / "slurm/run.sbatch"), "serve"], env=env, stdout=subprocess.DEVNULL)
    try:
        wait_until(lambda: (root / "endpoints/46.env").exists(), timeout=60)
        # own process group, like a terminal: Ctrl-C reaches the script and the agent
        chat = subprocess.Popen(["bash", str(REPO / "slurm/agent.sh"), "--chat", "hello-edit"], env=env,
                                stdout=subprocess.DEVNULL, start_new_session=True)
        wait_until(lambda: any(p.read_text() for p in root.glob("results/*hello-edit*/llm.jsonl")), timeout=60)
        os.killpg(chat.pid, signal.SIGINT)
        chat.wait(timeout=60)
        (m,) = [m for m in manifests(root).values() if m["mode"] == "chat"]
        assert (m["status"], m["passed"]) == ("ok", False)  # run ended normally, the check still ran
        serve.terminate()
        serve.wait(timeout=60)
        no_leftovers(tmp_path)
    finally:
        serve.kill()
