"""Run setup.sh and scripts/bench.sh on a copy of the repo with a fake apptainer; nothing is downloaded."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).parent.parent
TAG = "v0.26.0"
# perfstack.sif holds tests/ but not the setup scripts
pytestmark = pytest.mark.skipif(not (REPO / "setup.sh").exists(), reason="needs the full repo")
# logs every call; build and pull create the image, `hf download` the snapshot, npm/pip their folders
APPTAINER = r"""#!/bin/bash
echo "$*" >> "$LOG"
case $1 in
  build) touch "$2" ;;
  pull) for a; do case $a in *.sif|*.sif.tmp) touch "$a" ;; esac; done ;;
  exec)
    if [[ $* =~ hf\ download\ ([^ ]+)\ --revision\ ([^ ]+) ]]; then
      d="$HF_HOME/hub/models--${BASH_REMATCH[1]/\//--}/snapshots/${BASH_REMATCH[2]}"
      mkdir -p "$d"; echo '{}' > "$d/config.json"
    fi ;;
esac
"""


def program(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


class Box:
    def __init__(self, tmp):
        self.repo, self.home, self.bin, self.log = tmp / "repo", tmp / "home", tmp / "bin", tmp / "log"
        self.repo.mkdir()
        for name in ("setup.sh", "scripts", "docker", "slurm", "config", "perf", "tests", "pyproject.toml"):
            src = REPO / name
            (shutil.copytree if src.is_dir() else shutil.copy)(src, self.repo / name)
        self.home.mkdir()
        self.log.touch()
        program(self.bin / "apptainer", APPTAINER)
        program(self.bin / "nvidia-smi", "#!/bin/sh\nexit 1\n")
        # only the system folders on PATH, so agents installed on this machine are not found
        self.env = {"PATH": f"{self.bin}:/usr/bin:/bin", "HOME": str(self.home), "LOG": str(self.log)}

    def run(self, *args, **env):
        return subprocess.run(["bash", *args], cwd=self.repo, env=self.env | env, capture_output=True, text=True,
                              timeout=60)

    def paths(self, text):
        (self.repo / ".env").mkdir(exist_ok=True)
        (self.repo / ".env/paths.env").write_text(text)

    def calls(self):
        return self.log.read_text().splitlines()


@pytest.fixture
def box(tmp_path):
    return Box(tmp_path)


def line(out, item):
    return next(row.split() for row in out.splitlines() if row.startswith(item))


def test_check_reports_and_downloads_nothing(box):
    program(box.bin / "codex", "#!/bin/sh\necho codex-cli 9.9\n")
    r = box.run("setup.sh", "laptop", "--check")
    assert r.returncode == 0, r.stderr
    assert line(r.stdout, "codex")[1:4] == ["found", "codex-cli", "9.9"]
    assert line(r.stdout, "pi")[1] == "missing" and "pi-coding-agent@1.4.0" in r.stdout
    assert line(r.stdout, "vllm-cpu.sif")[1:3] == ["missing", TAG]
    assert (box.repo / ".env/paths.env").exists()
    assert box.calls() == []


def test_configured_paths_win_over_path_and_local_models_are_listed(box):
    program(box.bin / "pi", "#!/bin/sh\necho from-path\n")
    mine = program(box.home / "my agents/pi", "#!/bin/sh\necho configured\n")
    (box.home / "models/My-Model").mkdir(parents=True)
    (box.home / "models/My-Model/config.json").write_text("{}")
    text = 'PI_BIN="$HOME/my agents/pi"\nMODEL_DIRS=$HOME/models\n'
    box.paths(text)
    r = box.run("setup.sh", "laptop", "--check")
    assert r.returncode == 0, r.stderr
    assert "configured" in r.stdout and str(mine) in r.stdout and "from-path" not in r.stdout
    assert line(r.stdout, "My-Model")[1] == "found"
    assert (box.repo / ".env/paths.env").read_text() == text  # never overwritten


@pytest.mark.parametrize("text", ["CODEX_BIN=/nowhere/codex\n", "MODEL_DIRS=/nowhere\n"])
def test_a_wrong_path_is_an_error(box, text):
    box.paths(text)
    r = box.run("setup.sh", "laptop")
    assert r.returncode != 0 and "/nowhere" in r.stderr
    assert box.calls() == []


def test_shell_variable_wins_over_paths_env(box):
    box.paths("SIF_DIR=/from/file\n")
    r = box.run("setup.sh", "laptop", "--check", SIF_DIR="/from/shell")
    assert "/from/shell/perfstack.sif" in r.stdout and "/from/file" not in r.stdout


def test_install_once_then_only_what_changed(box):
    r = box.run("setup.sh", "laptop", "--engine", "gpu")
    assert r.returncode == 0, r.stdout + r.stderr
    first = box.calls()
    assert sum(c.startswith("build") for c in first) == 1
    assert [c.split()[-1] for c in first if c.startswith("pull")] == [f"docker://vllm/vllm-openai:{TAG}"]
    downloads = [c for c in first if "hf download" in c]
    assert len(downloads) == 2 and all("vllm-gpu.sif" in c for c in downloads)  # no CPU image needed

    box.log.write_text("")
    os.utime(box.repo / "config/laptop-models.lock", (4e9, 4e9))  # written by the pull: no reason to rebuild
    assert box.run("setup.sh", "laptop", "--engine", "gpu").returncode == 0
    assert [c for c in box.calls() if "perf doctor" not in c] == []

    box.log.write_text("")
    os.utime(box.repo / "perf/cli.py", (4e9, 4e9))  # newer code: rebuild the harness
    assert box.run("setup.sh", "laptop", "--engine", "gpu", ENGINE_TAG="v9").returncode == 0
    assert [c.split()[0] for c in box.calls()][:2] == ["build", "pull"]


def test_bench_serves_a_local_model_folder(box):
    model = box.home / "models/My-Model"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    (box.home / "sif").mkdir()
    for sif in ("perfstack.sif", "vllm-cpu.sif"):
        (box.home / "sif" / sif).touch()
    box.paths("MODEL_DIRS=$HOME/models\n")
    program(box.bin / "sleep", "#!/bin/sh\nexec /bin/sleep 0.1\n")
    r = box.run("scripts/bench.sh", "cpu", "cpu-smoke", MODEL="My-Model")
    assert "engine died" in r.stdout, r.stdout + r.stderr  # the fake engine exits at once
    (serve,) = [c for c in box.calls() if "vllm serve" in c]
    assert f"--bind {model}:/model:ro" in serve and "vllm serve /model --served-model-name My-Model" in serve


def test_cluster_rejects_a_wrong_cpu_type_and_skips_what_is_there(box, tmp_path):
    assert box.run("setup.sh", "cluster", "x86", WORK=str(tmp_path)).returncode == 2
    assert box.run("setup.sh").returncode == 2
    root = tmp_path / "void"
    for f in [f"images/amd64/vllm-{TAG}.sif", "images/amd64/node22.sif", "images/amd64/python3.12.sif",
              "models/Qwen3-4B/REVISION", "pydeps/amd64/pyarrow/x",
              "agents/pi-1.4.0/node_modules/@earendil-works/pi-coding-agent/package.json"]:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text("abc\n")
    r = box.run("setup.sh", "cluster", "amd64", WORK=str(tmp_path), MODEL="Qwen/Qwen3-4B")
    assert r.returncode == 0, r.stdout + r.stderr
    assert box.calls() == [] and "model: Qwen/Qwen3-4B @ abc" in (root / "setup-amd64.txt").read_text()
