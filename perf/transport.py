"""How the harness reaches a node. One of the two files that know about
orchestrators -- see also :mod:`perf.discovery`.

Everything else in the stack talks to a ``Transport``, so adding Slurm or
Kubernetes support means adding a class here and nothing else moves.
"""
from __future__ import annotations

import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence


@dataclass
class Completed:
    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0


class Transport(Protocol):
    name: str

    def run(self, argv: Sequence[str], timeout: float = 60.0) -> Completed: ...
    def push(self, local: Path, remote: str) -> Completed: ...
    def pull(self, remote: str, local: Path) -> Completed: ...
    def available(self) -> bool: ...


def _exec(argv: Sequence[str], timeout: float) -> Completed:
    try:
        p = subprocess.run(list(argv), capture_output=True, text=True, timeout=timeout)
        return Completed(p.returncode, p.stdout, p.stderr)
    except FileNotFoundError as exc:
        return Completed(127, "", str(exc))
    except subprocess.TimeoutExpired as exc:
        return Completed(124, exc.stdout or "", f"timeout after {timeout}s")


@dataclass
class LocalTransport:
    name: str = "local"

    def run(self, argv: Sequence[str], timeout: float = 60.0) -> Completed:
        return _exec(argv, timeout)

    def push(self, local: Path, remote: str) -> Completed:
        Path(remote).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local, remote)
        return Completed(0, "", "")

    def pull(self, remote: str, local: Path) -> Completed:
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(remote, local)
        return Completed(0, "", "")

    def available(self) -> bool:
        return True


@dataclass
class SshTransport:
    """Plain SSH. ``ssh localhost`` exercises the real push/run/pull path in tests."""

    host: str
    user: str | None = None
    port: int = 22
    python: str = "python3"
    name: str = "ssh"

    @property
    def target(self) -> str:
        return f"{self.user}@{self.host}" if self.user else self.host

    def _base(self) -> list[str]:
        return ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
                "-p", str(self.port), self.target]

    def run(self, argv: Sequence[str], timeout: float = 60.0) -> Completed:
        return _exec([*self._base(), " ".join(shlex.quote(a) for a in argv)], timeout)

    def push(self, local: Path, remote: str) -> Completed:
        return _exec(["scp", "-P", str(self.port), "-o", "BatchMode=yes",
                      str(local), f"{self.target}:{remote}"], 120)

    def pull(self, remote: str, local: Path) -> Completed:
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        return _exec(["scp", "-P", str(self.port), "-o", "BatchMode=yes",
                      f"{self.target}:{remote}", str(local)], 300)

    def available(self) -> bool:
        return self.run(["true"], timeout=10).ok


@dataclass
class DockerTransport:
    container: str
    name: str = "docker"

    def run(self, argv: Sequence[str], timeout: float = 60.0) -> Completed:
        return _exec(["docker", "exec", self.container, *argv], timeout)

    def push(self, local: Path, remote: str) -> Completed:
        return _exec(["docker", "cp", str(local), f"{self.container}:{remote}"], 120)

    def pull(self, remote: str, local: Path) -> Completed:
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        return _exec(["docker", "cp", f"{self.container}:{remote}", str(local)], 300)

    def available(self) -> bool:
        return bool(shutil.which("docker")) and self.run(["true"], timeout=15).ok


@dataclass
class SrunTransport:
    """Slurm. ``--overlap`` is required: without it the step cannot share the
    allocation with the vLLM job already running on the node."""

    nodelist: str
    name: str = "srun"

    def run(self, argv: Sequence[str], timeout: float = 60.0) -> Completed:
        return _exec(["srun", "--overlap", "--nodelist", self.nodelist,
                      "--ntasks", "1", *argv], timeout)

    def push(self, local: Path, remote: str) -> Completed:
        # shared filesystems are the norm on Slurm clusters
        return LocalTransport().push(local, remote)

    def pull(self, remote: str, local: Path) -> Completed:
        return LocalTransport().pull(remote, local)

    def available(self) -> bool:
        return bool(shutil.which("srun"))


def from_spec(spec: dict) -> Transport:
    """Build a transport from a cluster profile's ``[transport]`` table."""
    kind = (spec or {}).get("kind", "local")
    if kind == "local":
        return LocalTransport()
    if kind == "ssh":
        return SshTransport(host=spec["host"], user=spec.get("user"),
                            port=int(spec.get("port", 22)))
    if kind == "docker":
        return DockerTransport(container=spec["container"])
    if kind == "srun":
        return SrunTransport(nodelist=spec["nodelist"])
    raise ValueError(f"unknown transport kind {kind!r}")
