"""Where the nodes and servers are. The other orchestrator-aware file.

Kept deliberately small: a list of node names and a list of server URLs is all
the rest of the stack needs.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Protocol


class Discovery(Protocol):
    name: str

    def nodes(self) -> list[str]: ...
    def server_endpoints(self) -> list[str]: ...


@dataclass
class StaticDiscovery:
    """From a cluster TOML profile. The default, and orchestrator-free."""

    node_list: list[str] = field(default_factory=lambda: ["localhost"])
    endpoints: list[str] = field(default_factory=list)
    name: str = "static"

    def nodes(self) -> list[str]:
        return list(self.node_list)

    def server_endpoints(self) -> list[str]:
        return list(self.endpoints)


def expand_slurm_nodelist(nodelist: str) -> list[str]:
    """Expand Slurm's bracket syntax, e.g. ``gpu[01-03,07],login1``.

    Slurm's own ``scontrol show hostnames`` is authoritative; this exists so
    discovery works without the Slurm binaries on the path (and so it can be
    unit-tested off-cluster).
    """
    out: list[str] = []
    for chunk in re.findall(r"[^,\[]+(?:\[[^\]]*\])?", nodelist):
        chunk = chunk.strip()
        if not chunk:
            continue
        m = re.fullmatch(r"([^\[]+)\[([^\]]+)\]", chunk)
        if not m:
            out.append(chunk)
            continue
        prefix, body = m.groups()
        for part in body.split(","):
            if "-" in part:
                lo, hi = part.split("-", 1)
                width = len(lo)
                out.extend(f"{prefix}{i:0{width}d}" for i in range(int(lo), int(hi) + 1))
            else:
                out.append(f"{prefix}{part}")
    return out


@dataclass
class SlurmDiscovery:
    """Reads the job's own environment. No Slurm binaries required."""

    port: int = 8000
    name: str = "slurm"

    def nodes(self) -> list[str]:
        nodelist = os.environ.get("SLURM_JOB_NODELIST") or os.environ.get("SLURM_NODELIST")
        if not nodelist:
            raise RuntimeError("SLURM_JOB_NODELIST is not set: not inside a Slurm job")
        return expand_slurm_nodelist(nodelist)

    def server_endpoints(self) -> list[str]:
        return [f"http://{n}:{self.port}" for n in self.nodes()]


@dataclass
class KubernetesDiscovery:
    """A headless Service's endpoints. The GPU agent is a DaemonSet, so node
    discovery is the node list, not the pod list."""

    service: str
    namespace: str = "default"
    port: int = 8000
    name: str = "kubernetes"

    def _kubectl(self, *args: str) -> list[str]:
        from perf.transport import LocalTransport
        res = LocalTransport().run(["kubectl", "-n", self.namespace, *args], timeout=30)
        if not res.ok:
            raise RuntimeError(f"kubectl failed: {res.stderr.strip()}")
        return [line for line in res.stdout.split() if line]

    def nodes(self) -> list[str]:
        return self._kubectl("get", "nodes", "-o",
                             "jsonpath={range .items[*]}{.metadata.name} {end}")

    def server_endpoints(self) -> list[str]:
        pods = self._kubectl("get", "pods", "-l", f"app={self.service}", "-o",
                             "jsonpath={range .items[*]}{.status.podIP} {end}")
        return [f"http://{ip}:{self.port}" for ip in pods]


def from_spec(spec: dict) -> Discovery:
    kind = (spec or {}).get("kind", "static")
    if kind == "static":
        return StaticDiscovery(node_list=spec.get("nodes", ["localhost"]),
                               endpoints=spec.get("endpoints", []))
    if kind == "slurm":
        return SlurmDiscovery(port=int(spec.get("port", 8000)))
    if kind == "kubernetes":
        return KubernetesDiscovery(service=spec["service"],
                                   namespace=spec.get("namespace", "default"),
                                   port=int(spec.get("port", 8000)))
    raise ValueError(f"unknown discovery kind {kind!r}")
