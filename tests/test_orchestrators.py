"""Transport and discovery: the only two files that know about orchestrators."""
import json
import os
import re
from pathlib import Path

import pytest

from perf.discovery import (KubernetesDiscovery, SlurmDiscovery, StaticDiscovery,
                            expand_slurm_nodelist)
from perf.discovery import from_spec as discovery_from_spec
from perf.transport import (DockerTransport, LocalTransport, SrunTransport, SshTransport)
from perf.transport import from_spec as transport_from_spec


@pytest.mark.parametrize("nodelist,expected", [
    ("node1", ["node1"]),
    ("gpu[01-03]", ["gpu01", "gpu02", "gpu03"]),
    ("gpu[01-03,07]", ["gpu01", "gpu02", "gpu03", "gpu07"]),
    ("gpu[1-4]", ["gpu1", "gpu2", "gpu3", "gpu4"]),
    ("x[08-10]", ["x08", "x09", "x10"]),
    ("gpu[01-02],login1", ["gpu01", "gpu02", "login1"]),
    ("a1,a2", ["a1", "a2"]),
])
def test_slurm_nodelist_expansion(nodelist, expected):
    """Zero-padding must be preserved: gpu[01-03] is not gpu[1-3]."""
    assert expand_slurm_nodelist(nodelist) == expected


def test_slurm_discovery_reads_the_job_environment(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_NODELIST", "gpu[01-02]")
    d = SlurmDiscovery(port=8000)
    assert d.nodes() == ["gpu01", "gpu02"]
    assert d.server_endpoints() == ["http://gpu01:8000", "http://gpu02:8000"]


def test_slurm_discovery_fails_clearly_outside_a_job(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_NODELIST", raising=False)
    monkeypatch.delenv("SLURM_NODELIST", raising=False)
    with pytest.raises(RuntimeError, match="not inside a Slurm job"):
        SlurmDiscovery().nodes()


def test_static_discovery_is_the_default():
    d = discovery_from_spec({})
    assert isinstance(d, StaticDiscovery)
    assert d.nodes() == ["localhost"]


def test_discovery_from_spec_builds_each_kind():
    assert isinstance(discovery_from_spec({"kind": "slurm"}), SlurmDiscovery)
    k = discovery_from_spec({"kind": "kubernetes", "service": "vllm", "port": 9000})
    assert isinstance(k, KubernetesDiscovery) and k.port == 9000
    with pytest.raises(ValueError):
        discovery_from_spec({"kind": "nope"})


def test_transport_from_spec_builds_each_kind():
    assert isinstance(transport_from_spec({}), LocalTransport)
    assert transport_from_spec({"kind": "ssh", "host": "h", "user": "u"}).target == "u@h"
    assert isinstance(transport_from_spec({"kind": "docker", "container": "c"}),
                      DockerTransport)
    assert isinstance(transport_from_spec({"kind": "srun", "nodelist": "gpu01"}),
                      SrunTransport)
    with pytest.raises(ValueError):
        transport_from_spec({"kind": "nope"})


def test_srun_always_passes_overlap(monkeypatch):
    """Without --overlap the step cannot share the node with the running vLLM job."""
    import perf.transport as T
    seen = {}

    def fake_exec(argv, timeout):
        seen["argv"] = list(argv)
        return T.Completed(0, "", "")

    # monkeypatch, not assignment: a leaked patch breaks every later test
    monkeypatch.setattr(T, "_exec", fake_exec)
    SrunTransport(nodelist="gpu01").run(["echo", "hi"])
    assert "--overlap" in seen["argv"]
    assert "--nodelist" in seen["argv"]


def test_local_transport_round_trips_a_file(tmp_path):
    t = LocalTransport()
    src = tmp_path / "a.txt"
    src.write_text("payload")
    assert t.push(src, str(tmp_path / "sub" / "b.txt")).ok
    assert t.pull(str(tmp_path / "sub" / "b.txt"), tmp_path / "c.txt").ok
    assert (tmp_path / "c.txt").read_text() == "payload"


def test_local_transport_runs_and_reports_exit_codes():
    t = LocalTransport()
    assert t.run(["true"]).ok
    assert not t.run(["false"]).ok
    missing = t.run(["definitely-not-a-real-binary-xyz"])
    assert missing.returncode == 127          # reported, not raised


def test_gpu_agent_runs_standalone_with_no_perf_imports(tmp_path):
    """The agent is copied to a node on its own, so it must not import perf.*."""
    import subprocess
    import sys
    out = tmp_path / "gpu.jsonl"
    devs = tmp_path / "devices.json"
    res = subprocess.run(
        [sys.executable, "perf/collectors/gpu_agent.py", "--out", str(out),
         "--devices-out", str(devs), "--backend", "synthetic", "--synthetic-gpus", "2",
         "--interval-ms", "20", "--max-duration-s", "0.3"],
        capture_output=True, text=True, timeout=60,
        env={**os.environ, "PYTHONPATH": ""},     # no perf package on the path
    )
    assert res.returncode == 0, res.stderr
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(rows) >= 4
    assert {r["gpu_uuid"] for r in rows} == {"GPU-synthetic-0000", "GPU-synthetic-0001"}
    assert all(r["source"] == "synthetic" for r in rows)
    assert len(json.loads(devs.read_text())["devices"]) == 2


def test_nvml_backend_calls_only_functions_that_exist():
    """The synthetic backend never calls NVML, so a misspelt name only fails on a GPU node (job 1922909)."""
    pynvml = pytest.importorskip("pynvml")
    src = (Path(__file__).parent.parent / "perf/collectors/gpu_agent.py").read_text()
    names = set(re.findall(r"self\.n\.(nvml\w+)", src))
    assert names and not [n for n in names if not hasattr(pynvml, n)]
