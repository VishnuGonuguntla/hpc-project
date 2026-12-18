# Captured fixtures

Snapshots of a **real** vLLM server's `/metrics`, captured by:

```bash
perf capture-fixtures --base-url http://127.0.0.1:8000
```

| File | Contents |
|---|---|
| `metrics_real.prom` | the raw Prometheus text, verbatim |
| `metrics_snapshot.json` | metric family names, histogram bucket edges and their hashes, and the contract report |

These exist because the mock server's `/metrics` was written by us and therefore
agrees with the parser we wrote to read it. Only a snapshot from a real server
pins down the actual metric **names** and **bucket edges**.

The snapshot is a golden file on purpose: when vLLM is upgraded and a name or a
bucket edge changes, a test fails loudly. That failure is the feature — the
alternative is a silently blank column.

Empty until Stage 2 is run (`docker compose -f docker/compose.cpu.yaml up`).
