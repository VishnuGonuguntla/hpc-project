# Benchmarker

Provides benchmark prompts to a serving harness (e.g. perf) and scores the model outputs.
The model itself is run by the harness. Implemented benchmarks: **ParEval** (serial, omp, mpi, mpi+omp).

```
load_prompts.py ──► prompts_input.jsonl ──► harness + bench_io ──► model_output.jsonl ──► evaluate.py ──► evaluation.json
```

**Setup** (Linux, Python ≥ 3.10): `pip install -r requirements.txt` and `make -C ParEval/drivers/cpp`.

## 1. `load_prompts.py`

Writes a benchmark's prompts and its sampling parameters to a JSONL file, one prompt per line.

```bash
python load_prompts.py pareval --out run/prompts_input.jsonl                          # benchmark defaults
python load_prompts.py pareval --out run/smoke.jsonl --max-prompts 5 --n-samples 1     # quick test
```

```json
{
  "prompt_id": "13_geometry_closest_pair_2d/omp",
  "prompt": "#include <omp.h>\n...double closestPair(std::vector<Point> const& points) {",
  "max_tokens": 1024,
  "temperature": 0.2,
  "top_p": 0.95,
  "n_samples": 50
}
```

| Field | Meaning |
|---|---|
| `prompt_id` | unique ID; for ParEval `<task name>/<parallelism model>` |
| `prompt` | text sent to the model unchanged (ParEval: code ending with an open function to complete) |
| `max_tokens`, `temperature`, `top_p` | sampling parameters, set by the benchmark |
| `n_samples` | how many times the prompt is sent (ParEval: 50) |

## 2. `bench_io.py`

Used by the harness: yields one `PromptRequest` per sample and writes each model output to
`model_output.jsonl`. Requests without an output are recorded as `"not_sent"` when it closes.

```python
from bench_io import BenchIO

with BenchIO("run/prompts_input.jsonl", "run/model_output.jsonl") as bio:
    for req in bio.requests():
        text = send(req.prompt, max_tokens=req.max_tokens, temperature=req.temperature, top_p=req.top_p)
        bio.write(req, output_text=text, finish_reason="stop", prompt_tokens=187, output_tokens=412)
        # on failure: bio.write(req, output_text=None, error="http 503")
```

| | Properties |
|---|---|
| `PromptRequest` | `prompt_id`, `sample_idx` (0 … n_samples-1), `prompt`, `max_tokens`, `temperature`, `top_p` |
| `write(req, …)` | `output_text` (raw text from the server, `None` on failure), `finish_reason`, `prompt_tokens`, `output_tokens`, `error` (`None` on success) |
| `bio.total` | number of requests (sum of `n_samples`) |

## 3. `evaluate.py`

Scores every sample in `model_output.jsonl` and writes `evaluation.json`.
Intermediate files are written next to `--out`.

```bash
python evaluate.py pareval --outputs run/model_output.jsonl --out run/evaluation.json
```

```json
{
  "benchmark": "pareval",
  "summary": {
    "n_prompts": 240,
    "n_samples": 12000,
    "n_pass": 4920,
    "n_fail": 7068,
    "n_errors": 12,
    "metrics": {
      "pass@1": 0.41,
      "pass@5": 0.63,
      "by_parallelism_model": {
        "omp": { "pass@1": 0.52, "pass@5": 0.74 }
      }
    }
  },
  "results": [
    {
      "prompt_id": "13_geometry_closest_pair_2d/omp",
      "sample_idx": 0,
      "status": "pass",
      "details": {
        "did_build": true,
        "are_all_valid": true,
        "best_sequential_runtime": 0.064,
        "best_runtime": 0.046,
        "speedup": 1.39
      }
    },
    {
      "prompt_id": "13_geometry_closest_pair_2d/omp",
      "sample_idx": 1,
      "status": "error",
      "details": { "error": "http 503" }
    }
  ]
}
```

| Property | Meaning |
|---|---|
| `summary.n_*` | number of prompts, samples, and samples per status |
| `summary.metrics` | ParEval: `pass@k` for k = 1, 5, 10, 20 (k ≤ samples per prompt), also per parallelism model; `error` counts as not solved |
| `results[].status` | `pass` (correct), `fail` (wrong or does not build), `error` (request failed or not evaluated) |
| `results[].details` | ParEval: build/validity flags, runtimes in seconds, `speedup` (`null` unless passed); for `error`: the message |

## Adding a benchmark

Add `adapters/<name>.py` with a class implementing `adapters.base.Benchmark` (`load_prompts()` and
`evaluate()`) and register it in `adapters/__init__.py`. Both scripts pick it up without changes.
