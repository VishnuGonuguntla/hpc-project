"""ParEval adapter: https://github.com/parallelcodefoundry/ParEval"""
from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from adapters.base import Benchmark, Prompt
from bench_io import ModelOutput

PAREVAL_DIR = Path(__file__).resolve().parent.parent / "ParEval"
PROMPTS_PATH = PAREVAL_DIR / "prompts" / "generation-prompts.json"
DRIVERS_DIR = PAREVAL_DIR / "drivers"
LAUNCH_CONFIGS = DRIVERS_DIR / "launch-configs-local.json"
ALLOWED_MODELS = {"serial", "omp", "mpi", "mpi+omp"}
PASS_AT_K = [1, 5, 10, 20]


class ParEval(Benchmark):
    name = "pareval"
    # ParEval's generate-vllm.py defaults with --do_sample (sampling on, needed for pass@k)
    default_sampling = {"max_tokens": 1024, "temperature": 0.2, "top_p": 0.95,
                        "n_samples": 50}

    # --- prompts ------------------------------------------------------------
    def load_prompts(self) -> list[Prompt]:
        tasks = [t for t in _load_tasks() if t["parallelism_model"] in ALLOWED_MODELS]
        return [Prompt(prompt_id=self.prompt_id(t), prompt=t["prompt"]) for t in tasks]

    @staticmethod
    def prompt_id(task: dict) -> str:
        return f"{task['name']}/{task['parallelism_model']}"

    # --- evaluation ---------------------------------------------------------
    def evaluate(self, outputs: list[ModelOutput], work_dir: Path) -> dict:
        tasks = {self.prompt_id(t): t for t in _load_tasks()}
        by_prompt: dict[str, list[ModelOutput]] = defaultdict(list)
        for out in outputs:
            if out.prompt_id not in tasks:
                raise ValueError(f"unknown ParEval prompt_id {out.prompt_id!r}")
            by_prompt[out.prompt_id].append(out)

        # 1. ParEval input for run-all.py: one entry per prompt, cleaned code per sample.
        #    Failed requests are left out here and counted as "error" below.
        pareval_input, sample_order = [], []
        for prompt_id, outs in by_prompt.items():
            ok = sorted((o for o in outs if o.error is None), key=lambda o: o.sample_idx)
            if not ok:
                continue
            task = tasks[prompt_id]
            pareval_input.append({
                **task,
                "temperature": self.default_sampling["temperature"],
                "top_p": self.default_sampling["top_p"],
                "do_sample": True,
                "max_new_tokens": self.default_sampling["max_tokens"],
                "prompted": False,
                "outputs": [clean_completion(task["prompt"], o.output_text) for o in ok],
            })
            sample_order.append((prompt_id, [o.sample_idx for o in ok]))

        # 2. build and run every sample with ParEval's drivers
        drivers: dict[tuple[str, int], dict] = {}
        if pareval_input:
            in_path = work_dir / "pareval_input.json"
            out_path = work_dir / "pareval_results.json"
            in_path.write_text(json.dumps(pareval_input, indent=2), encoding="utf-8")
            self._run_drivers(in_path, out_path,
                              sorted({t["parallelism_model"] for t in pareval_input}))
            results = json.loads(out_path.read_text(encoding="utf-8"))
            for entry, (prompt_id, sample_idxs) in zip(results, sample_order):
                for sample_idx, res in zip(sample_idxs, entry["outputs"]):
                    if isinstance(res, dict):       # str = run-all.py skipped this prompt
                        drivers[(prompt_id, sample_idx)] = res

        # 3. per-sample results
        results = []
        for out in sorted(outputs, key=lambda o: (o.prompt_id, o.sample_idx)):
            res = drivers.get((out.prompt_id, out.sample_idx))
            if out.error is not None or res is None:
                results.append({"prompt_id": out.prompt_id, "sample_idx": out.sample_idx,
                                "status": "error",
                                "details": {"error": out.error or "not evaluated by run-all.py"}})
                continue
            valid = bool(res.get("did_build")) and bool(res.get("are_all_valid"))
            runtimes = [r["runtime"] for r in (res.get("runs") or [])
                        if r.get("is_valid") and r.get("runtime")]
            seq = res.get("best_sequential_runtime")
            results.append({
                "prompt_id": out.prompt_id, "sample_idx": out.sample_idx,
                "status": "pass" if valid else "fail",
                "details": {
                    "did_build": res.get("did_build"),
                    "are_all_valid": res.get("are_all_valid"),
                    "best_sequential_runtime": seq,
                    "best_runtime": min(runtimes) if runtimes else None,
                    "speedup": (seq / min(runtimes)) if (valid and seq and runtimes) else None,
                },
            })

        return {"benchmark": self.name, "summary": _summary(results), "results": results}

    def _run_drivers(self, in_path: Path, out_path: Path, models: list[str]) -> None:
        """Run ParEval's run-all.py, as benchmarks/par_eval.py did."""
        cmd = [sys.executable, "run-all.py", str(in_path.resolve()),
               "-o", str(out_path.resolve()),
               "--overwrite", "--yes-to-all",
               "--include-models", *models,
               "--launch-configs", str(LAUNCH_CONFIGS),
               "--driver-root", str(DRIVERS_DIR)]
        subprocess.run(cmd, cwd=DRIVERS_DIR, check=True)


def clean_completion(prompt: str, completion: str) -> str:
    """ParEval's clean_output (generate/utils.py) for completion models: keep the
    function body up to and including the brace that closes the function."""
    output = "{" + completion.strip()
    depth = 0
    for index, char in enumerate(output):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return output[1:index + 1]
    return output[1:]


def _pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator, as in ParEval's analysis/metrics.py."""
    if n - c < k:
        return 1.0
    prod = 1.0
    for i in range(n - c + 1, n + 1):
        prod *= 1.0 - k / i
    return 1.0 - prod


def _summary(results: list[dict]) -> dict:
    per_prompt: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        per_prompt[r["prompt_id"]].append(r)
    n_min = min(len(rs) for rs in per_prompt.values())

    def mean_pass_at_k(prompt_ids, k):
        vals = [_pass_at_k(len(per_prompt[p]), sum(r["status"] == "pass" for r in per_prompt[p]), k)
                for p in prompt_ids]
        return sum(vals) / len(vals)

    ks = [k for k in PASS_AT_K if k <= n_min]
    metrics = {f"pass@{k}": mean_pass_at_k(per_prompt, k) for k in ks}
    by_model: dict[str, list[str]] = defaultdict(list)
    for p in per_prompt:
        by_model[p.split("/", 1)[1]].append(p)
    metrics["by_parallelism_model"] = {
        model: {f"pass@{k}": mean_pass_at_k(ps, k) for k in ks}
        for model, ps in sorted(by_model.items())}

    return {
        "n_prompts": len(per_prompt),
        "n_samples": len(results),
        "n_pass": sum(r["status"] == "pass" for r in results),
        "n_fail": sum(r["status"] == "fail" for r in results),
        "n_errors": sum(r["status"] == "error" for r in results),
        "metrics": metrics,
    }


def _load_tasks() -> list[dict]:
    with open(PROMPTS_PATH, encoding="utf-8") as fh:
        return json.load(fh)
