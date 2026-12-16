"""Print one table row per task, model and mode from all results/*/run.json files.

    python harness/summarize.py [results folder]
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results"
groups = defaultdict(list)
for path in sorted(folder.rglob("run.json")):
    run = json.loads(path.read_text(encoding="utf-8"))
    groups[run["task"], run["model"], run["mode"]].append(run)
if not groups:
    sys.exit(f"No run.json files in {folder}")


def mean(runs, key):
    values = [r[key] for r in runs if r[key] is not None]
    return sum(values) / len(values) if values else float("nan")


print(f"{'task':9} {'model':20} {'mode':6} {'solved':>7} {'correct':>7} {'speedup':>7} {'steps':>6} {'invalid':>7} {'lost':>5} "
      f"{'nudges':>6} {'ctx':>6} {'tok/s':>6} {'sec':>6}  outcomes")
for (task, model, mode), runs in groups.items():
    seconds = sum(r["llm_seconds"] for r in runs)
    rate = sum(r["output_tokens"] for r in runs) / seconds if seconds else 0
    print(f"{task[:9]:9} {model[:20]:20} {mode:6} {sum(r['passed'] for r in runs):>3}/{len(runs):<3} "
          f"{sum(r['correct'] for r in runs):>3}/{len(runs):<3} {mean(runs, 'speedup'):>7.2f} "
          f"{mean(runs, 'steps'):>6.1f} {mean(runs, 'invalid_calls'):>7.1f} {mean(runs, 'lost_replies'):>5.1f} {mean(runs, 'nudges'):>6.1f} {max(r['max_prompt_tokens'] for r in runs):>6} "
          f"{rate:>6.1f} {mean(runs, 'total_seconds'):>6.0f}  {dict(Counter(r['outcome'] for r in runs))}")
