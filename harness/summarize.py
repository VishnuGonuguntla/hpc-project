"""Print one table row per task, model and mode from recorded agent runs.

    python harness/summarize.py [folder ...]        default: results/

Reads two kinds of run folders, also mixed:
    run.json + trace.jsonl      written by harness/agent.py
    llm.jsonl + manifest.json   written by the jobs on branch `node` ($WORK/void/runs/<jobid>/)
                                and by the launcher on branch `pipeline` (runs/<date>/<run>/)
A value that a format does not record is shown as "-".
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def read_json(path):
    """A JSON file as a dict; empty if it is missing or damaged (job killed while writing)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def read_jsonl(path):
    """All complete lines of a JSONL file; the last one is cut off if a job was killed."""
    records = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="replace").split("\n"):
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                records.append(record)
    return records


def read_own_run(path):
    """A run of harness/agent.py."""
    run = read_json(path)
    if not run:
        return None
    run["tool_errors"] = run["invalid_calls"]
    run["cut_off"] = sum(r.get("finish_reason") == "length"
                         for r in read_jsonl(path.parent / "trace.jsonl") if r["kind"] == "model")
    return run


def parse_reply(response):
    """Rebuild one model reply from the raw response text.

    A streamed response is many lines `data: {...}`, each with a small piece of the reply;
    the last one holds the token counts. A response without streaming is a single JSON object.
    """
    if response.lstrip().startswith("{"):
        chunks = [response]
    else:
        chunks = [x[5:] for x in response.split("\n") if x.startswith("data:")]
    reply = {"has_content": False, "finish_reason": None, "usage": {}}
    for chunk in chunks:
        try:
            data = json.loads(chunk)
        except ValueError:          # "[DONE]" or a line that was cut off
            continue
        reply["usage"] = data.get("usage") or reply["usage"]
        for choice in data.get("choices") or []:
            part = choice.get("delta") or choice.get("message") or {}
            if any(part.get(k) for k in ("content", "reasoning", "reasoning_content", "tool_calls")):
                reply["has_content"] = True
            reply["finish_reason"] = choice.get("finish_reason") or reply["finish_reason"]
    return reply


def read_recorded_run(path):
    """A run recorded by llm_proxy.py (branches `node` and `pipeline`)."""
    folder = path.parent
    manifest = read_json(folder / "manifest.json")
    if manifest.get("kind") == "smoke":       # job 1 only tests the server, there is no agent
        return None
    inputs = manifest.get("inputs") or {}     # only in `pipeline` manifests
    requests = [r for r in read_jsonl(path) if r.get("method") == "POST"]
    calls = [r for r in requests if r.get("path", "").endswith("/chat/completions")]
    answered = [r for r in calls if r.get("status") == 200 and not r.get("error")]
    replies = [parse_reply(r.get("response") or "") for r in answered]
    tokens = [r["usage"].get("completion_tokens") or 0 for r in replies]

    passed = manifest.get("passed", read_json(folder / "result.json").get("passed"))
    if not manifest:
        outcome = "no_manifest"               # still running, or killed before it wrote one
    elif passed:
        outcome = "solved"
    elif manifest.get("status") in ("failed", "timeout"):
        outcome = manifest["status"]
    else:
        outcome = "not_checked" if passed is None else "wrong_result"

    events = read_jsonl(folder / "pi.jsonl") or read_jsonl(folder / "harness" / "events.jsonl")
    tool_ends = [e for e in events if e.get("type") == "tool_execution_end"]
    warnings = list(manifest.get("warnings") or [])
    if len(requests) > len(calls):
        warnings.append(f"{len(requests) - len(calls)} requests use another API and are not counted")
    if len(calls) > len(answered):
        warnings.append(f"{len(calls) - len(answered)} of {len(calls)} model requests failed")

    model = (inputs.get("model") or {}).get("model") or manifest.get("model")
    if not model and calls and isinstance(calls[0].get("request"), dict):
        model = calls[0]["request"].get("model")
    task = manifest.get("task") or (inputs.get("task") or {}).get("name")
    return {
        "name": folder.name, "task": task or "?", "model": model or "?",
        "mode": (inputs.get("harness") or "pi"), "outcome": outcome,
        # unknown results are left out of "solved" instead of counting as failures
        "passed": None if outcome in ("no_manifest", "not_checked") else bool(passed),
        "steps": len(answered),
        "tool_errors": sum(bool(e.get("isError")) for e in tool_ends) if events else None,
        "lost_replies": sum(not r["has_content"] and n > 5 for r, n in zip(replies, tokens)),
        "cut_off": sum(r["finish_reason"] == "length" for r in replies),
        "max_prompt_tokens": max([r["usage"].get("prompt_tokens") or 0 for r in replies], default=0),
        "output_tokens": sum(tokens),
        "llm_seconds": sum(r["t_end"] - r["t_start"] for r in answered),
        # From the first request to the last reply. The job time would include starting vLLM.
        "total_seconds": calls[-1]["t_end"] - calls[0]["t_start"] if calls else None,
        "warnings": warnings,
    }


def mean(runs, key, digits=1):
    values = [r[key] for r in runs if r.get(key) is not None]
    return f"{sum(values) / len(values):.{digits}f}" if values else "-"


def count(runs, key):
    known = [r[key] for r in runs if r.get(key) is not None]
    return f"{sum(known)}/{len(known)}" if known else "-"


def main():
    default = Path(__file__).resolve().parent.parent / "results"
    folders = [Path(a) for a in sys.argv[1:]] or [default]
    groups, skipped = defaultdict(list), 0
    for folder in folders:
        for path in sorted(folder.rglob("*.json*")):
            if path.name == "run.json":
                run = read_own_run(path)
            elif path.name == "llm.jsonl":
                run = read_recorded_run(path)
            else:
                continue
            if run is None:
                skipped += 1
            else:
                groups[run["task"], run["model"], run["mode"]].append(run)
    if not groups:
        sys.exit("No agent runs found in " + ", ".join(map(str, folders)))

    print(f"{'task':10} {'model':20} {'mode':8} {'solved':>6} {'correct':>7} {'speedup':>7} {'steps':>5} "
          f"{'toolerr':>7} {'lost':>4} {'cut':>4} {'nudges':>6} {'ctx':>6} {'tok/s':>6} {'sec':>6}  outcomes")
    for (task, model, mode), runs in groups.items():
        seconds = sum(r["llm_seconds"] for r in runs)
        rate = f"{sum(r['output_tokens'] for r in runs) / seconds:.1f}" if seconds else "-"
        outcomes = ", ".join(f"{k} {n}" for k, n in Counter(r["outcome"] for r in runs).items())
        print(f"{task[:10]:10} {model[:20]:20} {mode[:8]:8} {count(runs, 'passed'):>6} "
              f"{count(runs, 'correct'):>7} {mean(runs, 'speedup', 2):>7} {mean(runs, 'steps'):>5} "
              f"{mean(runs, 'tool_errors'):>7} {mean(runs, 'lost_replies'):>4} {mean(runs, 'cut_off'):>4} "
              f"{mean(runs, 'nudges'):>6} {max(r['max_prompt_tokens'] for r in runs):>6} {rate:>6} "
              f"{mean(runs, 'total_seconds', 0):>6}  {outcomes}")
    for run in (r for runs in groups.values() for r in runs):
        for warning in run.get("warnings", []):
            print(f"warning, run {run['name']}: {warning}")
    if skipped:
        print(f"skipped {skipped} smoke tests or unreadable runs")


if __name__ == "__main__":
    main()
