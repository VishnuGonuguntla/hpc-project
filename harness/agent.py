"""A small coding agent: an LLM in a loop with three tools.

    1. Send the conversation to the model.
    2. The model asks for a tool (read_file, write_file or run_tests).
    3. We run the tool and add its output to the conversation. Back to 1.

Works with any OpenAI-compatible server (Ollama, vLLM, llama.cpp, SGLang).
Needs only the Python standard library and gcc.

    python harness/agent.py --task sum_even --model qwen3-4b-12k

Two modes decide how the model hands over its code:
    native  the model makes JSON tool calls, which the server has to parse
    text    the model writes a ```c block; we save it and run the tests for it
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_NUDGES = 2           # how often we push a model that stops too early

SYSTEM = (
    "You are a coding agent for C programs. Work only through the tools. "
    "First read the file, then write the complete new version of it, then run the tests. "
    "If a test fails, use the error message to fix the code and test again. "
    "You are finished only when run_tests reports PASS all tests."
)

SYSTEM_TEXT = (
    "You are a coding agent for C programs. "
    "Always answer with the complete new version of the file in one ```c code block. "
    "The file is then saved and tested automatically, and you get the test output. "
    "If a test fails, use the error message to fix the code and answer with the complete file again."
)
CODE_BLOCK = re.compile(r"```[ \t]*(?:c|C|cpp)?[ \t]*\r?\n(.*?)```", re.DOTALL)


def tool(name, description, properties=None):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {},
                       "required": list(properties or {})}}}


TOOLS = [
    tool("read_file", "Return the current content of the source file."),
    tool("write_file", "Replace the whole source file with new content.",
         {"content": {"type": "string", "description": "The complete new source file"}}),
    tool("run_tests", "Compile the source file and run the tests."),
]


def source_name(task):
    """Name of the task's C file: the only file the agent may read or write."""
    return next((task / "starter").glob("*.c")).name


def headline(output):
    """The most informative line of a tool output, for the progress display."""
    lines = output.strip().splitlines() or [""]
    line = next((x for x in lines if "error:" in x or "FAIL" in x), lines[-1])
    return line[max(line.find("error:"), 0):][:110]


def build_and_run(work, task, level, *test_args):
    """Compile with one optimisation level and run the tests. Returns (passed, output)."""
    exe = work / "test.exe"
    exe.unlink(missing_ok=True)
    try:
        build = subprocess.run(
            ["gcc", level, "-fopenmp", str(work / source_name(task)), str(next(task.glob("test_*.c"))),
             "-o", str(exe), "-lm"],
            capture_output=True, text=True, errors="replace", timeout=60)
        if build.returncode != 0:
            return False, "COMPILE ERROR\n" + build.stderr[:1500]
        run = subprocess.run([str(exe), *test_args], capture_output=True, text=True,
                             errors="replace", timeout=60)
    except subprocess.TimeoutExpired:
        return False, "FAIL timeout: the program took more than 60 seconds"
    output = run.stdout[-1500:]
    if run.returncode != 0 and "FAIL" not in output:
        output += f"\nFAIL the program crashed (exit code {run.returncode})"
    return run.returncode == 0, output


def run_tests(work, task):
    """Run all tests. Returns (passed, output shown to the agent).

    Correctness is checked without optimisation first: -O2 can hide a data race
    by keeping a shared variable in a register, so wrong code would pass.
    """
    passed, output = build_and_run(work, task, "-O0", "correctness")
    if not passed:
        return False, "Compiled with -O0:\n" + output
    passed, output = build_and_run(work, task, "-O2")
    return passed and "PASS all tests" in output, "Compiled with -O2:\n" + output


def call_tool(name, raw_args, work, task):
    """Run one tool. Returns (valid call?, tests passed?, output)."""
    try:
        args = json.loads(raw_args or "{}")
    except json.JSONDecodeError as err:
        return False, False, f"ERROR: the arguments are not valid JSON: {err}"
    if name == "read_file":
        return True, False, (work / source_name(task)).read_text(encoding="utf-8")
    if name == "write_file":
        content = args.get("content") if isinstance(args, dict) else None
        if not isinstance(content, str) or not content.strip():
            return False, False, "ERROR: write_file needs a non-empty text argument 'content'"
        (work / source_name(task)).write_text(content, encoding="utf-8")
        return True, False, f"OK, wrote {len(content)} characters. Now call run_tests."
    if name == "run_tests":
        passed, output = run_tests(work, task)
        return True, passed, output
    return False, False, f"ERROR: there is no tool called {name!r}"


def ask_model(args, messages, seed):
    body = {"model": args.model, "messages": messages,
            "temperature": args.temperature, "seed": seed, "max_tokens": args.max_tokens}
    if args.mode == "native":
        body["tools"] = TOOLS
    request = urllib.request.Request(
        args.base_url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json",
         "Authorization": "Bearer " + os.environ.get("OPENAI_API_KEY", "none")})
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            return json.load(response)
    except urllib.error.HTTPError as err:     # show the server's explanation
        raise RuntimeError(f"HTTP {err.code}: {err.read().decode(errors='replace')[:500]}")


def run_agent(args, task, work, seed):
    work.mkdir(parents=True)
    shutil.copy(task / "starter" / source_name(task), work / source_name(task))
    prompt = (task / "task.md").read_text(encoding="utf-8")
    if args.mode == "text":
        prompt += f"\nCurrent {source_name(task)}:\n```c\n{(work / source_name(task)).read_text(encoding='utf-8')}```\n"
    messages = [{"role": "system", "content": SYSTEM if args.mode == "native" else SYSTEM_TEXT},
                {"role": "user", "content": prompt}]
    stats = {"model": args.model, "mode": args.mode, "task": args.task, "seed": seed, "outcome": "max_steps",
             "steps": 0, "tool_calls": {}, "invalid_calls": 0, "lost_replies": 0, "nudges": 0,
             "test_runs": 0, "max_prompt_tokens": 0, "output_tokens": 0, "llm_seconds": 0.0}
    start = time.time()

    # trace.jsonl is the full story of the run: one JSON object per line.
    with open(work / "trace.jsonl", "w", encoding="utf-8") as trace:
        def log(kind, **data):
            trace.write(json.dumps({"t": round(time.time() - start, 2), "kind": kind, **data}) + "\n")
            trace.flush()

        for step in range(1, args.max_steps + 1):
            t0 = time.time()
            try:
                reply = ask_model(args, messages, seed)
            except (OSError, RuntimeError, ValueError) as err:
                stats["outcome"] = "api_error"
                log("error", message=str(err))
                print(f"  API error: {err}")
                break
            seconds = time.time() - t0
            choice, usage = reply["choices"][0], reply.get("usage") or {}
            message = choice["message"]
            text, calls = message.get("content") or "", message.get("tool_calls") or []
            reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
            stats["steps"] = step
            stats["llm_seconds"] += seconds
            stats["max_prompt_tokens"] = max(stats["max_prompt_tokens"], usage.get("prompt_tokens", 0))
            stats["output_tokens"] += usage.get("completion_tokens", 0)
            log("model", step=step, seconds=round(seconds, 2), usage=usage,
                finish_reason=choice.get("finish_reason"), text=text, reasoning=reasoning,
                tool_calls=calls)
            # Tokens were generated but nothing arrived: the server dropped a reply
            # it could not parse. That is not the same as a silent model.
            if not (text or calls or reasoning) and usage.get("completion_tokens", 0) > 5:
                stats["lost_replies"] += 1
                print(f"  step {step}: LOST REPLY, server dropped {usage['completion_tokens']} tokens")
            messages.append({"role": "assistant", "content": text,
                             **({"tool_calls": calls} if calls else {})})

            if args.mode == "text":
                blocks = CODE_BLOCK.findall(text)
                if blocks:
                    (work / source_name(task)).write_text(blocks[-1], encoding="utf-8")
                    passed, output = run_tests(work, task)
                    stats["test_runs"] += 1
                    log("tool", step=step, name="save_and_test", valid=True, output=output)
                    print(f"  step {step}: save_and_test ({seconds:.1f}s) "
                          f"{headline(output)}")
                    if passed:
                        break
                    messages.append({"role": "user", "content": "Test output:\n" + output +
                                     "\nFix the problem and answer with the complete file."})
                    continue

            if not calls:          # it only talked: gave up, or wrote the call as plain text
                print(f"  step {step}: no usable answer ({seconds:.1f}s)")
                if stats["nudges"] == MAX_NUDGES:
                    stats["outcome"] = "stopped_early"
                    break
                stats["nudges"] += 1
                messages.append({"role": "user", "content":
                                 "The tests have not passed yet. " +
                                 ("Continue with a real tool call; code in a chat message is not saved."
                                  if args.mode == "native" else
                                  "Answer with the complete file in one ```c code block.")})
                continue

            passed = False
            for call in calls:
                name = call["function"]["name"]
                valid, passed, output = call_tool(name, call["function"].get("arguments"), work, task)
                stats["tool_calls"][name] = stats["tool_calls"].get(name, 0) + 1
                stats["invalid_calls"] += not valid
                stats["test_runs"] += name == "run_tests"
                log("tool", step=step, name=name, valid=valid, output=output)
                first = headline(output)
                print(f"  step {step}: {name} ({seconds:.1f}s) {first if name != 'read_file' else ''}")
                messages.append({"role": "tool", "tool_call_id": call.get("id", name), "content": output})
                if passed:
                    break
            if passed:
                break

        # Never trust the agent's own claim: test the final file once more.
        passed, output = run_tests(work, task)
        log("final_test", passed=passed, output=output)

    # The starter file is already correct (only slow), so an untouched file
    # must not count as a solution.
    changed = (work / source_name(task)).read_text(encoding="utf-8") != \
        (task / "starter" / source_name(task)).read_text(encoding="utf-8")
    passed = passed and changed
    if passed:
        stats["outcome"] = "solved"
    elif stats["outcome"] == "max_steps" and stats["steps"] < args.max_steps:
        stats["outcome"] = "unstable"       # passed once, failed the second time
    speedup = re.search(r"SPEEDUP ([\d.]+)", output)
    stats.update(passed=passed, changed=changed,
                 correct=changed and "PASS correctness" in output,
                 speedup=float(speedup.group(1)) if changed and speedup else None,
                 final_output=output, llm_seconds=round(stats["llm_seconds"], 1),
                 total_seconds=round(time.time() - start, 1))
    (work / "run.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main():
    p = argparse.ArgumentParser(description="Run an LLM agent on an HPC task")
    p.add_argument("--model", required=True, help="model name as the server knows it")
    p.add_argument("--base-url", default="http://localhost:11434/v1", help="default: local Ollama")
    p.add_argument("--task", default="sum_even",
                   help="folder name in tasks/: sum_even (easy) or jacobi2d (hard)")
    p.add_argument("--mode", choices=["native", "text"], default="native")
    p.add_argument("--repeats", type=int, default=1, help="LLMs are random: repeat to see how much")
    p.add_argument("--max-steps", type=int, default=12)
    p.add_argument("--max-tokens", type=int, default=8192,
                   help="limit for one model reply; thinking models need a lot")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--out", type=Path, default=ROOT / "results")
    args = p.parse_args()

    task = ROOT / "tasks" / args.task
    if not (task / "task.md").is_file():
        p.error(f"there is no task {args.task!r} in {ROOT / 'tasks'}")
    safe_name = re.sub(r"[^\w.-]+", "_", args.model)
    for seed in range(1, args.repeats + 1):
        work = args.out.resolve() / f"{time.strftime('%Y%m%d-%H%M%S')}_{args.task}_{safe_name}_{args.mode}_s{seed}"
        print(f"{args.task}: {args.model} [{args.mode}] run {seed}/{args.repeats} -> {work}")
        stats = run_agent(args, task, work, seed)
        print(f"  => {stats['outcome']}, speedup {stats['speedup']}, "
              f"{stats['steps']} steps, {stats['total_seconds']}s")


if __name__ == "__main__":
    main()
