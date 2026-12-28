#!/usr/bin/env python3
"""Download the models in config/laptop-models.txt from Hugging Face, each pinned to one commit.

    python3 scripts/pull_models.py                    # all models; already downloaded ones are skipped
    python3 scripts/pull_models.py tinyllama-1.1b     # only this one
    python3 scripts/pull_models.py --update           # move "latest" models to the newest commit
    python3 scripts/pull_models.py --list             # what is pinned and downloaded

The files go to the normal Hugging Face cache (~/.cache/huggingface, or $HF_HOME), where vLLM
finds them by id. config/laptop-models.lock records name, id, commit and size; bench.sh reads it, so
vLLM serves exactly that commit and never downloads during a run. Commit models.lock: with it,
everyone who runs this script gets the same weights. It holds no paths, so it fits any machine.

Why pin: a repo on Hugging Face can change under the same name (new weights, a new chat
template). Without the commit, two runs of "the same model" are not comparable.

`bash setup.sh laptop` runs this with the paths of .env/paths.env. Downloads run with the `hf` tool
in vllm-cpu.sif or vllm-gpu.sif ($SIF_DIR, default ~/sif), so nothing has to be installed. Gated models (e.g. Llama) need: export HF_TOKEN=<your token>.
Standard library only.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

CONFIG = Path(__file__).resolve().parent.parent / "config"
MODELS, LOCK = CONFIG / "laptop-models.txt", CONFIG / "laptop-models.lock"
SIF_DIR = Path(os.environ.get("SIF_DIR", Path.home() / "sif"))
HF_HOME = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))


def read_models():
    models = {}
    for n, line in enumerate(MODELS.read_text().splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 4:
            sys.exit(f"{MODELS}:{n}: expected 4 columns (name, id, revision, context), got {parts}")
        name, repo, revision, context = parts
        models[name] = {"id": repo, "revision": revision, "context": int(context)}
    return models


def read_lock():
    return json.loads(LOCK.read_text()) if LOCK.exists() else {}


def newest_commit(repo):
    """The repo's current commit, from the Hugging Face API."""
    req = urllib.request.Request(f"https://huggingface.co/api/models/{repo}")
    if os.environ.get("HF_TOKEN"):
        req.add_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)["sha"]
    except urllib.error.HTTPError as err:
        hint = " (gated or private: export HF_TOKEN=...)" if err.code in (401, 403) else ""
        sys.exit(f"{repo}: Hugging Face answered HTTP {err.code}{hint}")


def snapshot_dir(repo, commit):
    return HF_HOME / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / commit


def size_bytes(path):
    # snapshots hold links into blobs/: count the files they point to
    return sum(p.resolve().stat().st_size for p in path.rglob("*") if p.is_file())


def pull(name, model, lock, update):
    if model["revision"] != "latest":
        commit = model["revision"]                     # pinned in models.txt
    elif name in lock and lock[name]["id"] == model["id"] and not update:
        commit = lock[name]["revision"]                # pinned at an earlier pull
    else:
        commit = newest_commit(model["id"])
    snap = snapshot_dir(model["id"], commit)
    if (snap / "config.json").exists() and name in lock and lock[name]["revision"] == commit:
        print(f"{name}: already there ({commit[:12]})")
        return
    print(f"{name}: downloading {model['id']} at {commit[:12]} ...", flush=True)
    sif = next((s for s in (SIF_DIR / "vllm-cpu.sif", SIF_DIR / "vllm-gpu.sif") if s.exists()), None)
    if not sif:
        sys.exit(f"no vllm-cpu.sif or vllm-gpu.sif in {SIF_DIR}: run `bash setup.sh laptop` or set SIF_DIR")
    HF_HOME.mkdir(parents=True, exist_ok=True)     # --bind: it may be outside the home folder
    # only what vLLM needs: safetensors weights, config, tokenizer (not .bin/.pth/.gguf copies)
    include = [arg for pattern in ("*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken", "*.py")
               for arg in ("--include", pattern)]
    rc = subprocess.run(["apptainer", "exec", "--userns", "--bind", str(HF_HOME), "--env", f"HF_HOME={HF_HOME}",
                         str(sif), "hf", "download", model["id"],
                         "--revision", commit, *include]).returncode
    if rc != 0 or not (snap / "config.json").exists():
        sys.exit(f"{name}: download failed (exit code {rc})")
    lock[name] = {"id": model["id"], "revision": commit, "context": model["context"],
                  "bytes": size_bytes(snap),
                  "pulled": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    LOCK.write_text(json.dumps(lock, indent=2) + "\n")
    print(f"{name}: done, {lock[name]['bytes'] / 1e9:.2f} GB")


def show(models, lock):
    print(f"{'name':<16} {'Hugging Face id':<38} {'commit':<12} {'GB':>6}  state")
    for name, model in models.items():
        entry = lock.get(name)
        if not entry:
            print(f"{name:<16} {model['id']:<38} {'-':<12} {'-':>6}  not downloaded")
            continue
        there = (snapshot_dir(entry["id"], entry["revision"]) / "config.json").exists()
        print(f"{name:<16} {model['id']:<38} {entry['revision'][:12]:<12} "
              f"{entry['bytes'] / 1e9:>6.2f}  {'ok' if there else 'MISSING on disk: pull again'}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("names", nargs="*", help="models from config/laptop-models.txt (default: all)")
    p.add_argument("--update", action="store_true", help='move "latest" models to the newest commit')
    p.add_argument("--list", action="store_true", help="show what is pinned and downloaded")
    args = p.parse_args()
    models, lock = read_models(), read_lock()
    if args.list:
        return show(models, lock)
    unknown = [n for n in args.names if n not in models]
    if unknown:
        sys.exit(f"not in {MODELS.name}: {unknown}; known: {list(models)}")
    for name in args.names or models:
        pull(name, models[name], lock, args.update)


if __name__ == "__main__":
    main()
