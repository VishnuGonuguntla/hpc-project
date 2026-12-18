"""Fake Pi for slurm/test_jobs.py: two streamed requests to the proxy (FAKE_TOOL_S apart), then solves hello-edit."""
import json, os, sys, time, urllib.request
cfg = json.load(open(os.path.join(os.environ["PI_CODING_AGENT_DIR"], "models.json")))["providers"]["void"]
chat = "--mode" not in sys.argv
for turn in range(2):
    req = urllib.request.Request(cfg["baseUrl"] + "/chat/completions", method="POST",
        data=json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "x" * 400 * (turn + 1)}]}).encode(),
        headers={"Authorization": "Bearer " + cfg["apiKey"], "Content-Type": "application/json"})
    urllib.request.urlopen(req).read()
    time.sleep(float(os.environ.get("FAKE_TOOL_S", "0.3")))
open("hello.txt", "w").write("Hello from the sandbox.\nstatus: done\n")
print(json.dumps({"type": "agent_end", "chat": chat}))
