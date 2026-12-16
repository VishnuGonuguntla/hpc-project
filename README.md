# hpc-project

HPC meets AI: we let open-weight language models work as **coding agents** on HPC tasks, and measure how they behave.

## How the pieces fit together

```
 task (C code + tests)            tasks/sum_even/ or tasks/jacobi2d/
        |
 harness (the agent loop)         harness/agent.py
        |   OpenAI-compatible HTTP API
 inference server                 Ollama on the laptop, vLLM on the cluster
        |
 open-weight model                Qwen, Granite, ... from Hugging Face
        |
 hardware                         laptop GPU or cluster GPU
```

Each layer only talks to its neighbour, so you can swap one and keep the rest. Changing from laptop to cluster changes the `--base-url` and the model name, not the code.

| Word | Meaning |
|---|---|
| Model | A file of weights. It only turns input text into output text. |
| Inference server | Program that loads the model on the GPU and answers requests over HTTP. |
| Harness | Program that sends the task to the model, carries out what it asks for, and sends back the result. |
| Agent | Model + harness in a loop. Hugging Face provides the *model*; the harness makes it an agent. |
| Token | Piece of a word. Speed is measured in tokens per second. |
| Context | The most tokens the model can see at once. Older text is lost when it is full. |
| Login / compute node | You log in and prepare on the first; jobs run on the second. |
| Slurm | The cluster's queue. `sbatch` submits a job script. |
| Apptainer | Containers for HPC: one `.sif` file holding a program and everything it needs, no root required. |

## The tasks

Choose one with `--task`. Each folder has a `task.md` (what the agent is told), `starter/`, `reference/` and a test file.

**`sum_even` (easy, default):** complete a small function that adds up the even numbers in an array. Use it to check that a model, server and harness work together.

**`jacobi2d` (hard):** a 2D heat-equation solver. The agent must make it parallel with OpenMP.

- `starter/jacobi.c`: correct but serial code that the agent receives.
- `test_jacobi.c`: checks the results with 1, 2, 4 and 8 threads, then the speed with 4. The harness checks correctness without (`-O0`) and with (`-O2`) compiler optimisation.
- `reference/jacobi.c`: our solution. The agent never sees it.

There are two traps. The time loop cannot be parallel, because each sweep needs the previous one. And `residual` is shared by all threads, so it needs `reduction(max:residual)`; without it, threads overwrite each other's value (a *race condition*).

## Step 1: run an agent on the laptop

Needs Python, gcc and a running Ollama. The default context of Ollama can be too small for long runs; to raise it, quit Ollama and start it with `OLLAMA_CONTEXT_LENGTH=8192`.

```powershell
python harness/agent.py --task sum_even --model qwen3-4b-12k --mode native
```

```powershell
python harness/agent.py --task sum_even --model qwen3-4b-12k --mode text
```

- `native`: the model calls tools (`read_file`, `write_file`, `run_tests`) with JSON, as most harnesses do.
- `text`: the model answers with a code block, and the harness saves and tests it.
- `--repeats 3`: runs it three times. Models are random, so one run proves little.

**Safety:** on the laptop, the C code written by the model is compiled and run directly under your user account. On the cluster it runs in a sandbox container.

## Step 2: look at the behaviour

```powershell
python harness/summarize.py
```

| Column | Meaning |
|---|---|
| solved | Passed all tests |
| correct | Changed the code and the results are right, maybe not fast enough |
| speedup | Serial time / time with 4 threads (`jacobi2d` only) |
| steps | Number of model replies |
| toolerr | Failed tool calls. Our harness: wrong name or arguments. Pi: every error, also a command that fails. |
| lost | Replies that the *server* dropped because it could not parse them |
| cut | Replies that hit the token limit, often while still thinking |
| nudges | Times the harness had to say "continue" |
| ctx | Largest prompt in tokens; compare it with the server's context size |
| tok/s | Output speed |

Outcomes: `solved`, `max_steps` (ran out of steps), `stopped_early` (no usable answer three times), `unstable` (passed once, then failed), `api_error`.

A `-` means that the value was not recorded.

### Runs from the `node` branch

The table also reads the runs that the `node` branch records on the cluster with the Pi agent. Give it one or more folders:

```bash
python3 harness/summarize.py $WORK/void/runs results
```

It uses `manifest.json` (task, model, passed), `llm.jsonl` (every model reply) and `pi.jsonl` (tool calls). The `mode` column then shows `pi`. Runs without a manifest are still running or were killed; they are listed but not counted in `solved`. Runs of the `pipeline` branch work too.

Be careful when you compare Pi with our harness: the prompts and tools differ. `sec` is the time from the first model request to the last reply for Pi, but includes compiling and testing for our harness.

### Files of our own harness

Every run has its own folder in `results/` with `trace.jsonl` (every reply and tool output), `run.json` (the numbers) and the final `jacobi.c`. Read the traces; that is where the behaviour is.

## First results (laptop, RTX 4050 6 GB, Ollama, 16 December 2026)

`sum_even`: qwen3-4b-12k solved it in both modes (first runs: native 3 steps, 186 s; text 1 step, 31 s). With a limit of 2048 tokens per reply, a native run failed: the model was cut off while thinking. The default is now 8192.

`jacobi2d`:

| Model | Mode | Solved | What happened |
|---|---|---|---|
| qwen2.5:7b | native | 0/2 | Wrote code, but every `write_file` reply was lost |
| qwen2.5:7b | text | 0/2 | Code arrived, but with wrong results or compile errors |
| qwen3-4b-12k | native | 0/2 | One run wrote code with a hidden data race, the other never wrote code |
| qwen3-4b-12k | text | 0/2 | One run wrote code with a hidden data race, the other never wrote code |
| qwen2.5:14b | native | stopped by hand after 3 steps | Tool calls worked; first a compile error, then wrong results |

These are very few runs: observations, not conclusions.

1. **A failure can come from the server, not the model.** In native mode the 7B model put raw line breaks inside JSON. Ollama could not parse that and returned an empty reply without an error. We only noticed because tokens had been counted.
2. **Same conceptual mistake in both Qwen2.5 models:** they parallelised the time loop.
3. **Size has a price.** The 14B model does not fit in 6 GB of GPU memory, so 59% ran on the CPU and writing the code took 4 to 5 minutes per step.
4. **The 4B "thinking" model runs out of tokens.** 11 of its 16 replies hit the 8192-token limit while it was still reasoning, so they contained no answer.
5. **Passing tests do not prove that parallel code is correct.** One 4B run first counted as solved (1.66x). Its inner loop variable `j` was shared between threads, which is a data race. With `-O2` the compiler hid it; with `-O0` the results were wrong. The tests now check both, and the saved runs were scored again. The agents themselves had worked with the older test and task text.

`qwen3-4b-12k` is Ollama's `qwen3:4b` with a larger context. To create it, put `FROM qwen3:4b` and `PARAMETER num_ctx 12288` on two lines in a file called `Modelfile`, then run `ollama create qwen3-4b-12k -f Modelfile`. It is not the same version as `Qwen/Qwen3-4B` in `cluster/models.txt`.

## Step 3: run on the cluster

Not yet tested on a real cluster. First check what yours offers:

```bash
sinfo -o "%P %G %l"        # partitions, GPUs, time limits
apptainer --version        # some clusters need: module load apptainer
```

Copy the repository to the cluster, and from its top folder run, on the login node:

```bash
export STORE=/path/to/your/scratch/hpc-agents    # about 50 GB free
bash cluster/setup.sh                            # once: containers and models
sbatch cluster/run_agents.sbatch                 # submit the job
squeue --me                                      # is it running?
```

Output goes to `slurm-<job id>.out` and `results/job-<job id>/`.

| File | What it does |
|---|---|
| `cluster/models.txt` | The Hugging Face models to compare. Add a line to add a model. |
| `cluster/setup.sh` | Downloads containers and models. Separate, because compute nodes often have no internet. |
| `cluster/agent.def` | Recipe for the sandbox container (gcc and Python only). |
| `cluster/run_agents.sbatch` | For each model: starts vLLM, runs the agents, stops vLLM. |

Two containers, because they need different rights: the server gets the GPU, while the agent, which runs unreviewed code, gets no GPU and cannot see your home directory.

If it fails:

- *Invalid partition / account*: add `--partition=...` or `--account=...` to `sbatch`.
- *CUDA or driver error in the vLLM log*: the node's driver is too old for this vLLM version; choose an older one in `setup.sh`.
- *Out of memory*: remove the largest model, or lower `--max-model-len`.
- *Many lost or unusable replies in native mode only*: wrong `--tool-call-parser` for that model.
