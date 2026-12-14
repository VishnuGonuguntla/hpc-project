### setup llama.cpp

first clone the official llama.cpp repo and store it in directory llama.cpp:
```bash
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
```

go into the cloned repo directory and build it:
```bash
cd ~/llama.cpp
cmake -S ~/llama.cpp -B /tmp/$USER/llama-build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build /tmp/$USER/llama-build --config Release -j --target llama-server
```

-DCMAKE_CUDA_ARCHITECTURES=<75 = RTX 20xx; A100 = 80, A40 = 86, H100 = 90>

### run llama.cpp

```bash
/tmp/$USER/llama-build/bin/llama-server -hf Qwen/Qwen3-4B-GGUF:Q4_K_M -ngl 99 --port 8000 --metrics --parallel 4 -c 16384
```

### run launch_llama.sh

starts the llama.cpp inference server (not inside an apptainer).
run from repo root.

```bash
LLAMA_SERVER=/tmp/$USER/llama-build/bin/llama-server \
MODEL=Qwen/Qwen3-4B-GGUF:Q4_K_M \
OUT_DIR=./run \
scripts/launch_llama.sh -- -ngl 99 --parallel 4 -c 16384
```

### configure model directory

configure the directory the models should be stored in with HF_HOME.

```bash
export HF_HOME=/tmp/$USER/hf
```

