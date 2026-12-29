#!/bin/bash
# Provision a local, disposable comparison environment alongside the project interpreter.
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD/.venv/public-bench"
python="$PWD/.venv/bin/python"
mkdir -p "$root"
command -v ollama >/dev/null || { echo 'Install Ollama first.' >&2; exit 1; }
revision=c1899de289a04d12100db370d81485cdf75e47ca
checkpoint=$("$python" -c 'from huggingface_hub import snapshot_download
import sys
print(snapshot_download("Qwen/Qwen3-0.6B", revision=sys.argv[1],
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"]))' "$revision")
printf '%s\n' "$checkpoint" > "$root/checkpoint"
if [[ ! -d "$root/packages/mlx_lm" ]]; then
    "$python" -m pip install --target "$root/packages" --only-binary=:all: --no-deps \
        mlx==0.33.0 mlx-metal==0.33.0 mlx-lm==0.32.2 sentencepiece==0.2.3 protobuf==7.37.1
fi
export PYTHONPATH="$root/packages"
export HF_HUB_OFFLINE=1
if [[ ! -d "$root/mlx" ]]; then
    "$python" -m mlx_lm.convert --hf-path "$checkpoint" --mlx-path "$root/mlx" --dtype float16
fi
source_dir="$root/llama.cpp-b6500"
if [[ ! -d "$source_dir" ]]; then
    if [[ ! -f "$root/llama.tar.gz" ]]; then
        curl -fLsS https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b6500 -o "$root/llama.tar.gz"
    fi
    (cd "$root" && echo 'f2a188b194f25178460eecda7a7619b34d0b53421588faa2e6f0287a96674f28  llama.tar.gz' | shasum -a 256 -c -)
    tar -xzf "$root/llama.tar.gz" -C "$root"
fi
cmake -S "$source_dir" -B "$source_dir/build" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_METAL=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build "$source_dir/build" --target llama-server -j 6
if [[ ! -f "$root/qwen.gguf" ]]; then
    "$python" -m pip install --target "$root/converter" --only-binary=:all: mistral-common==1.8.5
    PYTHONPATH="$root/packages:$root/converter" "$python" "$source_dir/convert_hf_to_gguf.py" \
        "$checkpoint" --outfile "$root/qwen.gguf" --outtype f16
fi
