#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD/.venv/public-bench"
[[ -f "$root/checkpoint" ]] || { echo 'Run bash examples/prepare_public.sh first.' >&2; exit 1; }
export PYTHONPATH="$root/packages"
export HF_HUB_OFFLINE=1
output="${1:-$root/run-$(date -u +%Y%m%dT%H%M%SZ).json}"
if [[ $# -gt 0 ]]; then shift; fi
.venv/bin/python examples/benchmark_public.py --checkpoint "$(cat "$root/checkpoint")" \
    --mlx-path "$root/mlx" --gguf "$root/qwen.gguf" --llama-build b6500 \
    --llama-server "$root/llama.cpp-b6500/build/bin/llama-server" --output "$output" "$@"
.venv/bin/python examples/report_public.py "$output"
echo "Saved $output"
