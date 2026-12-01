#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source /usr/local/Ascend/cann-9.0.0/set_env.sh
source .venv/bin/activate
export ASCEND_RT_VISIBLE_DEVICES="$1" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$PWD/python:$PWD/tokenspeed-kernel/python:$PWD/tokenspeed-kernel-npu/python"
dst=$2
mkdir -p "$dst"
for model in 0.8B 4B 9B 27B; do
  for tier in device host; do
    extra=()
    if [[ $model == 0.8B && $tier == host ]]; then extra+=(--soak); fi
    python examples/homework4/replay.py "models/Qwen3.5-$model" "$tier" "$dst/$model-$tier.jsonl" "${extra[@]}" >"$dst/$model-$tier.log" 2>&1
  done
done
for model in 0.8B 4B; do
  python examples/homework4/replay.py "models/Qwen3.5-$model" device "$dst/$model-prime.jsonl" --prime >"$dst/$model-prime.log" 2>&1
done
for model in 0.8B 4B 9B 27B; do
  python examples/homework4/replay.py "models/Qwen3.5-$model" host "$dst/$model-quality.jsonl" --quality-only >"$dst/$model-quality.log" 2>&1
done
for model in 0.8B 4B 9B 27B; do
  python examples/homework4/replay.py "models/Qwen3.5-$model" device "$dst/$model-quality-base.jsonl" --quality-only >"$dst/$model-quality-base.log" 2>&1
done
