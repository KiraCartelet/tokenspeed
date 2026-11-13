#!/usr/bin/env bash
set -eo pipefail
# MODEL_SIZE TP DEVICES MODE HOST_RATIO DEVICE_TOKENS LENGTH SUITE TAG
size=$1; tp=$2; devices=$3; mode=$4; ratio=$5; capacity=$6; length=$7; suite=$8; tag=$9
cd "$(dirname "$0")/../.."
source /usr/local/Ascend/cann-9.0.0/set_env.sh
source .venv/bin/activate
set -u
export ASCEND_RT_VISIBLE_DEVICES="$devices" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$PWD/python:$PWD/tokenspeed-kernel/python:$PWD/tokenspeed-kernel-npu/python"
export HW3_OBSERVE="$PWD/artifacts/hw3/$tag-observe"
mkdir -p artifacts/hw3
python examples/homework3/benchmark.py --model "models/Qwen3.5-$size" --tp "$tp" \
  --mode "$mode" --host-ratio "$ratio" --device-tokens "$capacity" --length "$length" \
  --suite "$suite" --output "artifacts/hw3/$tag.jsonl"
