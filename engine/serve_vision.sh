#!/usr/bin/env bash
# Run on the GPU host with a local NVIDIA Qwen3.8-27B-NVFP4 checkpoint.
set -euo pipefail
model_dir=$(realpath "${1:?provide the checkpoint directory}")
test -f "$model_dir/model.safetensors.index.json"
docker run -d --name realizer-vision --gpus "device=${GPU:-0}" --shm-size=4g \
  -p 127.0.0.1:18084:8000 -v "$model_dir:/model:ro" \
  -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  "${VLLM_IMAGE:-vllm/vllm-openai:v0.34.0}" /model \
  --served-model-name realizer-vision --max-model-len 16384 --max-num-seqs 2 \
  --gpu-memory-utilization 0.45 --enforce-eager --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking":false}' --generation-config vllm
