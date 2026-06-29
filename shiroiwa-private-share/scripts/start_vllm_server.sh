#!/usr/bin/env bash
# ==============================================================================
# start_vllm_server.sh — Launch a vLLM OpenAI-compatible API server
#
# Usage:
#   bash scripts/start_vllm_server.sh [instruct|think]
#   bash scripts/start_vllm_server.sh instruct
#
# Arguments:
#   instruct  (default) — serve allenai/Olmo-3.1-32B-Instruct
#   think               — serve allenai/Olmo-3.1-32B-Think
#
# Prerequisites:
#   pip install vllm>=0.8.0
#
# The server listens on http://localhost:8000 with OpenAI-compatible endpoints.
# 4x A100 80GB: uses tensor parallelism across all GPUs.
# ==============================================================================
set -euo pipefail

VARIANT="${1:-instruct}"

case "$VARIANT" in
    instruct)
        MODEL="allenai/Olmo-3.1-32B-Instruct"
        MAX_MODEL_LEN=4096
        ;;
    think)
        MODEL="allenai/Olmo-3.1-32B-Think"
        MAX_MODEL_LEN=4096
        ;;
    *)
        echo "Unknown variant: $VARIANT (use 'instruct' or 'think')"
        exit 1
        ;;
esac

NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l)
if [ "$NUM_GPUS" -eq 0 ]; then
    echo "No GPU detected. vLLM requires at least one GPU."
    exit 1
fi

echo "============================================"
echo " Model        : $MODEL"
echo " GPUs         : $NUM_GPUS (tensor parallel)"
echo " Max model len: $MAX_MODEL_LEN"
echo " Port         : 8000"
echo "============================================"

python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --tensor-parallel-size "$NUM_GPUS" \
    --dtype bfloat16 \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization 0.90 \
    --host 0.0.0.0 \
    --port 8000 \
    --api-key EMPTY \
    --trust-remote-code &
