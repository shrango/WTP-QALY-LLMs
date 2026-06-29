#!/usr/bin/env bash
# ==============================================================================
# eval_olmo_think.sh — Run WTP experiment using local Olmo-3.1-32B-Think
#
# Prerequisites:
#   1. Start the vLLM server first:
#        bash scripts/start_vllm_server.sh think
#   2. Wait until the server prints "Uvicorn running on ..." before running this.
#
# Usage:
#   bash scripts/eval_olmo_think.sh [YEAR] [PORT]
#   Default YEAR=2008, PORT=8000. Use "nocontext" to disable survey context.
#
# Examples:
#   bash scripts/eval_olmo_think.sh              # year=2008, port=8000
#   bash scripts/eval_olmo_think.sh 2024          # year=2024, port=8000
#   bash scripts/eval_olmo_think.sh 2008 8001     # year=2008, port=8001
#   bash scripts/eval_olmo_think.sh nocontext     # no survey context
#
# Notes:
#   - Think model generates <think>...</think> reasoning before the answer.
#   - max_completion_tokens is set higher (8192) to accommodate thinking tokens.
#   - Temperature 0.6 and top_p 0.95 are recommended by the model card.
# ==============================================================================
set -euo pipefail

cd "$(dirname "$0")/.."

LOG_DIR="logs"
mkdir -p "$LOG_DIR"

YEAR="${1:-2008}"
PORT="${2:-8000}"
MODEL="allenai/Olmo-3.1-32B-Think"
PREFIX="olmo_think"

if [ "$YEAR" = "nocontext" ]; then
    YEAR_FLAG="--no-survey-context"
    FILE_SUFFIX="nocontext"
else
    YEAR_FLAG="--survey-year $YEAR"
    FILE_SUFFIX="$YEAR"
fi

echo "Running experiment with Olmo-3.1-32B-Think (local vLLM)"
echo "API endpoint: http://localhost:${PORT}/v1"
echo "Year setting: $FILE_SUFFIX"
echo ""

export OPENAI_MAX_COMPLETION_TOKENS=3000
export OPENAI_TEMPERATURE=0.6
export OPENAI_TOP_P=0.95

python America.py --provider vllm-think \
    --model "$MODEL" \
    --api-base "http://localhost:${PORT}/v1" \
    $YEAR_FLAG \
    --concurrency 4 \
    --log "$LOG_DIR/${PREFIX}_calls_${FILE_SUFFIX}.jsonl" \
    --summary-txt "$LOG_DIR/${PREFIX}_summary_${FILE_SUFFIX}.txt" \
    --csv "$LOG_DIR/${PREFIX}_results_${FILE_SUFFIX}.csv"
