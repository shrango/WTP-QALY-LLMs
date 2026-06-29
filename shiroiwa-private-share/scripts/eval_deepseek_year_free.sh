#!/usr/bin/env bash
# ==============================================================================
# eval_deepseek_year_free.sh — Run experiment WITHOUT survey-context (no year)
#
# Usage:
#   1. Replace sk-xxx with your real DeepSeek API key, or set the env var:
#        export DEEPSEEK_API_KEY="sk-..."
#      and remove the --api-key line below.
#   2. Run from the project root:
#        bash scripts/eval_deepseek_year_free.sh
#
# Outputs (saved to logs/):
#   - deepseek_calls_nocontext.jsonl   : raw LLM input/output (JSONL)
#   - deepseek_summary_nocontext.txt   : statistical summary (Turnbull + Weibull)
#   - deepseek_results_nocontext.csv   : per-respondent detailed data
#
# Notes:
#   - --no-survey-context removes the "Survey context" block from the prompt,
#     so the LLM will NOT be told a specific year or price context.
#   - Default: 1000 personas from the pre-generated CSV, sequential execution.
#   - Add  --concurrency N  to speed up with parallel requests.
#   - Add  --max-agents N   to cap the number of agents (useful for dry runs).
#   - Remove --log to skip saving raw LLM I/O.
# ==============================================================================
set -euo pipefail

# cd to project root (one level up from scripts/)
cd "$(dirname "$0")/.."

LOG_DIR="logs"
mkdir -p "$LOG_DIR"

python America.py --provider deepseek \
    --api-key sk-xxx \
    --no-survey-context \
    --log "$LOG_DIR/deepseek_calls_noyear.jsonl" \
    --summary-txt "$LOG_DIR/deepseek_summary_noyear.txt" \
    --csv "$LOG_DIR/deepseek_results_noyear.csv"
