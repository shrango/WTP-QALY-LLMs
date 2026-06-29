#!/usr/bin/env bash
# ==============================================================================
# eval_deepseek.sh — Run the Shiroiwa WTP experiment using DeepSeek LLM
#
# Usage:
#   1. Replace sk-xxx with your real DeepSeek API key, or set the env var:
#        export DEEPSEEK_API_KEY="sk-..."
#      and remove the --api-key line below.
#   2. Run from the project root:
#        bash scripts/eval_deepseek.sh
#
# Outputs (saved to logs/):
#   Files are auto-suffixed based on --survey-year / --no-survey-context:
#     --survey-year 2008  (default)  →  *_y2008.jsonl / *_y2008.csv / ...
#     --survey-year 2024             →  *_y2024.jsonl / *_y2024.csv / ...
#     --no-survey-context            →  *_nocontext.jsonl / *_nocontext.csv / ...
#
#   For the default (year=2008):
#   - deepseek_calls_y2008.jsonl   : raw LLM input/output for every call (JSONL)
#   - deepseek_summary_y2008.txt   : statistical summary (Turnbull + Weibull)
#   - deepseek_results_y2008.csv   : per-respondent detailed data
#
# Notes:
#   - Default: 1000 personas from the pre-generated CSV, sequential execution.
#   - Add  --concurrency N  to speed up with parallel requests.
#   - Add  --max-agents N   to cap the number of agents (useful for dry runs).
#   - Remove --log to skip saving raw LLM I/O.
#   - Change --survey-year to a different year, or use --no-survey-context to
#     remove the year/price-context block from the prompt entirely.
# ==============================================================================
set -euo pipefail

# cd to project root (one level up from scripts/)
cd "$(dirname "$0")/.."

LOG_DIR="logs"
mkdir -p "$LOG_DIR"

YEAR=2008
# Survey year: change to e.g. 2024, or replace with --no-survey-context

python America.py --provider deepseek \
    --api-key sk-xxx \
    --survey-year $YEAR \
    --log "$LOG_DIR/deepseek_calls_$YEAR.jsonl" \
    --summary-txt "$LOG_DIR/deepseek_summary_$YEAR.txt" \
    --csv "$LOG_DIR/deepseek_results_$YEAR.csv"
