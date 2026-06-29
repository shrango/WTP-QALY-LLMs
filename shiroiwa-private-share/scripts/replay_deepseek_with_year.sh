#!/usr/bin/env bash
# ==============================================================================
# replay_deepseek_with_year.sh — Replay results from a with-year log file
#
# This script does NOT call the LLM. It reconstructs respondent data from
# a previously saved log file and re-runs the statistical analysis.
#
# Usage:
#   1. Make sure you have a log file (e.g. from eval_deepseek_with_year.sh).
#   2. Run from the project root:
#        bash scripts/replay_deepseek_with_year.sh
#      or specify a custom log file and year:
#        bash scripts/replay_deepseek_with_year.sh 2024
#        bash scripts/replay_deepseek_with_year.sh 2024 path/to/log.jsonl
#
# Outputs (saved to logs/):
#   - deepseek_replay_summary_y<YEAR>.txt : statistical summary
#   - deepseek_replay_results_y<YEAR>.csv : per-respondent detailed data
#
# Notes:
#   - No API key needed — everything is read from the log file.
#   - The --survey-year flag here only affects the output filename suffix
#     (prompts are not re-generated in replay mode).
# ==============================================================================
set -euo pipefail

# cd to project root (one level up from scripts/)
cd "$(dirname "$0")/.."

LOG_DIR="logs"
YEAR=2008
LOG_FILE="${2:-$LOG_DIR/deepseek_calls_y${YEAR}.jsonl}"

if [ ! -f "$LOG_FILE" ]; then
    echo "Error: Log file not found: $LOG_FILE"
    echo "Usage: bash scripts/replay_deepseek_with_year.sh [YEAR] [path/to/log.jsonl]"
    exit 1
fi

mkdir -p "$LOG_DIR"

python America.py --replay-log "$LOG_FILE" \
    --survey-year "$YEAR" \
    --summary-txt "$LOG_DIR/deepseek_replay_summary_${YEAR}.txt" \
    --csv "$LOG_DIR/deepseek_replay_results_${YEAR}.csv"
