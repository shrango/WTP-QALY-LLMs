#!/usr/bin/env bash
# ==============================================================================
# replay_deepseek_year_free.sh — Replay results from a year-free log file
#
# This script does NOT call the LLM. It reconstructs respondent data from
# a previously saved log file and re-runs the statistical analysis.
#
# Usage:
#   1. Make sure you have a log file (e.g. from eval_deepseek_year_free.sh).
#   2. Run from the project root:
#        bash scripts/replay_deepseek_year_free.sh
#      or specify a custom log file:
#        bash scripts/replay_deepseek_year_free.sh path/to/your_log.jsonl
#
# Outputs (saved to logs/):
#   - deepseek_replay_summary_nocontext.txt : statistical summary
#   - deepseek_replay_results_nocontext.csv : per-respondent detailed data
#
# Notes:
#   - No API key needed — everything is read from the log file.
#   - --no-survey-context here only affects the output filename suffix
#     (prompts are not re-generated in replay mode).
# ==============================================================================
set -euo pipefail

# cd to project root (one level up from scripts/)
cd "$(dirname "$0")/.."

LOG_DIR="logs"
LOG_FILE="${1:-$LOG_DIR/deepseek_calls_noyear.jsonl}"

if [ ! -f "$LOG_FILE" ]; then
    echo "Error: Log file not found: $LOG_FILE"
    echo "Usage: bash scripts/replay_deepseek_year_free.sh [path/to/log.jsonl]"
    exit 1
fi

mkdir -p "$LOG_DIR"

python America.py --replay-log "$LOG_FILE" \
    --no-survey-context \
    --summary-txt "$LOG_DIR/deepseek_replay_summary_noyear.txt" \
    --csv "$LOG_DIR/deepseek_replay_results_noyear.csv"
