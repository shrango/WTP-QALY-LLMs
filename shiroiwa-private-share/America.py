"""
Entry point for replicating the US sample from Shiroiwa et al. (2010)
using synthetic respondents and an LLM-based contingent valuation interview.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional

from shiroiwa_cv.analysis import format_summary, print_summary, summarize_results
from shiroiwa_cv.constants import PROVIDER_PRESETS, SUPPORTED_PROVIDERS
from shiroiwa_cv.env import load_env_file
from shiroiwa_cv.io_utils import export_to_csv
from shiroiwa_cv.pipeline import run_us_experiment
from shiroiwa_cv import prompts as prompts_module
from shiroiwa_cv.replay_log import replay_from_log
from shiroiwa_cv.respondents import DEFAULT_US_PERSONA_CSV_PATH, US_PERSONA_SAMPLERS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate the Shiroiwa et al. (2010) US WTP experiment using LLM agents."
    )
    parser.add_argument(
        "--n-agents",
        type=int,
        default=50,
        help="Number of synthetic respondents to sample. Ignored unless --sample-in-code is used.",
    )
    parser.add_argument("--seed", type=int, default=123, help="Random seed for sampling.")
    parser.add_argument(
        "--max-agents",
        type=int,
        default=None,
        help="Cap the number of agents actually sent to the LLM (useful for dry runs).",
    )
    parser.add_argument("--model", type=str, default=None, help="Override the default model (e.g. gpt-5-nano, deepseek-chat).")
    parser.add_argument(
        "--provider",
        choices=SUPPORTED_PROVIDERS,
        default="openai",
        help="LLM provider preset: openai or deepseek. "
             "Sets default base_url, model and API-key env var automatically. (default: openai)",
    )
    parser.add_argument(
        "--api-base",
        type=str,
        default=None,
        help="Custom API base URL. Overrides the provider preset "
             "(e.g. https://api.deepseek.com for DeepSeek).",
    )
    parser.add_argument("--csv", type=str, default=None, help="Optional path to export respondent level data.")
    parser.add_argument(
        "--log",
        type=str,
        default=None,
        help="Path to save LLM I/O log as a JSONL file (each line = one LLM call with input & output).",
    )
    parser.add_argument(
        "--summary-txt",
        type=str,
        default=None,
        help="Optional path to save the printed summary as a text file.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of agents to interview in parallel (default: 1).",
    )
    parser.add_argument(
        "--sampler",
        choices=US_PERSONA_SAMPLERS,
        default="conditional",
        help="Persona sampling method to use when sampling in-code (default: conditional).",
    )
    parser.add_argument(
        "--persona-csv",
        type=str,
        default=str(DEFAULT_US_PERSONA_CSV_PATH),
        help="CSV file of pre-generated personas to use. Defaults to the exact 1000-persona sample.",
    )
    parser.add_argument(
        "--sample-in-code",
        action="store_true",
        help="Ignore persona CSV input and sample personas in code instead.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default="",
        help="Add your API key here, or it will use the environment variable "
             "(OPENAI_API_KEY / DEEPSEEK_API_KEY depending on --provider).",
    )
    parser.add_argument(
        "--replay-log",
        type=str,
        default=None,
        help="Replay results from a JSONL log file instead of calling the LLM. "
             "Reconstructs respondent data and runs analysis directly.",
    )

    # --- Survey context / year control ---
    year_group = parser.add_mutually_exclusive_group()
    year_group.add_argument(
        "--survey-year",
        type=int,
        default=None,
        help="Year to embed in the survey-context prompt "
             "(e.g. 2008, 2024). Default is 2008 when survey context is enabled.",
    )
    year_group.add_argument(
        "--no-survey-context",
        action="store_true",
        help="Remove the survey-context block entirely (no year, no price-context hint).",
    )

    return parser.parse_args()


def _insert_suffix(filepath: str, suffix: str) -> str:
    """Insert *suffix* before the file extension.

    Example: _insert_suffix("logs/calls.jsonl", "_y2024") → "logs/calls_y2024.jsonl"
    """
    p = Path(filepath)
    return str(p.with_name(p.stem + suffix + p.suffix))


def main() -> None:
    args = parse_args()
    load_env_file()

    # ---- Resolve survey_year & build filename suffix ----
    if args.no_survey_context:
        prompts_module.INCLUDE_SURVEY_CONTEXT = False
        survey_year = None
        context_suffix = "_nocontext"
    else:
        prompts_module.INCLUDE_SURVEY_CONTEXT = True
        survey_year = args.survey_year if args.survey_year is not None else 2008
        context_suffix = f"_y{survey_year}"

    # Auto-append suffix to output paths to avoid overwriting across settings
    log_path = _insert_suffix(args.log, context_suffix) if args.log else None
    csv_path = _insert_suffix(args.csv, context_suffix) if args.csv else None
    summary_path = _insert_suffix(args.summary_txt, context_suffix) if args.summary_txt else None

    # ---- Replay mode: reconstruct from an existing log file ----
    if args.replay_log:
        print(f"Replaying from log: {args.replay_log}")
        print()
        respondents = replay_from_log(args.replay_log)
        print()
        print("Computing summary statistics (Turnbull + Weibull bootstrap CI) ...")
        summary = summarize_results(respondents)
        print("Summary statistics done.\n")
    else:
        # ---- Normal mode: call LLM ----
        preset = PROVIDER_PRESETS[args.provider]
        base_url = args.api_base or preset["base_url"]
        model = args.model or preset["default_model"]

        if args.api_key:
            api_key = args.api_key
        elif args.provider.startswith("vllm"):
            api_key = os.getenv("VLLM_API_KEY", "") or "EMPTY"
        else:
            # Try the provider-specific env var first, then fall back to OPENAI_API_KEY
            api_key = os.getenv(preset["env_key"], "") or os.getenv("OPENAI_API_KEY", "")

        persona_csv = None if args.sample_in_code else args.persona_csv

        year_display = "disabled" if survey_year is None else str(survey_year)
        print(f"Provider      : {args.provider}")
        print(f"Model         : {model}")
        print(f"Base URL      : {base_url}")
        print(f"Survey context: {year_display}")
        print()

        force_json = not args.provider.startswith("vllm")

        respondents, summary = run_us_experiment(
            n_agents=args.n_agents,
            seed=args.seed,
            api_key=api_key,
            model=model,
            max_agents_for_demo=args.max_agents,
            concurrency=args.concurrency,
            sampler=args.sampler,
            persona_csv=persona_csv,
            base_url=base_url,
            log_path=log_path,
            survey_year=survey_year,
            force_json_format=force_json,
        )

    print_summary(summary)
    if summary_path:
        sp = Path(summary_path)
        sp.write_text(format_summary(summary) + "\n", encoding="utf-8")
        print(f"Saved summary text to {sp}")

    if csv_path:
        export_to_csv(respondents, csv_path)


if __name__ == "__main__":
    main()
