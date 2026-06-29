"""
High level orchestration for the US replication experiment.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from .analysis import summarize_results
from .constants import DEFAULT_MODEL
from .llm_agent import SurveyAgent
from .respondents import (
    DEFAULT_US_PERSONA_CSV_PATH,
    SyntheticUSRespondent,
    load_us_personas_from_csv,
    sample_us_population,
)


def run_us_experiment(
    n_agents: int,
    seed: int,
    api_key: str,
    model: str | None = DEFAULT_MODEL,
    max_agents_for_demo: Optional[int] = None,
    concurrency: Optional[int] = None,
    sampler: str = "conditional",
    persona_csv: str | Path | None = DEFAULT_US_PERSONA_CSV_PATH,
    base_url: Optional[str] = None,
    log_path: Optional[str | Path] = None,
    survey_year: Optional[int] = 2008,
    force_json_format: bool = True,
) -> Tuple[List[SyntheticUSRespondent], dict]:
    if persona_csv is not None:
        respondents = load_us_personas_from_csv(persona_csv, seed=seed)
    else:
        respondents = sample_us_population(n=n_agents, seed=seed, method=sampler)
    agent = SurveyAgent(api_key=api_key, model=model or DEFAULT_MODEL, base_url=base_url, log_path=log_path, survey_year=survey_year, force_json_format=force_json_format)
    completed = agent.interview(
        respondents,
        max_agents=max_agents_for_demo,
        parallelism=concurrency,
    )
    print("Computing summary statistics (Turnbull + Weibull bootstrap CI) ...")
    summary = summarize_results(completed)
    print("Summary statistics done.")
    return completed, summary
