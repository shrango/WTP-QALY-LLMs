"""
Persistence helpers for exporting simulated data.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

from .constants import SCENARIO_ORDER
from .respondents import SyntheticUSRespondent, ScenarioRecord


def export_to_csv(respondents: Iterable[SyntheticUSRespondent], path: str | Path) -> None:
    path = Path(path)
    rows = [_flatten_respondent(resp) for resp in respondents]
    if not rows:
        raise ValueError("No respondent records to export.")

    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved detailed respondent data to {path}")


def _flatten_respondent(resp: SyntheticUSRespondent) -> dict:
    row = {
        "gender": resp.gender,
        "age_group": resp.age_group,
        "income_band": resp.income_band,
        "education_level": resp.education_level,
        "urbanicity": resp.urbanicity,
        "hosp_self_5y": resp.hosp_self_5y,
        "hosp_family_5y": resp.hosp_family_5y,
        "medical_professional": resp.medical_professional,
        "occupation": resp.occupation,
        "satisfaction_medical_care": (
            resp.satisfaction_medical_care if resp.satisfaction_medical_care is not None else ""
        ),
        "satisfaction_medical_system": (
            resp.satisfaction_medical_system if resp.satisfaction_medical_system is not None else ""
        ),
    }
    for scenario in SCENARIO_ORDER:
        prefix = f"{scenario}_"
        record: ScenarioRecord | None = resp.scenario_records.get(scenario)
        first_bid = (
            (record.first_bid_usd if record else None)
            or resp.scenario_first_bids.get(scenario)
            or ""
        )
        row[f"{prefix}first_bid_usd"] = first_bid if first_bid is not None else ""
        row[f"{prefix}second_bid_usd"] = (
            record.second_bid_usd if record and record.second_bid_usd is not None else ""
        )
        row[f"{prefix}q1_answer"] = record.q1_answer if record else ""
        row[f"{prefix}q2_answer"] = record.q2_answer if record else ""
        row[f"{prefix}continuous_wtp_usd"] = (
            record.continuous_wtp_usd if record and record.continuous_wtp_usd is not None else ""
        )
        row[f"{prefix}interval_lower_usd"] = (
            record.interval_lower_usd if record and record.interval_lower_usd is not None else ""
        )
        row[f"{prefix}interval_upper_usd"] = (
            record.interval_upper_usd if record and record.interval_upper_usd is not None else ""
        )
    return row
