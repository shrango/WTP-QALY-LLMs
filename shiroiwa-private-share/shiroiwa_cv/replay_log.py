"""
Replay results from a JSONL log file without re-calling the LLM.

Each log line is a JSON object produced by SurveyAgent._record_llm_io().
This module parses those records, reconstructs SyntheticUSRespondent objects
with filled-in ScenarioRecords, and runs the same analysis pipeline.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

from .constants import SCENARIO_ORDER
from .intervals import derive_interval_bounds
from .respondents import ScenarioRecord, SyntheticUSRespondent

# ---------- Fixed call pattern per respondent ----------
# Each respondent produces 8 consecutive LLM calls in this order.
CALLS_PER_RESPONDENT = len(SCENARIO_ORDER) * 2  # 4 scenarios × (q1 + q2) = 8
CALL_PATTERN: List[Tuple[str, str]] = []
for _sc in SCENARIO_ORDER:
    CALL_PATTERN.append((_sc, "q1"))
    CALL_PATTERN.append((_sc, "q2"))

# ---------- Reverse mappings: prompt text → internal field values ----------
_AGE_REVERSE = {
    "20 to 29 years old": "20-29",
    "30 to 39 years old": "30-39",
    "40 to 49 years old": "40-49",
    "50 to 59 years old": "50-59",
}

_INCOME_REVERSE = {
    "less than 10,000 USD per year": "<10",
    "between 10,000 and 30,000 USD per year": "10-30",
    "between 30,000 and 50,000 USD per year": "30-50",
    "between 50,000 and 70,000 USD per year": "50-70",
    "between 70,000 and 100,000 USD per year": "70-100",
    "between 100,000 and 150,000 USD per year": "100-150",
    "at least 150,000 USD per year": ">=150",
    "not disclosed": "unknown",
}

_EDU_REVERSE = {
    "graduation from a 4-year college or university": "college_or_higher",
    "high school graduate or vocational training without a 4-year degree": "below_college",
}

_OCC_REVERSE = {
    "company employee or self-employed": "company_or_self_employed",
    "contract or temporary staff": "contract_or_temp",
    "part-time worker": "part_time",
    "homemaker": "homemaker",
    "unemployed or not currently working": "unemployed",
    "retired": "retired",
    "other": "other",
}

_URB_REVERSE = {
    "urban or metropolitan area": "urban",
    "regional or rural area": "rural",
}


# ---------- Parsing helpers ----------

def _extract(pattern: str, text: str, default: str = "unknown") -> str:
    m = re.search(pattern, text, re.MULTILINE)
    return m.group(1).strip() if m else default


def _parse_profile(user_prompt: str) -> Dict:
    """Extract respondent profile fields from the user prompt text."""
    gender = _extract(r"Gender: (\w+)", user_prompt)
    age_text = _extract(r"Age: (.+?)$", user_prompt)
    income_text = _extract(r"Household income: (.+?)$", user_prompt)
    edu_text = _extract(r"Education: (.+?)$", user_prompt)
    hosp_self = _extract(r"Hospitalization in last five years: (\w+)", user_prompt, "no")
    hosp_fam = _extract(r"Hospitalization of any member of household in last five years: (\w+)", user_prompt, "no")
    occ_text = _extract(r"Occupation: (.+?)$", user_prompt)
    med_pro = _extract(r"Works in health sector: (\w+)", user_prompt, "no")
    urb_text = _extract(r"Residential area: (.+?)$", user_prompt)

    return {
        "gender": gender,
        "age_group": _AGE_REVERSE.get(age_text, age_text),
        "income_band": _INCOME_REVERSE.get(income_text, income_text),
        "education_level": _EDU_REVERSE.get(edu_text, edu_text),
        "hosp_self_5y": hosp_self.lower() == "yes",
        "hosp_family_5y": hosp_fam.lower() == "yes",
        "occupation": _OCC_REVERSE.get(occ_text, occ_text),
        "medical_professional": med_pro.lower() == "yes",
        "urbanicity": _URB_REVERSE.get(urb_text, urb_text),
    }


def _extract_bid(user_prompt: str, q_type: str) -> int:
    """Extract the bid amount (USD integer) from the prompt text."""
    if q_type == "q1":
        # sel/sel5/fam: "which will cost X US dollars"
        m = re.search(r"which will cost (\d+) US dollars", user_prompt)
        if not m:
            # soc: "cost of Medication D is X US dollars"
            m = re.search(r"cost of Medication \w is (\d+) US dollars", user_prompt)
        if not m:
            raise ValueError("Cannot extract q1 bid amount from prompt")
        return int(m.group(1))
    else:
        # q2: "price/cost of Medication X were Y US dollars"
        m = re.search(r"(?:price|cost) of Medication \w were (\d+) US dollars", user_prompt)
        if not m:
            raise ValueError("Cannot extract q2 bid amount from prompt")
        return int(m.group(1))


# ---------- Main replay function ----------

def replay_from_log(log_path: str | Path) -> List[SyntheticUSRespondent]:
    """
    Read a JSONL log file and reconstruct SyntheticUSRespondent objects.

    Assumes calls were recorded sequentially: every 8 consecutive entries
    belong to one respondent in the order sel_q1, sel_q2, sel5_q1, sel5_q2,
    fam_q1, fam_q2, soc_q1, soc_q2.
    """
    log_path = Path(log_path)

    entries: List[dict] = []
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))

    print(f"Loaded {len(entries)} log entries from {log_path}")

    n_full = len(entries) // CALLS_PER_RESPONDENT
    remainder = len(entries) % CALLS_PER_RESPONDENT

    if remainder:
        print(f"  Warning: {remainder} trailing entries don't form a complete respondent and will be skipped.")

    respondents: List[SyntheticUSRespondent] = []

    for i in range(n_full):
        start = i * CALLS_PER_RESPONDENT
        group = entries[start : start + CALLS_PER_RESPONDENT]

        # Parse profile from the first entry
        first_user_prompt = group[0]["input"][-1]["content"]
        profile = _parse_profile(first_user_prompt)

        scenario_records: Dict[str, ScenarioRecord] = {}
        scenario_first_bids: Dict[str, int] = {}

        for j in range(0, CALLS_PER_RESPONDENT, 2):
            expected_scenario, _ = CALL_PATTERN[j]

            q1_entry = group[j]
            q2_entry = group[j + 1]

            q1_prompt = q1_entry["input"][-1]["content"]
            q2_prompt = q2_entry["input"][-1]["content"]

            first_bid = _extract_bid(q1_prompt, "q1")
            second_bid = _extract_bid(q2_prompt, "q2")

            q1_answer = str(q1_entry["parsed_output"].get("q1_answer", "")).strip().lower()
            q2_answer = str(q2_entry["parsed_output"].get("q2_answer", "")).strip().lower()

            try:
                lower, upper = derive_interval_bounds(first_bid, q1_answer, second_bid, q2_answer)
            except Exception as exc:
                print(f"  Respondent {i+1}, scenario {expected_scenario}: interval error: {exc}")
                continue

            record = ScenarioRecord(
                first_bid_usd=first_bid,
                second_bid_usd=second_bid,
                q1_answer=q1_answer,
                q2_answer=q2_answer,
                interval_lower_usd=lower,
                interval_upper_usd=upper,
            )
            scenario_records[expected_scenario] = record
            scenario_first_bids[expected_scenario] = first_bid

        respondent = SyntheticUSRespondent(
            gender=profile["gender"],
            age_group=profile["age_group"],
            income_band=profile["income_band"],
            education_level=profile["education_level"],
            hosp_self_5y=profile["hosp_self_5y"],
            hosp_family_5y=profile["hosp_family_5y"],
            occupation=profile["occupation"],
            medical_professional=profile["medical_professional"],
            urbanicity=profile["urbanicity"],
            scenario_first_bids=scenario_first_bids,
            scenario_records=scenario_records,
        )
        respondents.append(respondent)

    print(f"Reconstructed {len(respondents)} respondents from log.")
    return respondents
