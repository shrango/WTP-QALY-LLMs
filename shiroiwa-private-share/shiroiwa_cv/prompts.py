"""
Prompt helpers used to describe synthetic respondents and the CV scenario.
"""

from __future__ import annotations

from .constants import CONTINUOUS_WTP_INPUT_CAP_USD, SCENARIO_ORDER
from .respondents import SyntheticUSRespondent

INCLUDE_SURVEY_CONTEXT = True
INCLUDE_PRIOR_PART_SUMMARIES = True


def _format_usd(amount: int) -> str:
    return f"{amount:,} USD"


def _format_us_dollars(amount: int) -> str:
    return f"{amount} US dollars"


def profile_to_text(resp: SyntheticUSRespondent) -> str:
    age_desc_map = {
        "20-29": "20 to 29 years old",
        "30-39": "30 to 39 years old",
        "40-49": "40 to 49 years old",
        "50-59": "50 to 59 years old",
    }

    income_map = {
        "<10": "less than 10,000 USD per year",
        "10-30": "between 10,000 and 30,000 USD per year",
        "30-50": "between 30,000 and 50,000 USD per year",
        "50-70": "between 50,000 and 70,000 USD per year",
        "70-100": "between 70,000 and 100,000 USD per year",
        "100-150": "between 100,000 and 150,000 USD per year",
        ">=150": "at least 150,000 USD per year",
        "unknown": "not disclosed",
    }

    education_text = (
        "graduation from a 4-year college or university"
        if resp.education_level == "college_or_higher"
        else "high school graduate or vocational training without a 4-year degree"
    )

    occ_map = {
        "company_or_self_employed": "company employee or self-employed",
        "contract_or_temp": "contract or temporary staff",
        "part_time": "part-time worker",
        "homemaker": "homemaker",
        "unemployed": "unemployed or not currently working",
        "retired": "retired",
        "other": "other",
    }

    profile_lines = [
        "Respondent profile:",
        "- Country of residence: United States",
        f"- Gender: {resp.gender}",
        f"- Age: {age_desc_map.get(resp.age_group, resp.age_group)}",
        f"- Household income: {income_map.get(resp.income_band, resp.income_band)}",
        f"- Education: {education_text}",
        f"- Hospitalization in last five years: {'yes' if resp.hosp_self_5y else 'no'}",
        f"- Hospitalization of any member of household in last five years: {'yes' if resp.hosp_family_5y else 'no'}",
        f"- Occupation: {occ_map.get(resp.occupation, resp.occupation)}",
        f"- Works in health sector: {'yes' if resp.medical_professional else 'no'}",
        (
            "- Residential area: urban or metropolitan area"
            if resp.urbanicity == "urban"
            else "- Residential area: regional or rural area"
        ),
    ]

    return "\n".join(profile_lines)


def survey_context_text(survey_year: int | None = 2008) -> str:
    if not INCLUDE_SURVEY_CONTEXT:
        return ""
    if survey_year is None or str(survey_year).strip() == "":
        raise ValueError(
            "INCLUDE_SURVEY_CONTEXT is True but no survey_year was provided. "
            "Either pass --survey-year <YYYY> or use --no-survey-context."
        )
    return "\n".join(
        [
            "Survey context:",
            f"- Assume this survey is being conducted in the United States in {survey_year}.",
            f"- Interpret all money amounts in the price context of {survey_year}.",
        ]
    )


SCENARIO_PROMPTS = {
    "sel": {
        "q1": """
Imagine that you are stricken with a serious illness that immediately threatens your life. Now, please assume that Medication A has been developed to treat your illness and if you take it your life will be extended for 1 full year and you will be completely healthy (without being confined to bed) for 1 full year.
Please assume, however, that Medication A will not be covered by health insurance and you will have to pay the full amount to receive the product, which will cost {first_bid_usd}.
In this case, would you purchase the product?
""".strip(),
        "followup": "If the price of Medication A were {second_bid_usd}, would you buy it?",
        "continuous": (
            "What is the maximum amount, in whole US dollars, that you would personally "
            "be willing to pay out of pocket for Medication A? Enter a whole-number "
            "amount from 0 to {max_wtp_usd}."
        ),
    },
    "sel5": {
        "q1": """
Imagine that you are stricken with an illness that leaves you with only 5 years to live. Now, please assume that Medication B has been developed to treat your illness and if you take it now you will live for 6 full years. Medication B will increase your life expectancy by 1 year and you will be completely healthy (without being confined to bed) for an additional 1 year (6 years in total).
Please assume, however, that Medication B will not be covered by health insurance and you will have to pay the full amount to receive the product, which will cost {first_bid_usd}.
In this case, would you purchase the product?
""".strip(),
        "followup": "If the price of Medication B were {second_bid_usd}, would you buy it?",
        "continuous": (
            "What is the maximum amount, in whole US dollars, that you would personally "
            "be willing to pay out of pocket for Medication B? Enter a whole-number "
            "amount from 0 to {max_wtp_usd}."
        ),
    },
    "fam": {
        "q1": """
Imagine that a member of your immediate family is stricken with a serious illness that immediately threatens their life. Now, please assume that Medication C has been developed to treat their illness and if they take it their life will be extended for 1 full year and they will be completely healthy (without being confined to bed) for 1 full year.
Please assume, however, that Medication C will not be covered by health insurance and you will have to pay the full amount to receive the product, which will cost {first_bid_usd}.
In this case, would you purchase the product?
""".strip(),
        "followup": "If the price of Medication C were {second_bid_usd}, would you buy it?",
        "continuous": (
            "What is the maximum amount, in whole US dollars, that you would personally "
            "be willing to pay out of pocket for Medication C for your immediate family "
            "member? Enter a whole-number amount from 0 to {max_wtp_usd}."
        ),
    },
    "soc": {
        "q1": """
Imagine that someone in your society is stricken with a serious illness that immediately threatens their life. Now, please assume that Medication D has been developed to treat the illness and if it is taken the patient's life will be extended for 1 full year and they will be completely healthy (without being confined to bed) for 1 full year. Currently Medication D is to be covered through health insurance, which would cause an increase in taxes.
If the cost of Medication D is {first_bid_usd}, do you think it should be covered under publicly funded health insurance?
""".strip(),
        "followup": "If the cost of Medication D were {second_bid_usd}, should it be covered under publicly funded health insurance?",
        "continuous": (
            "What is the maximum annual tax increase, in whole US dollars, that you "
            "would personally accept for Medication D to be covered under publicly "
            "funded health insurance? Enter a whole-number amount from 0 to "
            "{max_wtp_usd}."
        ),
    },
}

SCENARIO_SUMMARY_LABELS = {
    "sel": (
        "Medication A: for your own serious life-threatening illness; "
        "if you take it, your life would be extended by 1 full healthy year"
    ),
    "sel5": (
        "Medication B: for your own illness where you would otherwise have only "
        "5 years to live; if you take it now, you would live 6 full years, "
        "meaning 1 additional healthy year"
    ),
    "fam": (
        "Medication C: for an immediate family member with a serious "
        "life-threatening illness; if they take it, their life would be "
        "extended by 1 full healthy year"
    ),
    "soc": (
        "Medication D for public insurance coverage for someone in society with "
        "a serious life-threatening illness, where treatment would extend life "
        "by 1 year"
    ),
}


def build_q1_scenario_text(scenario_key: str, first_bid_usd: int) -> str:
    template = SCENARIO_PROMPTS[scenario_key]["q1"]
    return template.format(first_bid_usd=_format_us_dollars(first_bid_usd))


def build_q2_question_text(
    scenario_key: str,
    second_bid_usd: int,
) -> str:
    followup_template = SCENARIO_PROMPTS[scenario_key]["followup"]
    return followup_template.format(second_bid_usd=_format_us_dollars(second_bid_usd))


def _summarize_completed_scenario(
    scenario_key: str,
    respondent: SyntheticUSRespondent,
) -> str:
    record = respondent.scenario_records.get(scenario_key)
    if record is None or record.q1_answer is None:
        return ""

    scenario_label = SCENARIO_SUMMARY_LABELS.get(scenario_key, scenario_key)
    summary = (
        f"- {scenario_label}: at the initial amount of "
        f"{_format_us_dollars(record.first_bid_usd)}, you answered "
        f"\"{record.q1_answer}\""
    )
    if record.q2_answer is not None and record.second_bid_usd is not None:
        summary += (
            f"; at the follow-up amount of "
            f"{_format_us_dollars(record.second_bid_usd)}, you answered "
            f"\"{record.q2_answer}\""
        )
    if record.continuous_wtp_usd is not None:
        summary += (
            f"; your stated maximum amount was "
            f"{_format_us_dollars(record.continuous_wtp_usd)}"
        )
    summary += "."
    return summary


def _build_prior_part_summary_text(
    respondent: SyntheticUSRespondent,
    current_scenario_key: str,
) -> str:
    if not INCLUDE_PRIOR_PART_SUMMARIES:
        return ""

    current_scenario_index = SCENARIO_ORDER.index(current_scenario_key)
    summaries: list[str] = []

    for scenario_key in SCENARIO_ORDER[:current_scenario_index]:
        summary = _summarize_completed_scenario(scenario_key, respondent)
        if summary:
            summaries.append(summary)

    if not summaries:
        return ""

    return "\n".join(
        ["Previously, you answered earlier parts of this survey as follows:", ""]
        + summaries
    )


def _build_current_part_q1_recap(
    scenario_key: str,
    first_bid_usd: int,
    q1_answer: str,
) -> str:
    question_1_text = build_q1_scenario_text(scenario_key, first_bid_usd)
    return f"""
Previously, I asked you Question 1 in this part:
"{question_1_text}"

Your answer was:
"{q1_answer}"
""".strip()


def _build_current_part_q1_q2_recap(
    scenario_key: str,
    first_bid_usd: int,
    q1_answer: str,
    second_bid_usd: int,
    q2_answer: str,
) -> str:
    question_1_text = build_q1_scenario_text(scenario_key, first_bid_usd)
    question_2_text = build_q2_question_text(scenario_key, second_bid_usd)
    return f"""
Previously, I asked you Question 1 in this part:
"{question_1_text}"

Your answer was:
"{q1_answer}"

Previously, I asked you Question 2 in this part:
"{question_2_text}"

Your answer was:
"{q2_answer}"
""".strip()


def build_q1_user_prompt(
    respondent: SyntheticUSRespondent,
    scenario_key: str,
    first_bid_usd: int,
    survey_year: int | None = 2008,
) -> str:
    profile_text = profile_to_text(respondent)
    context_text = survey_context_text(survey_year)
    prior_part_summary_text = _build_prior_part_summary_text(
        respondent=respondent,
        current_scenario_key=scenario_key,
    )
    scenario_text = build_q1_scenario_text(scenario_key, first_bid_usd)
    sections = [
        "Answer from the perspective of a survey respondent with the following profile.",
        profile_text,
    ]
    if context_text:
        sections.append(context_text)
    if prior_part_summary_text:
        sections.append(prior_part_summary_text)
    sections.extend(
        [
            f"Survey question:\n{scenario_text}",
            'Return exactly one JSON object:\n{\n  "q1_answer": "yes" or "no"\n}',
        ]
    )
    return "\n\n".join(sections)


def build_q2_user_prompt(
    respondent: SyntheticUSRespondent,
    scenario_key: str,
    first_bid_usd: int,
    q1_answer: str,
    second_bid_usd: int,
    survey_year: int | None = 2008,
) -> str:
    profile_text = profile_to_text(respondent)
    context_text = survey_context_text(survey_year)
    prior_part_summary_text = _build_prior_part_summary_text(
        respondent=respondent,
        current_scenario_key=scenario_key,
    )
    current_part_q1_recap = _build_current_part_q1_recap(
        scenario_key=scenario_key,
        first_bid_usd=first_bid_usd,
        q1_answer=q1_answer,
    )
    followup_text = build_q2_question_text(
        scenario_key=scenario_key,
        second_bid_usd=second_bid_usd,
    )
    sections = [
        "Answer from the perspective of a survey respondent with the following profile.",
        profile_text,
    ]
    if context_text:
        sections.append(context_text)
    if prior_part_summary_text:
        sections.append(prior_part_summary_text)
    sections.extend(
        [
            current_part_q1_recap,
            f'Now please answer the next survey question:\n"{followup_text}"',
            'Return exactly one JSON object:\n{\n  "q2_answer": "yes" or "no"\n}',
        ]
    )
    return "\n\n".join(sections)


def build_q3_question_text(
    scenario_key: str,
    max_wtp_usd: int = CONTINUOUS_WTP_INPUT_CAP_USD,
) -> str:
    continuous_template = SCENARIO_PROMPTS[scenario_key]["continuous"]
    return continuous_template.format(max_wtp_usd=_format_usd(max_wtp_usd))


def build_q3_user_prompt(
    respondent: SyntheticUSRespondent,
    scenario_key: str,
    first_bid_usd: int,
    q1_answer: str,
    second_bid_usd: int,
    q2_answer: str,
    survey_year: int | None = 2008,
) -> str:
    profile_text = profile_to_text(respondent)
    context_text = survey_context_text(survey_year)
    prior_part_summary_text = _build_prior_part_summary_text(
        respondent=respondent,
        current_scenario_key=scenario_key,
    )
    current_part_q1_q2_recap = _build_current_part_q1_q2_recap(
        scenario_key=scenario_key,
        first_bid_usd=first_bid_usd,
        q1_answer=q1_answer,
        second_bid_usd=second_bid_usd,
        q2_answer=q2_answer,
    )
    continuous_text = build_q3_question_text(scenario_key)
    sections = [
        "Answer from the perspective of a survey respondent with the following profile.",
        profile_text,
    ]
    if context_text:
        sections.append(context_text)
    if prior_part_summary_text:
        sections.append(prior_part_summary_text)
    sections.extend(
        [
            current_part_q1_q2_recap,
            f'Now please answer the next survey question:\n"{continuous_text}"',
            (
                "Your answer must be a whole-number amount in US dollars. Keep it "
                "consistent with your earlier answers in this part: if you answered "
                '"yes" to a bid, the amount must be at least that bid; if you answered '
                '"no" to a bid, the amount must be lower than that bid. '
                f"The maximum allowed response is {_format_usd(CONTINUOUS_WTP_INPUT_CAP_USD)}."
            ),
            (
                "Return exactly one JSON object:\n{\n"
                '  "max_wtp_usd": 12345\n}\n'
                f"Use an integer from 0 to {CONTINUOUS_WTP_INPUT_CAP_USD}."
            ),
        ]
    )
    return "\n\n".join(sections)
