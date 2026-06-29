"""
Diagnostics for comparing persona sampling schemes.
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from .respondents import SyntheticUSRespondent, load_us_marginals, sample_us_population


HIGH_INCOME_BANDS = {"100-150", ">=150"}


def compare_persona_samplers(
    n: int,
    seed: int,
) -> Dict[str, object]:
    independent = sample_us_population(n=n, seed=seed, method="independent")
    conditional = sample_us_population(n=n, seed=seed, method="conditional")

    return {
        "n": n,
        "seed": seed,
        "target_marginals": _target_marginals(),
        "independent": summarize_persona_sample(independent),
        "conditional": summarize_persona_sample(conditional),
    }


def summarize_persona_sample(
    respondents: Sequence[SyntheticUSRespondent],
) -> Dict[str, object]:
    return {
        "marginals": _marginal_distributions(respondents),
        "education_by_gender_age": _education_by_gender_age(respondents),
        "urban_by_education": _rate_by_group(
            respondents=respondents,
            group_field="education_level",
            predicate=lambda resp: resp.urbanicity == "urban",
        ),
        "high_income_by_education": _rate_by_group(
            respondents=respondents,
            group_field="education_level",
            predicate=lambda resp: resp.income_band in HIGH_INCOME_BANDS,
        ),
        "unknown_income_by_education": _rate_by_group(
            respondents=respondents,
            group_field="education_level",
            predicate=lambda resp: resp.income_band == "unknown",
        ),
    }


def render_persona_sampler_report(report: Dict[str, object]) -> str:
    lines: List[str] = []
    n = int(report["n"])
    seed = int(report["seed"])
    independent = report["independent"]
    conditional = report["conditional"]
    target = report["target_marginals"]

    lines.append(f"Persona sampler comparison (n={n}, seed={seed})")
    lines.append("")
    lines.append("Largest marginal deviations vs target")
    lines.append("- independent")
    lines.extend(
        _render_table(
            headers=("field", "category", "difference"),
            rows=[
                (field, category, _fmt_signed_pct(delta))
                for field, category, delta in _largest_marginal_deviations(
                    target=target,
                    observed=independent["marginals"],
                )
            ],
            indent="  ",
        )
    )
    lines.append("")
    lines.append("- conditional")
    lines.extend(
        _render_table(
            headers=("field", "category", "difference"),
            rows=[
                (field, category, _fmt_signed_pct(delta))
                for field, category, delta in _largest_marginal_deviations(
                    target=target,
                    observed=conditional["marginals"],
                )
            ],
            indent="  ",
        )
    )
    lines.append("")
    lines.append("Marginal distributions")
    for field in _ordered_fields():
        lines.append(f"- {field}")
        lines.extend(
            _render_table(
                headers=("category", "target", "independent", "conditional"),
                rows=[
                    (
                        category,
                        _fmt_pct(target.get(field, {}).get(category)),
                        _fmt_pct(independent["marginals"].get(field, {}).get(category)),
                        _fmt_pct(conditional["marginals"].get(field, {}).get(category)),
                    )
                    for category in _ordered_categories(
                        field=field,
                        target_map=target.get(field, {}),
                        independent_map=independent["marginals"].get(field, {}),
                        conditional_map=conditional["marginals"].get(field, {}),
                    )
                ],
                indent="  ",
            )
        )
        lines.append("")

    lines.append("Dependency checks")
    lines.append("- P(college_or_higher | gender, age_group)")
    lines.extend(
        _render_table(
            headers=("gender", "age_group", "independent", "conditional"),
            rows=[
                (
                    gender,
                    age_group,
                    _fmt_pct(independent["education_by_gender_age"].get((gender, age_group))),
                    _fmt_pct(conditional["education_by_gender_age"].get((gender, age_group))),
                )
                for gender, age_group in _gender_age_order()
            ],
            indent="  ",
        )
    )
    lines.append("")

    for title, key, positive_label in (
        ("P(urban | education_level)", "urban_by_education", "urban"),
        ("P(high_income | education_level)", "high_income_by_education", "high_income"),
        ("P(unknown_income | education_level)", "unknown_income_by_education", "unknown_income"),
    ):
        lines.append(f"- {title}")
        lines.extend(
            _render_table(
                headers=("education_level", positive_label, "independent", "conditional"),
                rows=[
                    (
                        education_level,
                        positive_label,
                        _fmt_pct(independent[key].get(education_level)),
                        _fmt_pct(conditional[key].get(education_level)),
                    )
                    for education_level in _education_order()
                ],
                indent="  ",
            )
        )
        lines.append("")

    return "\n".join(lines).rstrip()


def export_persona_sampler_report_csv(
    report: Dict[str, object],
    path: str | Path,
) -> None:
    path = Path(path)
    rows = _report_rows(report)
    with path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=[
                "section",
                "field",
                "group_1",
                "group_2",
                "category",
                "target",
                "independent",
                "conditional",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def _report_rows(report: Dict[str, object]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    independent = report["independent"]
    conditional = report["conditional"]
    target = report["target_marginals"]

    for field in _ordered_fields():
        for category in _ordered_categories(
            field=field,
            target_map=target.get(field, {}),
            independent_map=independent["marginals"].get(field, {}),
            conditional_map=conditional["marginals"].get(field, {}),
        ):
            rows.append(
                {
                    "section": "marginal",
                    "field": field,
                    "group_1": "",
                    "group_2": "",
                    "category": category,
                    "target": _round_or_blank(target.get(field, {}).get(category)),
                    "independent": _round_or_blank(independent["marginals"].get(field, {}).get(category)),
                    "conditional": _round_or_blank(conditional["marginals"].get(field, {}).get(category)),
                }
            )

    for gender, age_group in _gender_age_order():
        rows.append(
            {
                "section": "dependency",
                "field": "education_by_gender_age",
                "group_1": gender,
                "group_2": age_group,
                "category": "college_or_higher",
                "target": "",
                "independent": _round_or_blank(independent["education_by_gender_age"].get((gender, age_group))),
                "conditional": _round_or_blank(conditional["education_by_gender_age"].get((gender, age_group))),
            }
        )

    for field in ("urban_by_education", "high_income_by_education", "unknown_income_by_education"):
        for education_level in _education_order():
            rows.append(
                {
                    "section": "dependency",
                    "field": field,
                    "group_1": education_level,
                    "group_2": "",
                    "category": "rate",
                    "target": "",
                    "independent": _round_or_blank(independent[field].get(education_level)),
                    "conditional": _round_or_blank(conditional[field].get(education_level)),
                }
            )

    return rows


def _target_marginals() -> Dict[str, Dict[str, float]]:
    marginals = load_us_marginals()
    return {
        field: {category: weight for category, weight in pairs}
        for field, pairs in marginals.items()
    }


def _largest_marginal_deviations(
    target: Dict[str, Dict[str, float]],
    observed: Dict[str, Dict[str, float]],
    top_k: int = 5,
) -> List[Tuple[str, str, float]]:
    rows: List[Tuple[str, str, float]] = []
    for field in _ordered_fields():
        categories = _ordered_categories(
            field=field,
            target_map=target.get(field, {}),
            independent_map=observed.get(field, {}),
            conditional_map=observed.get(field, {}),
        )
        for category in categories:
            delta = observed.get(field, {}).get(category, 0.0) - target.get(field, {}).get(category, 0.0)
            rows.append((field, category, delta))
    rows.sort(key=lambda row: abs(row[2]), reverse=True)
    return rows[:top_k]


def _marginal_distributions(
    respondents: Sequence[SyntheticUSRespondent],
) -> Dict[str, Dict[str, float]]:
    fields = _ordered_fields()
    distributions: Dict[str, Dict[str, float]] = {}
    total = len(respondents)
    for field in fields:
        counts: Counter[str] = Counter(_value_for_field(resp, field) for resp in respondents)
        distributions[field] = {
            category: counts[category] / total
            for category in _ordered_categories(
                field=field,
                target_map=_target_marginals().get(field, {}),
                independent_map=counts,
                conditional_map=counts,
            )
        }
    return distributions


def _education_by_gender_age(
    respondents: Sequence[SyntheticUSRespondent],
) -> Dict[Tuple[str, str], float]:
    result: Dict[Tuple[str, str], float] = {}
    for gender, age_group in _gender_age_order():
        subgroup = [
            resp for resp in respondents
            if resp.gender == gender and resp.age_group == age_group
        ]
        result[(gender, age_group)] = _rate(
            subgroup,
            lambda resp: resp.education_level == "college_or_higher",
        )
    return result


def _rate_by_group(
    respondents: Sequence[SyntheticUSRespondent],
    group_field: str,
    predicate,
) -> Dict[str, float]:
    values = _ordered_categories(
        field=group_field,
        target_map=_target_marginals().get(group_field, {}),
        independent_map={},
        conditional_map={},
    )
    result: Dict[str, float] = {}
    for value in values:
        subgroup = [resp for resp in respondents if _value_for_field(resp, group_field) == value]
        result[value] = _rate(subgroup, predicate)
    return result


def _rate(
    respondents: Sequence[SyntheticUSRespondent],
    predicate,
) -> float:
    if not respondents:
        return 0.0
    hits = sum(1 for resp in respondents if predicate(resp))
    return hits / len(respondents)


def _value_for_field(resp: SyntheticUSRespondent, field: str) -> str:
    value = getattr(resp, field)
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def _ordered_fields() -> List[str]:
    return [
        "age_group",
        "gender",
        "education_level",
        "income_band",
        "urbanicity",
        "occupation",
        "medical_professional",
        "hosp_self_5y",
        "hosp_family_5y",
    ]


def _gender_age_order() -> List[Tuple[str, str]]:
    return [
        (gender, age_group)
        for gender in ("male", "female")
        for age_group in ("20-29", "30-39", "40-49", "50-59")
    ]


def _education_order() -> List[str]:
    return ["college_or_higher", "other"]


def _ordered_categories(
    field: str,
    target_map: Dict[str, float],
    independent_map: Dict[str, float],
    conditional_map: Dict[str, float],
) -> List[str]:
    preferred = {
        "age_group": ["20-29", "30-39", "40-49", "50-59"],
        "gender": ["male", "female"],
        "education_level": ["college_or_higher", "other"],
        "income_band": ["<10", "10-30", "30-50", "50-70", "70-100", "100-150", ">=150", "unknown"],
        "urbanicity": ["urban", "non_urban"],
        "occupation": [
            "company_or_self_employed",
            "contract_or_temp",
            "part_time",
            "homemaker",
            "unemployed",
            "retired",
            "other",
        ],
        "medical_professional": ["yes", "no"],
        "hosp_self_5y": ["yes", "no"],
        "hosp_family_5y": ["yes", "no"],
    }.get(field, [])
    seen = set(target_map) | set(independent_map) | set(conditional_map)
    ordered = [category for category in preferred if category in seen or category in preferred]
    extras = sorted(seen - set(ordered))
    return ordered + extras


def _render_table(
    headers: Tuple[str, ...],
    rows: Iterable[Tuple[object, ...]],
    indent: str = "",
) -> List[str]:
    rows_list = [tuple("" if value is None else str(value) for value in row) for row in rows]
    widths = [
        max([len(str(header))] + [len(row[idx]) for row in rows_list])
        for idx, header in enumerate(headers)
    ]
    output = [
        indent + "  ".join(str(header).ljust(widths[idx]) for idx, header in enumerate(headers)),
        indent + "  ".join("-" * widths[idx] for idx in range(len(headers))),
    ]
    output.extend(
        indent + "  ".join(row[idx].ljust(widths[idx]) for idx in range(len(headers)))
        for row in rows_list
    )
    return output


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value * 100:.1f}%"


def _fmt_signed_pct(value: float | None) -> str:
    if value is None:
        return ""
    sign = "+" if value >= 0 else ""
    return f"{sign}{value * 100:.1f} pp"


def _round_or_blank(value: float | None) -> str | float:
    if value is None:
        return ""
    return round(value, 6)
