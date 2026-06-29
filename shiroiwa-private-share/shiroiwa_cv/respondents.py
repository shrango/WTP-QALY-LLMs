"""
Synthetic respondent generation for the US sample.

The default sampler is a source-informed conditional sampler that keeps
age group and gender as marginal draws from the paper, then samples
education, urbanicity, and income with explicit CPTs. The original fully
independent marginal sampler is still available for comparison.
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from .constants import FIRST_BIDS_USD, SCENARIO_ORDER


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
US_MARGINALS_PATH = DATA_DIR / "us_marginals.csv"
DEFAULT_US_PERSONA_CSV_PATH = (
    Path(__file__).resolve().parent.parent
    / "sample"
    / "us_synthetic_persona_1000_exact_usercounts.csv"
)

US_PERSONA_SAMPLERS = ("conditional", "independent")
PERSONA_CSV_REQUIRED_FIELDS = (
    "gender",
    "age_group",
    "income_band",
    "education_level",
    "urbanicity",
    "occupation",
    "medical_professional",
    "hosp_self_5y",
    "hosp_family_5y",
)


@dataclass
class ScenarioRecord:
    first_bid_usd: int
    second_bid_usd: int | None = None
    q1_answer: str | None = None
    q2_answer: str | None = None
    continuous_wtp_usd: int | None = None
    interval_lower_usd: int | None = None
    interval_upper_usd: int | None = None


@dataclass
class SyntheticUSRespondent:
    gender: str
    age_group: str
    income_band: str
    education_level: str
    hosp_self_5y: bool
    hosp_family_5y: bool
    occupation: str
    medical_professional: bool
    urbanicity: str
    scenario_first_bids: Dict[str, int]
    satisfaction_medical_care: float | None = None
    satisfaction_medical_system: float | None = None
    scenario_records: Dict[str, ScenarioRecord] = field(default_factory=dict)


def _make_weighted_choice(
    pairs: Iterable[Tuple[str, float]],
    rng: random.Random,
) -> str:
    labels, weights = zip(*pairs)
    return rng.choices(labels, weights=weights, k=1)[0]


def _sample_from_distribution(
    probs: Dict[str, float],
    rng: random.Random,
) -> str:
    labels = list(probs.keys())
    weights = list(probs.values())
    return rng.choices(labels, weights=weights, k=1)[0]


def _convert_boolean(category: str) -> bool:
    return category.strip().lower() in {"yes", "true", "1"}


BOOL_FIELDS = {"hosp_self_5y", "hosp_family_5y", "medical_professional"}


@lru_cache()
def load_us_marginals(path: Path = US_MARGINALS_PATH) -> Dict[str, List[Tuple[str, float]]]:
    if not path.exists():
        raise FileNotFoundError(f"US marginal distribution file not found: {path}")

    marginals: Dict[str, List[Tuple[str, float]]] = {}
    with path.open(newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            field = row["field"].strip()
            category = row["category"].strip()
            weight = float(row["weight"])
            marginals.setdefault(field, []).append((category, weight))
    return marginals


# ---------------------------------------------------------------------------
# Source-informed CPTs
# ---------------------------------------------------------------------------

# Derived from U.S. Census educational attainment patterns by age and sex,
# then rescaled so the overall average matches the paper target
# P(college_or_higher) = 0.34.
EDUCATION_CPT: Dict[Tuple[str, str], Dict[str, float]] = {
    ("male", "20-29"): {"college_or_higher": 0.340, "other": 0.660},
    ("female", "20-29"): {"college_or_higher": 0.369, "other": 0.631},
    ("male", "30-39"): {"college_or_higher": 0.340, "other": 0.660},
    ("female", "30-39"): {"college_or_higher": 0.369, "other": 0.631},
    ("male", "40-49"): {"college_or_higher": 0.328, "other": 0.672},
    ("female", "40-49"): {"college_or_higher": 0.357, "other": 0.643},
    ("male", "50-59"): {"college_or_higher": 0.295, "other": 0.705},
    ("female", "50-59"): {"college_or_higher": 0.322, "other": 0.678},
}

# Derived from Census PINC-03 distributions. The highest source bin is
# represented as "100_plus" here, then split into the paper categories
# "100-150" and ">=150" using the paper's reported upper-tail ratio.
INCOME_CPT: Dict[Tuple[str, str, str], Dict[str, float]] = {
    ("male", "20-29", "other"): {
        "<10": 0.169, "10-30": 0.179, "30-50": 0.273,
        "50-70": 0.193, "70-100": 0.124, "100_plus": 0.064,
    },
    ("male", "20-29", "college_or_higher"): {
        "<10": 0.088, "10-30": 0.081, "30-50": 0.130,
        "50-70": 0.162, "70-100": 0.209, "100_plus": 0.330,
    },
    ("female", "20-29", "other"): {
        "<10": 0.347, "10-30": 0.219, "30-50": 0.270,
        "50-70": 0.105, "70-100": 0.041, "100_plus": 0.017,
    },
    ("female", "20-29", "college_or_higher"): {
        "<10": 0.167, "10-30": 0.096, "30-50": 0.182,
        "50-70": 0.204, "70-100": 0.187, "100_plus": 0.164,
    },
    ("male", "30-39", "other"): {
        "<10": 0.180, "10-30": 0.135, "30-50": 0.227,
        "50-70": 0.201, "70-100": 0.146, "100_plus": 0.111,
    },
    ("male", "30-39", "college_or_higher"): {
        "<10": 0.058, "10-30": 0.043, "30-50": 0.081,
        "50-70": 0.151, "70-100": 0.200, "100_plus": 0.468,
    },
    ("female", "30-39", "other"): {
        "<10": 0.333, "10-30": 0.189, "30-50": 0.251,
        "50-70": 0.132, "70-100": 0.063, "100_plus": 0.032,
    },
    ("female", "30-39", "college_or_higher"): {
        "<10": 0.170, "10-30": 0.077, "30-50": 0.126,
        "50-70": 0.172, "70-100": 0.183, "100_plus": 0.272,
    },
    ("male", "40-49", "other"): {
        "<10": 0.187, "10-30": 0.118, "30-50": 0.204,
        "50-70": 0.198, "70-100": 0.151, "100_plus": 0.143,
    },
    ("male", "40-49", "college_or_higher"): {
        "<10": 0.070, "10-30": 0.038, "30-50": 0.066,
        "50-70": 0.116, "70-100": 0.169, "100_plus": 0.540,
    },
    ("female", "40-49", "other"): {
        "<10": 0.340, "10-30": 0.193, "30-50": 0.229,
        "50-70": 0.119, "70-100": 0.073, "100_plus": 0.046,
    },
    ("female", "40-49", "college_or_higher"): {
        "<10": 0.164, "10-30": 0.083, "30-50": 0.112,
        "50-70": 0.167, "70-100": 0.195, "100_plus": 0.279,
    },
    ("male", "50-59", "other"): {
        "<10": 0.326, "10-30": 0.105, "30-50": 0.173,
        "50-70": 0.151, "70-100": 0.136, "100_plus": 0.109,
    },
    ("male", "50-59", "college_or_higher"): {
        "<10": 0.186, "10-30": 0.057, "30-50": 0.065,
        "50-70": 0.102, "70-100": 0.140, "100_plus": 0.450,
    },
    ("female", "50-59", "other"): {
        "<10": 0.460, "10-30": 0.143, "30-50": 0.184,
        "50-70": 0.105, "70-100": 0.068, "100_plus": 0.039,
    },
    ("female", "50-59", "college_or_higher"): {
        "<10": 0.290, "10-30": 0.083, "30-50": 0.114,
        "50-70": 0.126, "70-100": 0.157, "100_plus": 0.229,
    },
}

# Derived by combining the metro/nonmetro education gradient with the paper's
# target marginals P(urban)=0.64 and P(college_or_higher)=0.34.
URBANICITY_CPT: Dict[str, Dict[str, float]] = {
    "college_or_higher": {"urban": 0.721, "non_urban": 0.279},
    "other": {"urban": 0.598, "non_urban": 0.402},
}

HIGH_INCOME_SPLIT = {"100-150": 16 / 29, ">=150": 13 / 29}
INCOME_UNKNOWN_RATE = 0.09


def _sample_education(
    gender: str,
    age_group: str,
    rng: random.Random,
) -> str:
    return _sample_from_distribution(EDUCATION_CPT[(gender, age_group)], rng)


def _sample_urbanicity(
    education_level: str,
    rng: random.Random,
) -> str:
    return _sample_from_distribution(URBANICITY_CPT[education_level], rng)


def _sample_income(
    gender: str,
    age_group: str,
    education_level: str,
    rng: random.Random,
) -> str:
    if rng.random() < INCOME_UNKNOWN_RATE:
        return "unknown"

    income_draw = _sample_from_distribution(
        INCOME_CPT[(gender, age_group, education_level)],
        rng,
    )
    if income_draw != "100_plus":
        return income_draw

    return _sample_from_distribution(HIGH_INCOME_SPLIT, rng)


def _sample_scenario_first_bids(rng: random.Random) -> Dict[str, int]:
    return {
        scenario: rng.choice(FIRST_BIDS_USD)
        for scenario in SCENARIO_ORDER
    }


def _get_required_csv_value(row: Dict[str, str], field: str, row_number: int) -> str:
    value = str(row.get(field, "")).strip()
    if not value:
        raise ValueError(f"Missing required value for {field!r} on CSV row {row_number}.")
    return value


def _get_optional_csv_float_value(row: Dict[str, str], field: str) -> float | None:
    raw_value = str(row.get(field, "")).strip()
    if not raw_value:
        return None
    return float(raw_value)


def _scenario_first_bids_from_row(
    row: Dict[str, str],
    rng: random.Random,
) -> Dict[str, int]:
    bids = _sample_scenario_first_bids(rng)
    for scenario in SCENARIO_ORDER:
        raw_value = str(row.get(f"{scenario}_first_bid_usd", "")).strip()
        if raw_value:
            bids[scenario] = int(float(raw_value))
    return bids


def load_us_personas_from_csv(
    path: str | Path,
    seed: int = 42,
) -> List[SyntheticUSRespondent]:
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Persona CSV not found: {csv_path}")

    rng = random.Random(seed)
    respondents: List[SyntheticUSRespondent] = []

    with csv_path.open(newline="", encoding="utf-8-sig") as csvfile:
        reader = csv.DictReader(csvfile)
        fieldnames = reader.fieldnames or []
        missing_fields = [
            field for field in PERSONA_CSV_REQUIRED_FIELDS
            if field not in fieldnames
        ]
        if missing_fields:
            missing = ", ".join(missing_fields)
            raise ValueError(
                f"Persona CSV {csv_path} is missing required columns: {missing}"
            )

        for row_number, row in enumerate(reader, start=2):
            if not any(str(value).strip() for value in row.values() if value is not None):
                continue

            respondents.append(
                SyntheticUSRespondent(
                    age_group=_get_required_csv_value(row, "age_group", row_number),
                    gender=_get_required_csv_value(row, "gender", row_number),
                    income_band=_get_required_csv_value(row, "income_band", row_number),
                    education_level=_get_required_csv_value(row, "education_level", row_number),
                    urbanicity=_get_required_csv_value(row, "urbanicity", row_number),
                    hosp_self_5y=_convert_boolean(
                        _get_required_csv_value(row, "hosp_self_5y", row_number)
                    ),
                    hosp_family_5y=_convert_boolean(
                        _get_required_csv_value(row, "hosp_family_5y", row_number)
                    ),
                    medical_professional=_convert_boolean(
                        _get_required_csv_value(row, "medical_professional", row_number)
                    ),
                    occupation=_get_required_csv_value(row, "occupation", row_number),
                    scenario_first_bids=_scenario_first_bids_from_row(row, rng),
                    satisfaction_medical_care=_get_optional_csv_float_value(
                        row, "satisfaction_medical_care"
                    ),
                    satisfaction_medical_system=_get_optional_csv_float_value(
                        row, "satisfaction_medical_system"
                    ),
                )
            )

    if not respondents:
        raise ValueError(f"No persona rows found in CSV: {csv_path}")

    return respondents


def sample_us_population_independent(
    n: int,
    seed: int = 42,
) -> List[SyntheticUSRespondent]:
    rng = random.Random(seed)
    marginals = load_us_marginals()

    respondents: List[SyntheticUSRespondent] = []
    for _ in range(n):
        data: Dict[str, str] = {}
        for field, pairs in marginals.items():
            data[field] = _make_weighted_choice(pairs, rng)

        kwargs = dict(data)
        for field in BOOL_FIELDS:
            kwargs[field] = _convert_boolean(kwargs[field])

        respondents.append(
            SyntheticUSRespondent(
                age_group=kwargs["age_group"],
                gender=kwargs["gender"],
                income_band=kwargs["income_band"],
                education_level=kwargs["education_level"],
                urbanicity=kwargs["urbanicity"],
                hosp_self_5y=kwargs["hosp_self_5y"],
                hosp_family_5y=kwargs["hosp_family_5y"],
                medical_professional=kwargs["medical_professional"],
                occupation=kwargs["occupation"],
                scenario_first_bids=_sample_scenario_first_bids(rng),
            )
        )

    return respondents


def sample_us_population_conditional(
    n: int,
    seed: int = 42,
) -> List[SyntheticUSRespondent]:
    rng = random.Random(seed)
    marginals = load_us_marginals()

    respondents: List[SyntheticUSRespondent] = []

    age_pairs = marginals["age_group"]
    gender_pairs = marginals["gender"]
    occupation_pairs = marginals["occupation"]
    medical_pairs = marginals["medical_professional"]
    hosp_self_pairs = marginals["hosp_self_5y"]
    hosp_family_pairs = marginals["hosp_family_5y"]

    for _ in range(n):
        age_group = _make_weighted_choice(age_pairs, rng)
        gender = _make_weighted_choice(gender_pairs, rng)

        education_level = _sample_education(gender=gender, age_group=age_group, rng=rng)
        urbanicity = _sample_urbanicity(education_level=education_level, rng=rng)
        income_band = _sample_income(
            gender=gender,
            age_group=age_group,
            education_level=education_level,
            rng=rng,
        )

        occupation = _make_weighted_choice(occupation_pairs, rng)
        medical_professional = _convert_boolean(_make_weighted_choice(medical_pairs, rng))
        hosp_self_5y = _convert_boolean(_make_weighted_choice(hosp_self_pairs, rng))
        hosp_family_5y = _convert_boolean(_make_weighted_choice(hosp_family_pairs, rng))

        respondents.append(
            SyntheticUSRespondent(
                age_group=age_group,
                gender=gender,
                income_band=income_band,
                education_level=education_level,
                urbanicity=urbanicity,
                hosp_self_5y=hosp_self_5y,
                hosp_family_5y=hosp_family_5y,
                medical_professional=medical_professional,
                occupation=occupation,
                scenario_first_bids=_sample_scenario_first_bids(rng),
            )
        )

    return respondents


def sample_us_population(
    n: int,
    seed: int = 42,
    method: str = "conditional",
) -> List[SyntheticUSRespondent]:
    if method == "conditional":
        return sample_us_population_conditional(n=n, seed=seed)
    if method == "independent":
        return sample_us_population_independent(n=n, seed=seed)
    supported = ", ".join(US_PERSONA_SAMPLERS)
    raise ValueError(f"Unknown sampling method {method!r}. Supported values: {supported}.")
