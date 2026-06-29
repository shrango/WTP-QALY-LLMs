"""
Numerical constants extracted from Shiroiwa et al. (2010) for the US sample.
"""

from __future__ import annotations

DEFAULT_MODEL = "gpt-5-nano"

# --------------- Provider presets ---------------
# Each preset maps a short name to (base_url, default_model, api_key_env_var).
PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-5-nano",
        "env_key": "OPENAI_API_KEY",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "default_model": "deepseek-chat",
        "env_key": "DEEPSEEK_API_KEY",
    },
    "vllm": {
        "base_url": "http://localhost:8000/v1",
        "default_model": "allenai/Olmo-3.1-32B-Instruct",
        "env_key": "VLLM_API_KEY",
    },
    "vllm-think": {
        "base_url": "http://localhost:8000/v1",
        "default_model": "allenai/Olmo-3.1-32B-Think",
        "env_key": "VLLM_API_KEY",
    },
}
SUPPORTED_PROVIDERS = list(PROVIDER_PRESETS.keys())

# Sample sizes reported in Table II
SHIROIWA_US_SAMPLE_SIZE = 1000

# Scenario identifiers for the various WTP exercises
SCENARIO_ORDER = ["sel", "sel5", "fam", "soc"]
SCENARIO_LABELS = {
    "sel": "WTPsel",
    "sel5": "WTP5sel",
    "fam": "WTPfam",
    "soc": "WTPsoc",
}

IMPLICIT_DISCOUNT_RATE_REF = 0.032

# Bid schedule expressed in JPY (Table I). The paper specifies an exchange
# rate of roughly 100 Japanese yen for one US dollar in 2008.
JPY_TO_USD = 1.0 / 100.0

FIRST_BIDS_JPY = [500_000, 1_000_000, 2_500_000, 5_000_000, 7_500_000, 10_000_000]
SECOND_BIDS_LOW_JPY = [250_000, 500_000, 1_000_000, 2_500_000, 5_000_000, 7_500_000]
SECOND_BIDS_HIGH_JPY = [1_000_000, 2_500_000, 5_000_000, 7_500_000, 10_000_000, 15_000_000]

FIRST_BIDS_USD = [int(b * JPY_TO_USD) for b in FIRST_BIDS_JPY]
SECOND_BIDS_LOW_USD = [int(b * JPY_TO_USD) for b in SECOND_BIDS_LOW_JPY]
SECOND_BIDS_HIGH_USD = [int(b * JPY_TO_USD) for b in SECOND_BIDS_HIGH_JPY]

# Maximum amount respondents were allowed to type in the paper survey
MAX_WTP_USD = int(50_000_000 * JPY_TO_USD)
CONTINUOUS_WTP_INPUT_CAP_USD = MAX_WTP_USD

BID_TO_SECOND_BOUNDS = {
    first: (SECOND_BIDS_LOW_USD[idx], SECOND_BIDS_HIGH_USD[idx])
    for idx, first in enumerate(FIRST_BIDS_USD)
}

# Parametric integration caps described in Shiroiwa et al. (2010) Section 2.3.2
WTPPAR_TMAX_USD = int(15_000_000 * JPY_TO_USD)   # 15 million JPY
WTPEXT_TMAX_USD = MAX_WTP_USD                     # 50 million JPY
DBDC_MAX_BID_USD = WTPPAR_TMAX_USD


US_RESULTS = {
    "turnbull": {
        "point": 62_000,
        "ci": (57_000, 66_000),
    },
    "parametric": {
        "median": 31_000,
        "median_ci": (25_000, 37_000),
        "mean": 60_000,
        "mean_ci": (56_000, 64_000),
        "ext_mean": 115_000,
        "ext_mean_ci": (97_000, 131_000),
    },
    "boundaries": {
        "median": 30_000,
        "turnbull": 60_000,
        "ext": 120_000,
    },
}

US_TURNBULL_REFERENCES = {
    "sel": {
        "point": 62_000,
        "ci": (52_000, 69_000),
    },
    "sel5": {
        "point": 52_000,
        "ci": (48_000, 56_000),
    },
    "fam": {
        "point": 69_000,
        "ci": (65_000, 74_000),
    },
    "soc": {
        "point": 96_000,
        "ci": (92_000, 101_000),
    },
}
