"""
Aggregate statistics for the simulated willingness-to-pay distribution.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

try:
    import statsmodels.api as sm
except Exception:  # pragma: no cover - statsmodels optional
    sm = None

try:
    from scipy import optimize
except Exception:  # pragma: no cover - scipy optional
    optimize = None

from .constants import (
    BID_TO_SECOND_BOUNDS,
    DBDC_MAX_BID_USD,
    IMPLICIT_DISCOUNT_RATE_REF,
    MAX_WTP_USD,
    SCENARIO_LABELS,
    SCENARIO_ORDER,
    US_RESULTS,
    US_TURNBULL_REFERENCES,
    WTPPAR_TMAX_USD,
    WTPEXT_TMAX_USD,
)
from .respondents import SyntheticUSRespondent


REGRESSION_ROW_ORDER: Sequence[Tuple[str, str]] = (
    ("gender", "Gender"),
    ("age_z30", "AgeZ30"),
    ("age_z40", "AgeZ40"),
    ("age_z50", "AgeZ50"),
    ("household_income", "Household income"),
    ("college_or_higher", "Graduation from 4-year college or university"),
    ("occ_company_or_self_employed", "Company employee or self-employed worker"),
    ("occ_contract_or_temp", "Contract or temporary worker"),
    ("occ_part_time", "Part-time worker"),
    ("occ_homemaker", "Homemaker"),
    ("occ_unemployed", "Unemployed"),
    ("occ_retired", "Retired"),
)


def summarize_results(respondents: List[SyntheticUSRespondent]) -> Dict[str, Any]:
    scenario_intervals: Dict[str, List[Tuple[int, int]]] = {}
    scenario_continuous_values: Dict[str, List[int]] = {}
    for scenario in SCENARIO_ORDER:
        intervals: List[Tuple[int, int]] = []
        continuous_values: List[int] = []
        for resp in respondents:
            record = resp.scenario_records.get(scenario)
            if record and record.interval_lower_usd is not None and record.interval_upper_usd is not None:
                intervals.append((record.interval_lower_usd, record.interval_upper_usd))
            if record and record.continuous_wtp_usd is not None:
                continuous_values.append(record.continuous_wtp_usd)
        scenario_intervals[scenario] = intervals
        scenario_continuous_values[scenario] = continuous_values

    primary_intervals = scenario_intervals.get("sel", [])
    if not primary_intervals:
        raise ValueError("No interval data available for WTPsel scenario.")

    grid_cap = DBDC_MAX_BID_USD
    turnbull_primary = _turnbull_estimates(primary_intervals, grid_cap)
    weibull = _weibull_estimates(primary_intervals, grid_cap)
    boot = _bootstrap_summaries(primary_intervals, grid_cap)
    turnbull_ci = _turnbull_mean_ci(turnbull_primary)

    scenario_stats: Dict[str, Dict[str, Any] | None] = {}
    for scenario, intervals in scenario_intervals.items():
        if not intervals:
            scenario_stats[scenario] = None
            continue
        turn = _turnbull_estimates(intervals, grid_cap)
        scenario_stats[scenario] = {
            "mean": turn["mean"],
            "median": turn["median"],
            "ci": _turnbull_mean_ci(turn),
            "count": len(intervals),
        }

    scenario_continuous_stats: Dict[str, Dict[str, Any] | None] = {}
    for scenario, values in scenario_continuous_values.items():
        if not values:
            scenario_continuous_stats[scenario] = None
            continue
        arr = np.array(values, dtype=float)
        scenario_continuous_stats[scenario] = {
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "count": len(values),
            "cap_hits": sum(1 for value in values if value >= MAX_WTP_USD),
        }

    summary: Dict[str, Any] = {
        "n_agents": len(primary_intervals),
        "scenario_turnbull": scenario_stats,
        "scenario_continuous": scenario_continuous_stats,
        "turnbull_mean_wtp_usd": turnbull_primary["mean"],
        "turnbull_median_wtp_usd": turnbull_primary["median"],
        "turnbull_mean_ci": turnbull_ci,
        "weibull_shape": weibull["shape"],
        "weibull_scale": weibull["scale"],
        "weibull_mean_wtp_usd": weibull["mean"],
        "weibull_median_wtp_usd": weibull["median"],
        "weibull_mean_ci": boot["weibull_mean_ci"],
        "weibull_median_ci": boot["weibull_median_ci"],
        "weibull_trunc_mean_150k_usd": weibull["mean_trunc_150k"],
        "weibull_trunc_mean_150k_ci": boot["weibull_trunc_mean_150k_ci"],
        "weibull_trunc_mean_500k_usd": weibull["mean_trunc_500k"],
        "weibull_trunc_mean_500k_ci": boot["weibull_trunc_mean_500k_ci"],
    }
    summary.update({
        "shiroiwa_turnbull_mean_usd": US_RESULTS["turnbull"]["point"],
        "shiroiwa_turnbull_mean_ci": US_RESULTS["turnbull"]["ci"],
        "shiroiwa_wtpmed_usd": US_RESULTS["parametric"]["median"],
        "shiroiwa_wtpmed_ci": US_RESULTS["parametric"]["median_ci"],
        "shiroiwa_wtppar_usd": US_RESULTS["parametric"]["mean"],
        "shiroiwa_wtppar_ci": US_RESULTS["parametric"]["mean_ci"],
        "shiroiwa_wtpext_usd": US_RESULTS["parametric"]["ext_mean"],
        "shiroiwa_wtpext_ci": US_RESULTS["parametric"]["ext_mean_ci"],
    })
    if scenario_stats.get("sel") and scenario_stats.get("sel5"):
        mean_sel = scenario_stats["sel"]["mean"]
        mean_sel5 = scenario_stats["sel5"]["mean"]
        if mean_sel > 0 and mean_sel5 > 0:
            summary["implicit_discount_rate"] = (mean_sel / mean_sel5) ** (1 / 5) - 1
        else:
            summary["implicit_discount_rate"] = None
    else:
        summary["implicit_discount_rate"] = None
    summary["sel_bidding_game_regression"] = _fit_sel_bidding_game_regression(respondents)
    return summary


def format_summary(summary: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("========== LLM-based WTP per QALY (US sample) ==========")
    lines.append(f"Number of agents with valid intervals: {summary['n_agents']}")

    scenario_stats = summary["scenario_turnbull"]
    lines.append("")
    lines.append("Turnbull method")
    for scenario in SCENARIO_ORDER:
        stats = scenario_stats.get(scenario)
        label = SCENARIO_LABELS.get(scenario, scenario)
        if not stats:
            lines.append(f"{label}: no valid intervals collected.")
            continue
        ci = stats["ci"]
        lines.append(
            f"{label:7}: {int(round(stats['mean'])):,} USD "
            f"(95% CI {_format_ci(ci)})"
        )

    continuous_stats = summary.get("scenario_continuous", {})
    if any(continuous_stats.get(scenario) for scenario in SCENARIO_ORDER):
        lines.append("")
        lines.append("Continuous bidding game")
        for scenario in SCENARIO_ORDER:
            stats = continuous_stats.get(scenario)
            label = SCENARIO_LABELS.get(scenario, scenario)
            if not stats:
                lines.append(f"{label}: no valid maximum WTP values collected.")
                continue
            lines.append(
                f"{label:7}: mean {int(round(stats['mean'])):,} USD, "
                f"median {int(round(stats['median'])):,} USD "
                f"(n={stats['count']}, cap hits={stats['cap_hits']})"
            )

    regression = summary.get("sel_bidding_game_regression")
    if regression:
        lines.append("")
        lines.append("Bidding game regression (US, WTPsel)")
        lines.append(f"Outcome: {regression['outcome_label']}")
        lines.append(f"Observations used: {regression['n_obs']}")
        lines.append("")
        lines.append(f"{'Parameter':50} {'Coefficient':>12} {'p':>10}")
        for row in regression["rows"]:
            lines.append(
                f"{row['label'][:50]:50} "
                f"{_format_regression_value(row['coefficient']):>12} "
                f"{_format_p_value(row['p_value']):>10}"
            )
        if regression.get("notes"):
            lines.append("")
            lines.append("Notes:")
            for note in regression["notes"]:
                lines.append(f"- {note}")

    lines.append("")
    lines.append("Weibull method")
    ci_tm = summary["weibull_median_ci"]
    ci_par = summary["weibull_trunc_mean_150k_ci"]
    ci_ext = summary["weibull_trunc_mean_500k_ci"]
    lines.append(
        f"WTPmed : {int(round(summary['weibull_median_wtp_usd'])):,} USD "
        f"(95% CI {_format_ci(ci_tm)})"
    )
    lines.append(
        f"WTPpar : {int(round(summary['weibull_trunc_mean_150k_usd'])):,} USD "
        f"(95% CI {_format_ci(ci_par)})"
    )
    lines.append(
        f"WTPext : {int(round(summary['weibull_trunc_mean_500k_usd'])):,} USD "
        f"(95% CI {_format_ci(ci_ext)})"
    )
    if summary.get("implicit_discount_rate") is not None:
        rate = summary["implicit_discount_rate"] * 100
        lines.append(
            f"\nImplicit discount rate (WTPsel vs WTP5sel): {rate:.2f}% "
            f"(Reference: {IMPLICIT_DISCOUNT_RATE_REF*100:.1f}%)"
        )

    lines.append("")
    lines.append("--- Shiroiwa et al. (2010) reported WTPsel (U.S.) ---")
    lines.append("")
    lines.append("Turnbull method")
    for scenario in SCENARIO_ORDER:
        label = SCENARIO_LABELS.get(scenario, scenario)
        if scenario == "sel":
            ci_ref = US_RESULTS["turnbull"]["ci"]
            point = US_RESULTS["turnbull"]["point"]
            lines.append(
                f"{label:7}: {point:,} USD "
                f"(95% CI {_format_ci(ci_ref)})"
            )
        else:
            ref = US_TURNBULL_REFERENCES.get(scenario)
            if not ref:
                continue
            ci_ref = ref["ci"]
            lines.append(
                f"{label:7}: {ref['point']:,} USD "
                f"(95% CI {_format_ci(ci_ref)})"
            )

    lines.append("")
    lines.append("Weibull method")
    ci_m = summary["shiroiwa_wtpmed_ci"]
    lines.append(
        f"WTPmed : {summary['shiroiwa_wtpmed_usd']:,} USD "
        f"(95% CI {_format_ci(ci_m)})"
    )
    ci_p = summary["shiroiwa_wtppar_ci"]
    lines.append(
        f"WTPpar : {summary['shiroiwa_wtppar_usd']:,} USD "
        f"(95% CI {_format_ci(ci_p)})"
    )
    ci_e = summary["shiroiwa_wtpext_ci"]
    lines.append(
        f"WTPext : {summary['shiroiwa_wtpext_usd']:,} USD "
        f"(95% CI {_format_ci(ci_e)})"
    )
    return "\n".join(lines)


def print_summary(summary: Dict[str, Any]) -> None:
    print()
    print(format_summary(summary))


def _format_ci(ci: Sequence[float] | Sequence[int] | None) -> str:
    if not ci or len(ci) != 2:
        return "NA"
    lower, upper = ci
    if lower is None or upper is None:
        return "NA"
    if not math.isfinite(lower) or not math.isfinite(upper):
        return "NA"
    return f"{int(round(lower)):,}–{int(round(upper)):,}"


def _format_regression_value(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "NA"
    return f"{value:.3f}"


def _format_p_value(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "NA"
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def _income_band_representative_usd(income_band: str) -> float | None:
    mapping = {
        "<10": 5_000.0,
        "10-30": 20_000.0,
        "30-50": 40_000.0,
        "50-70": 60_000.0,
        "70-100": 85_000.0,
        "100-150": 125_000.0,
        ">=150": 150_000.0,
        "unknown": None,
    }
    return mapping.get(income_band)


def _fit_sel_bidding_game_regression(
    respondents: Sequence[SyntheticUSRespondent],
) -> Dict[str, Any] | None:
    if sm is None:
        return {
            "outcome_label": "ln(WTPsel continuous bidding value + 1)",
            "n_obs": 0,
            "rows": [
                {"name": name, "label": label, "coefficient": None, "p_value": None}
                for name, label in REGRESSION_ROW_ORDER
            ],
            "notes": ["Regression table unavailable because statsmodels is not installed."],
        }

    rows: List[Dict[str, float]] = []
    for resp in respondents:
        record = resp.scenario_records.get("sel")
        if record is None or record.continuous_wtp_usd is None:
            continue

        representative_income = _income_band_representative_usd(resp.income_band)
        row = {
            "outcome": math.log(record.continuous_wtp_usd + 1.0),
            "gender": 1.0 if resp.gender.strip().lower() == "female" else 0.0,
            "age_z30": 1.0 if resp.age_group in {"30-39", "40-49", "50-59"} else 0.0,
            "age_z40": 1.0 if resp.age_group in {"40-49", "50-59"} else 0.0,
            "age_z50": 1.0 if resp.age_group == "50-59" else 0.0,
            "household_income": (
                math.log(representative_income)
                if representative_income is not None and representative_income > 0
                else np.nan
            ),
            "college_or_higher": 1.0 if resp.education_level == "college_or_higher" else 0.0,
            "occ_company_or_self_employed": (
                1.0 if resp.occupation == "company_or_self_employed" else 0.0
            ),
            "occ_contract_or_temp": 1.0 if resp.occupation == "contract_or_temp" else 0.0,
            "occ_part_time": 1.0 if resp.occupation == "part_time" else 0.0,
            "occ_homemaker": 1.0 if resp.occupation == "homemaker" else 0.0,
            "occ_unemployed": 1.0 if resp.occupation == "unemployed" else 0.0,
            "occ_retired": 1.0 if resp.occupation == "retired" else 0.0,
        }
        rows.append(row)

    if not rows:
        return None

    feature_rows = {name: label for name, label in REGRESSION_ROW_ORDER}
    included_features: List[str] = []
    for name in feature_rows:
        values = np.array([row[name] for row in rows], dtype=float)
        if np.all(np.isnan(values)):
            continue
        finite_values = values[~np.isnan(values)]
        if finite_values.size == 0:
            continue
        if np.unique(finite_values).size <= 1:
            continue
        included_features.append(name)

    if not included_features:
        return {
            "outcome_label": "ln(WTPsel continuous bidding value + 1)",
            "n_obs": 0,
            "rows": [
                {"name": name, "label": label, "coefficient": None, "p_value": None}
                for name, label in REGRESSION_ROW_ORDER
            ],
            "notes": ["No usable predictors were available for the regression table."],
        }

    design_rows: List[Dict[str, float]] = []
    for row in rows:
        if any(np.isnan(row[name]) for name in included_features):
            continue
        design_rows.append(row)

    if not design_rows:
        return {
            "outcome_label": "ln(WTPsel continuous bidding value + 1)",
            "n_obs": 0,
            "rows": [
                {"name": name, "label": label, "coefficient": None, "p_value": None}
                for name, label in REGRESSION_ROW_ORDER
            ],
            "notes": ["All candidate rows were dropped because at least one included predictor was missing."],
        }

    y = np.array([row["outcome"] for row in design_rows], dtype=float)
    x_matrix = np.array(
        [[row[name] for name in included_features] for row in design_rows],
        dtype=float,
    )
    x_design = sm.add_constant(x_matrix, has_constant="add")
    model = sm.OLS(y, x_design).fit()

    coefficients = {}
    p_values = {}
    for idx, name in enumerate(included_features, start=1):
        coefficients[name] = float(model.params[idx]) if idx < len(model.params) else None
        p_values[name] = float(model.pvalues[idx]) if idx < len(model.pvalues) else None

    regression_rows = []
    for name, label in REGRESSION_ROW_ORDER:
        regression_rows.append(
            {
                "name": name,
                "label": label,
                "coefficient": coefficients.get(name),
                "p_value": p_values.get(name),
            }
        )

    notes = [
        "Model follows the paper's exploratory form: dependent variable is ln(WTPsel by continuous bidding game + 1).",
        "Gender is coded as 1 for female and 0 for male.",
        "Household income is entered as log of a representative annual USD amount from each income band; 'unknown' income rows are excluded.",
        "Occupation coefficients are relative to the omitted reference category 'other'.",
    ]

    return {
        "outcome_label": "ln(WTPsel continuous bidding value + 1)",
        "n_obs": len(design_rows),
        "rows": regression_rows,
        "notes": notes,
        "r_squared": float(model.rsquared) if math.isfinite(model.rsquared) else None,
    }


# ----------------------------------------------------------------------
# Turnbull estimator
# ----------------------------------------------------------------------
def _turnbull_design_cuts(max_value: int) -> np.ndarray:
    cuts = {0, max_value}
    for first, (second_low, second_high) in BID_TO_SECOND_BOUNDS.items():
        cuts.add(first)
        cuts.add(second_low)
        cuts.add(second_high)
    return np.array(sorted(cuts), dtype=float)


def _turnbull_estimates(intervals: Sequence[Tuple[int, int]], max_value: int) -> Dict[str, Any]:
    cuts_arr = _turnbull_design_cuts(max_value)
    cells = [(cuts_arr[i], cuts_arr[i + 1]) for i in range(len(cuts_arr) - 1)]
    m = len(cells)
    tail_idx = m
    p = np.full(m + 1, 1.0 / (m + 1))

    obs_cells: List[List[int]] = []
    for lower, upper in intervals:
        lower = max(0, lower)
        upper_raw = upper
        upper_capped = min(max_value, upper_raw)
        is_right_censored = upper_raw >= MAX_WTP_USD

        if is_right_censored:
            if lower >= max_value:
                idxs = [tail_idx]
            else:
                idxs = [
                    idx
                    for idx, (_, b) in enumerate(cells)
                    if b > lower
                ]
                idxs.append(tail_idx)
        else:
            if upper_capped < lower:
                raise ValueError(f"Invalid interval: lower {lower} exceeds upper {upper_capped}.")
            idxs = [
                idx
                for idx, (a, b) in enumerate(cells)
                if a >= lower and b <= upper_capped
            ]
            if not idxs:
                raise ValueError(
                    f"Interval [{lower}, {upper_capped}] does not align with bid grid."
                )
        obs_cells.append(idxs)

    n = len(obs_cells)
    if n == 0:
        raise ValueError("No valid intervals for Turnbull estimation.")

    for _ in range(1000):
        new_p = np.zeros(m + 1)
        for idxs in obs_cells:
            denom = p[idxs].sum()
            if denom <= 0:
                denom = 1e-12
            new_p[idxs] += p[idxs] / denom
        new_p /= n
        if np.max(np.abs(new_p - p)) < 1e-6:
            p = new_p
            break
        p = new_p

    p = np.clip(p, 1e-12, None)
    p /= p.sum()

    cell_probs = p[:-1]
    cdf = np.concatenate(([0.0], np.cumsum(cell_probs)))
    surv = 1.0 - cdf
    mean = float(0.5 * np.sum((surv[1:] + surv[:-1]) * np.diff(cuts_arr)))
    median = float(_quantile_from_cdf(cuts_arr, cdf, 0.5))

    return {
        "mean": mean,
        "median": median,
        "obs_cells": obs_cells,
        "cuts": cuts_arr,
        "max_value": max_value,
        "n_cells": m,
        "probs": p,
    }


def _quantile_from_cdf(cuts: np.ndarray, cdf: np.ndarray, q: float) -> float:
    idx = np.searchsorted(cdf, q, side="left")
    if idx >= len(cuts):
        idx = len(cuts) - 1
    return cuts[idx]


# ----------------------------------------------------------------------
# Weibull parametric fit (interval-censored likelihood)
# ----------------------------------------------------------------------
def _weibull_estimates(intervals: Sequence[Tuple[int, int]], max_value: int) -> Dict[str, float]:
    shape_candidates = np.linspace(0.3, 5.0, 60)
    scale_candidates = np.linspace(max_value / 50, max_value * 1.5, 80)

    best_ll = -math.inf
    best_shape = 1.0
    best_scale = max_value / 2

    for shape in shape_candidates:
        for scale in scale_candidates:
            ll = _weibull_loglik(intervals, shape, scale, max_value)
            if ll > best_ll:
                best_ll = ll
                best_shape = shape
                best_scale = scale

    # local refinement around the best coarse grid point
    shape_candidates = np.linspace(max(0.1, best_shape - 0.5), best_shape + 0.5, 40)
    scale_low = max(max_value / 100, best_scale / 2)
    scale_high = min(max_value * 3, best_scale * 1.5)
    scale_candidates = np.linspace(scale_low, scale_high, 60)

    for shape in shape_candidates:
        for scale in scale_candidates:
            ll = _weibull_loglik(intervals, shape, scale, max_value)
            if ll > best_ll:
                best_ll = ll
                best_shape = shape
                best_scale = scale

    if optimize is not None:
        def neg_ll(params: np.ndarray) -> float:
            shape, scale = params
            return -_weibull_loglik(intervals, float(shape), float(scale), max_value)

        bounds = [(0.05, 10.0), (max_value / 1_000.0, max_value * 10.0)]
        x0 = np.array([best_shape, best_scale], dtype=float)
        try:
            res = optimize.minimize(
                neg_ll,
                x0=x0,
                method="L-BFGS-B",
                bounds=bounds,
            )
            if res.success and np.isfinite(res.fun):
                best_shape = float(res.x[0])
                best_scale = float(res.x[1])
                best_ll = -float(res.fun)
        except Exception:
            pass

    mean = best_scale * math.gamma(1.0 + 1.0 / best_shape)
    median = best_scale * (math.log(2.0) ** (1.0 / best_shape))

    return {
        "shape": best_shape,
        "scale": best_scale,
        "mean": mean,
        "median": median,
        "mean_trunc_150k": _truncated_weibull_mean(best_shape, best_scale, WTPPAR_TMAX_USD),
        "mean_trunc_500k": _truncated_weibull_mean(best_shape, best_scale, WTPEXT_TMAX_USD),
    }


def _weibull_loglik(
    intervals: Sequence[Tuple[int, int]],
    shape: float,
    scale: float,
    max_value: int,
) -> float:
    if shape <= 0 or scale <= 0:
        return -math.inf

    eps = 1e-12
    ll = 0.0
    for lower, upper in intervals:
        lower = max(0, lower)
        upper_raw = upper
        upper_capped = min(max_value, upper_raw)
        is_right_censored = upper_raw >= MAX_WTP_USD
        if (not is_right_censored) and (upper_raw > max_value):
            raise ValueError(
                f"Upper bound {upper_raw} exceeds max bid grid {max_value} without right-censoring."
            )

        if is_right_censored:
            prob = max(1.0 - _weibull_cdf(lower, shape, scale), eps)
        else:
            prob = max(_weibull_cdf(upper_capped, shape, scale) - _weibull_cdf(lower, shape, scale), eps)
        ll += math.log(prob)
    return ll


def _weibull_cdf(x: float, shape: float, scale: float) -> float:
    if x <= 0:
        return 0.0
    return 1.0 - math.exp(-((x / scale) ** shape))


def _truncated_weibull_mean(shape: float, scale: float, upper: float) -> float:
    if upper <= 0:
        return 0.0
    try:
        from scipy import special
        t = (upper / scale) ** shape
        return float((scale / shape) * special.gamma(1.0 / shape) * special.gammainc(1.0 / shape, t))
    except Exception:
        xs = np.linspace(0, upper, 2000)
        surv = np.exp(-((xs / scale) ** shape))
        return float(np.trapz(surv, xs))


def _bootstrap_summaries(intervals: Sequence[Tuple[int, int]], max_value: int, n_boot: int = 200) -> Dict[str, Tuple[float, float]]:
    if len(intervals) < 2:
        return {
            "weibull_mean_ci": (math.nan, math.nan),
            "weibull_median_ci": (math.nan, math.nan),
            "weibull_trunc_mean_150k_ci": (math.nan, math.nan),
            "weibull_trunc_mean_500k_ci": (math.nan, math.nan),
        }

    rng = np.random.default_rng(seed=1234)

    weib_means = []
    weib_medians = []
    weib_trunc_par = []
    weib_trunc_ext = []

    intervals_list = list(intervals)
    for _ in range(n_boot):
        sample = [intervals_list[idx] for idx in rng.integers(0, len(intervals_list), size=len(intervals_list))]
        try:
            weib = _weibull_estimates(sample, max_value)
        except Exception:
            continue
        weib_means.append(weib["mean"])
        weib_medians.append(weib["median"])
        weib_trunc_par.append(weib["mean_trunc_150k"])
        weib_trunc_ext.append(weib["mean_trunc_500k"])

    def ci(arr: List[float]) -> Tuple[float, float]:
        if not arr:
            return (math.nan, math.nan)
        qs = np.quantile(np.asarray(arr, dtype=float), [0.025, 0.975])
        return float(qs[0]), float(qs[1])

    return {
        "weibull_mean_ci": ci(weib_means),
        "weibull_median_ci": ci(weib_medians),
        "weibull_trunc_mean_150k_ci": ci(weib_trunc_par),
        "weibull_trunc_mean_500k_ci": ci(weib_trunc_ext),
    }


def _turnbull_mean_ci(turnbull_result: Dict[str, Any]) -> Tuple[float, float]:
    mean = float(turnbull_result.get("mean", math.nan))
    obs_cells: List[List[int]] = turnbull_result.get("obs_cells", [])
    cuts = np.asarray(turnbull_result.get("cuts", []), dtype=float)
    probs = np.asarray(turnbull_result.get("probs", []), dtype=float)
    if probs.size == 0 or cuts.size == 0 or not obs_cells:
        return (math.nan, math.nan)
    n_cells = probs.size - 1
    if n_cells <= 0:
        return mean, mean

    info = _turnbull_observed_info(obs_cells, probs)
    if info.size == 0 or not np.any(info):
        return (math.nan, math.nan)
    cov = _constrained_covariance_from_info(info)
    if not np.all(np.isfinite(cov)):
        return (math.nan, math.nan)
    grad = _turnbull_mean_gradient(cuts)
    var_mean = float(grad @ cov @ grad)
    if not math.isfinite(var_mean) or var_mean <= 0:
        return (math.nan, math.nan)
    se = math.sqrt(var_mean)
    return mean - 1.96 * se, mean + 1.96 * se


def _turnbull_observed_info(obs_cells: List[List[int]], probs: np.ndarray) -> np.ndarray:
    r = len(probs)
    info = np.zeros((r, r), dtype=float)
    for idxs in obs_cells:
        prob = probs[idxs].sum()
        if prob <= 0:
            continue
        coeff = 1.0 / (prob ** 2)
        for i in idxs:
            for j in idxs:
                info[i, j] += coeff
    return info


def _constrained_covariance_from_info(info: np.ndarray) -> np.ndarray:
    J = np.linalg.pinv(info, rcond=1e-12)
    a = np.ones((info.shape[0], 1), dtype=float)
    denom = float((a.T @ J @ a).item())
    if not math.isfinite(denom) or denom <= 0:
        return J
    cov = J - (J @ a @ a.T @ J) / denom
    return cov


def _turnbull_mean_gradient(cuts: np.ndarray) -> np.ndarray:
    widths = np.diff(cuts)
    m = len(widths)
    grad = np.zeros(m + 1, dtype=float)
    c = np.zeros(m + 1, dtype=float)
    c[0] = 0.5 * widths[0]
    for j in range(1, m):
        c[j] = 0.5 * (widths[j - 1] + widths[j])
    c[m] = 0.5 * widths[m - 1]
    grad[:m] = np.cumsum(c[:m])
    grad[m] = float(np.sum(widths))
    return grad
