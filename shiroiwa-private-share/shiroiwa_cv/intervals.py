"""
Helpers for deriving WTP intervals from double-bounded responses.
"""

from __future__ import annotations

from typing import Tuple

from .constants import BID_TO_SECOND_BOUNDS, MAX_WTP_USD


def derive_interval_bounds(
    first_bid_usd: int,
    q1_answer: str,
    second_bid_usd: int,
    q2_answer: str,
) -> Tuple[int, int]:
    """
    Convert the pair of yes/no responses into a WTP interval (lower, upper].
    Lower bound is inclusive, upper bound is exclusive except for the max cap.
    """

    try:
        second_low, second_high = BID_TO_SECOND_BOUNDS[first_bid_usd]
    except KeyError as exc:
        raise ValueError(f"Unsupported first bid value: {first_bid_usd}") from exc

    q1_yes = q1_answer.lower().startswith("y")
    q2_yes = q2_answer.lower().startswith("y")

    if q1_yes:
        if q2_yes:
            lower = second_high
            upper = MAX_WTP_USD  # sentinel to mark right-censored response
        else:
            lower = first_bid_usd
            upper = second_high
    else:
        if q2_yes:
            lower = second_low
            upper = first_bid_usd
        else:
            lower = 0
            upper = second_low

    if upper < lower:
        raise ValueError(f"Invalid interval derived: [{lower}, {upper}) for respondent.")

    return lower, upper
