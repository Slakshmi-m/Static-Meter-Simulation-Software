"""Error measures. error % = (reading - true) / true * 100.

Where the true value is near zero (P at 90/270 degrees, Q1 at 0/180 degrees) that ratio blows
up, so the error is also given as a share of the apparent power S. The +/-0.5 % limit is a
yardstick from the reference paper (EN 50470-3 has not been read).
"""
from __future__ import annotations

LIMIT_PCT = 0.5
NEAR_ZERO = 0.01      # |true| < 1 % of S counts as near zero


def error_pct(reading: float, true: float) -> float:
    return float("nan") if abs(true) < 1e-12 else (reading - true) / true * 100.0


def error_pct_of_s(reading: float, true: float, s: float) -> float:
    return float("nan") if s < 1e-12 else (reading - true) / s * 100.0


def is_near_zero(true: float, s: float) -> bool:
    return abs(true) < NEAR_ZERO * s
