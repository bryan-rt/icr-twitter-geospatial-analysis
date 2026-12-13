"""CST/local time conversion, coverage mask, and day-type helpers."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd

# Offset from CST to local time, in hours.
# 1=Eastern (+1), 2=Central (0), 3=Mountain (-1), 4=Pacific (-2).
TZ_OFFSET_HOURS: dict[int, int] = {1: 1, 2: 0, 3: -1, 4: -2}

# The CST observation window boundaries.
CST_START = pd.Timestamp("2013-01-12 00:00:00")
CST_END = pd.Timestamp("2013-01-18 23:59:59")

# The analysis week in local dates (same for every zone).
ANALYSIS_DATES: list[datetime.date] = [
    datetime.date(2013, 1, d) for d in range(12, 19)
]
_ANALYSIS_SET = frozenset(ANALYSIS_DATES)


def to_local(cst_ts: pd.Series, tz_code: pd.Series) -> pd.Series:
    """Convert CST timestamps to local time given timezone codes."""
    offsets = tz_code.map(TZ_OFFSET_HOURS)
    return cst_ts + pd.to_timedelta(offsets, unit="h")


def coverage_mask(df: pd.DataFrame) -> pd.Series:
    """True for rows whose local hour is completely covered by the CST window.

    A local hour is fully covered when its entire 60-minute span, converted
    back to CST, falls within [CST_START, CST_END].
    """
    offset_hours = df["tz_code"].map(TZ_OFFSET_HOURS)
    local_hour_start = df["local_ts"].dt.floor("h")
    cst_hour_start = local_hour_start - pd.to_timedelta(offset_hours, unit="h")
    cst_hour_end = cst_hour_start + pd.Timedelta(minutes=59, seconds=59)
    return (cst_hour_start >= CST_START) & (cst_hour_end <= CST_END)


def in_analysis_week(df: pd.DataFrame) -> pd.Series:
    """True for rows whose local_date is within ANALYSIS_DATES (Jan 12-18)."""
    return df["local_date"].isin(_ANALYSIS_SET)


def covered_hours_by_date() -> pd.DataFrame:
    """Analytical: for each (tz_code, local_date), how many of the 24 hours are covered.

    Covers Jan 11-19 (wider than analysis week to show edge effects).
    Returns DataFrame with columns: tz_code, local_date, n_hours.
    """
    edge_dates = [datetime.date(2013, 1, d) for d in range(11, 20)]
    rows = []
    for tz_code, offset in TZ_OFFSET_HOURS.items():
        for date in edge_dates:
            n = 0
            for hour in range(24):
                local_start = pd.Timestamp(date) + pd.Timedelta(hours=hour)
                cst_start = local_start - pd.Timedelta(hours=offset)
                cst_end = cst_start + pd.Timedelta(minutes=59, seconds=59)
                if cst_start >= CST_START and cst_end <= CST_END:
                    n += 1
            rows.append({"tz_code": tz_code, "local_date": date, "n_hours": n})
    return pd.DataFrame(rows)


def covered_day_counts() -> pd.DataFrame:
    """Analytical count of fully-covered days per (tz_code, is_weekend_local, local_hour).

    For each timezone, each of the 24 local hours, and each of the 7 analysis
    dates, check whether that local hour is fully covered by the CST window.
    Returns a DataFrame with columns tz_code, is_weekend_local, local_hour, n_days.
    """
    rows = []
    for tz_code, offset in TZ_OFFSET_HOURS.items():
        for hour in range(24):
            for date in ANALYSIS_DATES:
                local_start = pd.Timestamp(date) + pd.Timedelta(hours=hour)
                cst_start = local_start - pd.Timedelta(hours=offset)
                cst_end = cst_start + pd.Timedelta(minutes=59, seconds=59)
                if cst_start >= CST_START and cst_end <= CST_END:
                    is_weekend = date.weekday() in (5, 6)  # Sat=5, Sun=6
                    rows.append({
                        "tz_code": tz_code,
                        "is_weekend_local": is_weekend,
                        "local_hour": hour,
                    })

    result = (
        pd.DataFrame(rows)
        .groupby(["tz_code", "is_weekend_local", "local_hour"])
        .size()
        .reset_index(name="n_days")
    )
    return result
