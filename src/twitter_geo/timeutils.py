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


def to_local(cst_ts: pd.Series, tz_code: pd.Series) -> pd.Series:
    """Convert CST timestamps to local time given timezone codes."""
    offsets = tz_code.map(TZ_OFFSET_HOURS)
    return cst_ts + pd.to_timedelta(offsets, unit="h")


def coverage_mask(df: pd.DataFrame) -> pd.Series:
    """Return a boolean Series: True for rows whose (tz_code, local_date, local_hour)
    cell is completely covered by the CST observation window.

    A local hour H on local date D for timezone code Z is fully covered iff
    the entire CST interval that maps to it falls within [CST_START, CST_END].
    The CST interval for local hour H is:
        cst_start_of_hour = local_start_of_hour - offset
        cst_end_of_hour   = cst_start_of_hour + 59min59sec
    Both must be within [CST_START, CST_END].
    """
    offset_hours = df["tz_code"].map(TZ_OFFSET_HOURS)

    # Start of the local hour in local time, then convert to CST
    local_hour_start = (
        pd.to_datetime(df["local_date"].astype(str))
        + pd.to_timedelta(df["local_hour"], unit="h")
    )
    cst_hour_start = local_hour_start - pd.to_timedelta(offset_hours, unit="h")
    cst_hour_end = cst_hour_start + pd.Timedelta(minutes=59, seconds=59)

    return (cst_hour_start >= CST_START) & (cst_hour_end <= CST_END)


def local_day_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Count fully covered local days per (tz_code, is_weekend_local).

    Returns a DataFrame with columns: tz_code, is_weekend_local, n_days.
    Only counts days where every hour 0-23 is fully covered.
    """
    # Build the set of all (tz_code, local_date, local_hour) that are covered
    covered = coverage_mask(df)
    covered_cells = (
        df.loc[covered, ["tz_code", "local_date", "local_hour"]]
        .drop_duplicates()
    )

    # A day is fully covered if it has all 24 hours present
    hours_per_day = (
        covered_cells.groupby(["tz_code", "local_date"])["local_hour"]
        .nunique()
        .reset_index(name="n_hours")
    )
    full_days = hours_per_day.loc[hours_per_day["n_hours"] == 24].copy()
    full_days["local_date_dt"] = pd.to_datetime(full_days["local_date"].astype(str))
    full_days["is_weekend_local"] = full_days["local_date_dt"].dt.dayofweek.isin([5, 6])

    result = (
        full_days.groupby(["tz_code", "is_weekend_local"])
        .size()
        .reset_index(name="n_days")
    )
    return result
