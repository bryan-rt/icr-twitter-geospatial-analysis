"""Per-day averages, daily cycle, and weekend-effect helpers.

Core rule: aggregate counts by (tz_code, is_weekend_local, local_hour, [group]),
divide by covered_day_counts n_days for that (tz_code, is_weekend_local, local_hour),
THEN sum across timezones within a group.  Never divide by unique dates in the data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from twitter_geo.timeutils import covered_day_counts


def _get_cdc() -> pd.DataFrame:
    """covered_day_counts cached at module level."""
    return covered_day_counts()


def hourly_per_day_avg(
    df: pd.DataFrame,
    group_col: str | None = None,
) -> pd.DataFrame:
    """Per-covered-day average tweets by local hour, optionally by group.

    Uses in_week rows only. Divides raw counts by n_days from covered_day_counts
    for the matching (tz_code, is_weekend_local, local_hour), then sums across
    timezones within each (group, is_weekend_local, local_hour).

    Returns DataFrame with columns: [group_col,] is_weekend_local, local_hour, avg.
    """
    cdc = _get_cdc()

    sub = df[df["in_week"]].copy()
    group_keys = ["tz_code", "is_weekend_local", "local_hour"]
    if group_col:
        group_keys = [group_col] + group_keys

    raw = sub.groupby(group_keys).size().reset_index(name="n")
    raw = raw.merge(cdc, on=["tz_code", "is_weekend_local", "local_hour"], how="left")
    raw["avg_per_day"] = raw["n"] / raw["n_days"]

    # Sum across timezones
    sum_keys = ["is_weekend_local", "local_hour"]
    if group_col:
        sum_keys = [group_col] + sum_keys
    result = raw.groupby(sum_keys)["avg_per_day"].sum().reset_index(name="avg")
    return result


def daily_totals_cst(df: pd.DataFrame) -> pd.DataFrame:
    """Tweets per CST date — all 7 CST days are complete.

    Uses ALL rows (the CST window is complete for every timezone).
    Returns DataFrame with cst_date, tz_code (or 'all'), count.
    """
    by_tz = df.groupby(["cst_date", "tz_code"]).size().reset_index(name="count")
    national = df.groupby("cst_date").size().reset_index(name="count")
    national["tz_code"] = "all"
    return pd.concat([by_tz, national], ignore_index=True)


def weekend_weekday_ratio(
    df: pd.DataFrame,
    group_col: str | None = None,
) -> pd.DataFrame:
    """Weekend/weekday ratio of per-day averages by local hour.

    Returns DataFrame with [group_col,] local_hour, ratio, weekday_avg, weekend_avg.
    """
    avg = hourly_per_day_avg(df, group_col=group_col)
    keys = ["local_hour"]
    if group_col:
        keys = [group_col] + keys

    wd = avg[~avg["is_weekend_local"]].set_index(keys)["avg"]
    we = avg[avg["is_weekend_local"]].set_index(keys)["avg"]
    combined = pd.DataFrame({"weekday_avg": wd, "weekend_avg": we}).dropna()
    combined["ratio"] = combined["weekend_avg"] / combined["weekday_avg"]
    return combined.reset_index()


def daily_volume_ratio(
    df: pd.DataFrame,
    group_col: str | None = None,
) -> pd.DataFrame:
    """Weekend/weekday daily volume ratio: total weekend avg / total weekday avg.

    Returns DataFrame with [group_col,] weekday_total, weekend_total, ratio.
    """
    avg = hourly_per_day_avg(df, group_col=group_col)
    keys = ["is_weekend_local"]
    if group_col:
        keys = [group_col, "is_weekend_local"]

    totals = avg.groupby(keys)["avg"].sum().reset_index()
    if group_col:
        wd = totals[~totals["is_weekend_local"]].set_index(group_col)["avg"]
        we = totals[totals["is_weekend_local"]].set_index(group_col)["avg"]
        result = pd.DataFrame({"weekday_total": wd, "weekend_total": we})
    else:
        wd_val = totals.loc[~totals["is_weekend_local"], "avg"].values[0]
        we_val = totals.loc[totals["is_weekend_local"], "avg"].values[0]
        result = pd.DataFrame({"weekday_total": [wd_val], "weekend_total": [we_val]})
    result["ratio"] = result["weekend_total"] / result["weekday_total"]
    return result.reset_index()


def late_night_share(
    df: pd.DataFrame,
    group_col: str | None = None,
    hours: tuple[int, ...] = (0, 1, 2, 3),
) -> pd.DataFrame:
    """Share of daily tweets in given local hours (default 00:00-03:59).

    Returns DataFrame with [group_col,] is_weekend_local, share.
    """
    avg = hourly_per_day_avg(df, group_col=group_col)
    keys = ["is_weekend_local"]
    if group_col:
        keys = [group_col, "is_weekend_local"]

    total = avg.groupby(keys)["avg"].sum().reset_index(name="total")
    late = avg[avg["local_hour"].isin(hours)].groupby(keys)["avg"].sum().reset_index(name="late")
    merged = total.merge(late, on=keys, how="left").fillna(0)
    merged["share"] = merged["late"] / merged["total"]
    return merged


def morning_ramp_hour(
    df: pd.DataFrame,
    group_col: str | None = None,
) -> pd.DataFrame:
    """First hour AFTER that day-type's trough at which volume >= 50% of peak.

    Returns DataFrame with [group_col,] is_weekend_local, trough_hour, ramp_hour.
    """
    avg = hourly_per_day_avg(df, group_col=group_col)
    keys = ["is_weekend_local"]
    if group_col:
        keys = [group_col, "is_weekend_local"]

    records = []
    for name, grp in avg.groupby(keys):
        grp = grp.sort_values("local_hour")
        peak = grp["avg"].max()
        trough_hour = int(grp.loc[grp["avg"].idxmin(), "local_hour"])
        threshold = peak * 0.5
        # Search forward from trough (wrapping around midnight)
        hours = list(grp["local_hour"])
        avgs = dict(zip(grp["local_hour"], grp["avg"]))
        trough_pos = hours.index(trough_hour)
        ramp = -1
        for offset in range(1, 24):
            h = hours[(trough_pos + offset) % len(hours)]
            if avgs[h] >= threshold:
                ramp = int(h)
                break
        if isinstance(name, tuple):
            rec = dict(zip(keys, name))
        else:
            rec = {keys[0]: name}
        rec["trough_hour"] = trough_hour
        rec["ramp_hour"] = ramp
        records.append(rec)
    return pd.DataFrame(records)


def profile_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """Per-day normalized local-hour profiles and min Pearson r vs weekly mean.

    Returns DataFrame with cst_date, local_hour, pct, plus summary stats.
    """
    cdc = _get_cdc()
    sub = df[df["in_week"]].copy()

    # For each (cst_date, tz_code, local_hour), count tweets
    raw = (
        sub.groupby(["cst_date", "tz_code", "is_weekend_local", "local_hour"])
        .size()
        .reset_index(name="n")
    )
    # Divide by n_days=1 for per-day (since each cst_date maps to exactly one local date
    # per tz, we don't divide — but we DO need to merge with cdc to know which hours are
    # covered). Actually for individual days we just use raw counts.
    # Sum across timezones for each (cst_date, local_hour)
    daily = raw.groupby(["cst_date", "local_hour"])["n"].sum().reset_index()

    # Normalize each day to % of daily total
    day_totals = daily.groupby("cst_date")["n"].transform("sum")
    daily["pct"] = daily["n"] / day_totals * 100

    # Weekly mean profile
    weekly = daily.groupby("local_hour")["pct"].mean()

    # Pearson r for each day vs weekly
    dates = sorted(daily["cst_date"].unique())
    correlations = []
    for d in dates:
        day_prof = daily[daily["cst_date"] == d].set_index("local_hour")["pct"]
        # Align
        common = weekly.index.intersection(day_prof.index)
        if len(common) > 2:
            r, _ = pearsonr(day_prof.loc[common], weekly.loc[common])
            correlations.append({"cst_date": d, "r_vs_mean": round(r, 4)})

    return daily, pd.DataFrame(correlations)
