"""Leave-one-out baselines, national and regional (share) anomaly scoring.

All anomaly work uses CST clock and in_week rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bh_fdr(pvals: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Benjamini-Hochberg FDR correction. Returns boolean mask of significant tests."""
    n = len(pvals)
    if n == 0:
        return np.array([], dtype=bool)
    sorted_idx = np.argsort(pvals)
    sorted_p = pvals[sorted_idx]
    thresholds = np.arange(1, n + 1) / n * q
    passing = sorted_p <= thresholds
    if not passing.any():
        return np.zeros(n, dtype=bool)
    max_k = np.max(np.where(passing)[0])
    significant = np.zeros(n, dtype=bool)
    significant[sorted_idx[:max_k + 1]] = True
    return significant


# ---------------------------------------------------------------------------
# Collection-gap detection
# ---------------------------------------------------------------------------

def detect_collection_gaps(
    df: pd.DataFrame,
    threshold: float = 0.3,
    min_loo_mean: int = 50,
) -> pd.DataFrame:
    """Detect (tz_code, cst_date, cst_hour) bins depleted by collection gaps.

    A bin is flagged as a gap when it has zero tweets or its count is < threshold
    times the LOO mean of the same (tz_code, hour) on other days, with the LOO
    mean exceeding min_loo_mean.

    Returns DataFrame with tz_code, cst_date, cst_hour, obs, loo_mean, ratio.
    """
    sub = df[df["in_week"]].copy()
    dates = sorted(sub["cst_date"].unique())

    hourly = (
        sub.groupby(["tz_code", "cst_date", "cst_hour"])
        .size()
        .reset_index(name="n")
    )
    idx = pd.MultiIndex.from_product(
        [sorted(sub["tz_code"].unique()), dates, range(24)],
        names=["tz_code", "cst_date", "cst_hour"],
    )
    hourly = hourly.set_index(["tz_code", "cst_date", "cst_hour"]).reindex(
        idx, fill_value=0
    ).reset_index()

    records = []
    for tz in hourly["tz_code"].unique():
        tz_data = hourly[hourly["tz_code"] == tz]
        for _, row in tz_data.iterrows():
            d, h, obs = row["cst_date"], row["cst_hour"], row["n"]
            others = tz_data[(tz_data["cst_date"] != d) & (tz_data["cst_hour"] == h)]["n"]
            loo = others.mean()
            if loo > min_loo_mean:
                ratio = obs / loo
                if ratio < threshold:
                    records.append({
                        "tz_code": int(tz),
                        "cst_date": d,
                        "cst_hour": int(h),
                        "obs": int(obs),
                        "loo_mean": round(float(loo), 0),
                        "ratio": round(float(ratio), 3),
                    })
    return pd.DataFrame(records)


def gap_mask(df: pd.DataFrame, gaps: pd.DataFrame | None = None) -> pd.Series:
    """Boolean mask: True for tweets inside detected collection-gap bins.

    If gaps is None, calls detect_collection_gaps(df) to find them.
    """
    if gaps is None:
        gaps = detect_collection_gaps(df)
    if len(gaps) == 0:
        return pd.Series(False, index=df.index)
    gap_set = set(
        zip(gaps["tz_code"], gaps["cst_date"].astype(str), gaps["cst_hour"])
    )
    return pd.Series(
        [
            (tz, str(d), h) in gap_set
            for tz, d, h in zip(df["tz_code"], df["cst_date"], df["cst_hour"])
        ],
        index=df.index,
    )


def gap_slot_mask(scores: pd.DataFrame, gaps: pd.DataFrame) -> pd.Series:
    """Boolean mask for 15-min score rows that fall inside gap bins."""
    if len(gaps) == 0:
        return pd.Series(False, index=scores.index)
    gap_set = set(
        zip(gaps["cst_date"].astype(str), gaps["cst_hour"])
    )
    return pd.Series(
        [
            (str(d), h) in gap_set
            for d, h in zip(scores["cst_date"], scores["cst_hour"])
        ],
        index=scores.index,
    )


# ---------------------------------------------------------------------------
# National anomaly scoring (15-minute CST bins)
# ---------------------------------------------------------------------------

def national_15min_scores(
    df: pd.DataFrame,
    gaps: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Score national tweet counts in 15-minute CST bins using LOO baselines.

    Gap bins are excluded from LOO baselines and flagged as gap=True.
    Weekdays are scored against other weekdays. Weekend days are scored against
    the weekday baseline (labelled 'weekend vs weekday baseline').

    Returns DataFrame with columns: cst_date, slot, cst_hour, cst_minute,
    count, is_weekend, loo_mean, loo_std, sigma, z, p_two_sided, flagged, gap.
    """
    sub = df[df["in_week"]].copy()
    sub["cst_minute"] = sub["cst_ts"].dt.minute
    sub["slot"] = sub["cst_hour"] * 4 + sub["cst_minute"] // 15
    sub["cst_dow"] = sub["cst_ts"].dt.day_of_week
    sub["is_weekend_cst"] = sub["cst_dow"].isin([5, 6])

    # Detect gaps if not provided
    if gaps is None:
        gaps = detect_collection_gaps(df)

    # Build gap set at 15-min level: any slot in a gap hour is a gap slot
    gap_set = set()
    for _, g in gaps.iterrows():
        for s in range(int(g["cst_hour"]) * 4, int(g["cst_hour"]) * 4 + 4):
            gap_set.add((str(g["cst_date"]), s))

    counts = (
        sub.groupby(["cst_date", "slot", "is_weekend_cst"])
        .size()
        .reset_index(name="count")
    )
    counts["cst_hour"] = counts["slot"] // 4
    counts["cst_minute"] = (counts["slot"] % 4) * 15

    weekday_counts = counts[~counts["is_weekend_cst"]]
    weekend_counts = counts[counts["is_weekend_cst"]]

    wd_pivot = weekday_counts.pivot_table(
        index="slot", columns="cst_date", values="count", fill_value=0
    )

    results = []

    # Score weekdays (LOO against other weekdays, excluding gap slots)
    for date in wd_pivot.columns:
        is_gap_day_cache = {}
        for slot in wd_pivot.index:
            observed = int(wd_pivot.at[slot, date])
            is_gap = (str(date), slot) in gap_set

            # LOO: exclude gap slots from baseline
            other_cols = [c for c in wd_pivot.columns if c != date]
            valid_others = []
            for c in other_cols:
                if (str(c), slot) not in gap_set:
                    valid_others.append(wd_pivot.at[slot, c])

            if len(valid_others) < 2:
                loo_mean_val = np.nan
                loo_var_val = np.nan
                sigma_val = np.nan
                z_val = np.nan
            else:
                loo_mean_val = np.mean(valid_others)
                loo_var_val = np.var(valid_others, ddof=1)
                sigma_val = np.sqrt(loo_var_val + max(observed, 1))
                z_val = (observed - loo_mean_val) / sigma_val if sigma_val > 0 else np.nan

            results.append({
                "cst_date": date,
                "slot": slot,
                "cst_hour": slot // 4,
                "cst_minute": (slot % 4) * 15,
                "count": observed,
                "is_weekend": False,
                "loo_mean": round(float(loo_mean_val), 1) if not np.isnan(loo_mean_val) else np.nan,
                "loo_std": round(float(np.sqrt(loo_var_val)), 1) if not np.isnan(loo_var_val) else np.nan,
                "sigma": round(float(sigma_val), 1) if not np.isnan(sigma_val) else np.nan,
                "z": round(float(z_val), 3) if not np.isnan(z_val) else np.nan,
                "label": "weekday LOO",
                "gap": is_gap,
            })

    # Score weekend days against weekday baseline (excluding gap slots)
    # Build weekday baseline from non-gap slots
    for _, row in weekend_counts.iterrows():
        date = row["cst_date"]
        slot = row["slot"]
        observed = int(row["count"])
        is_gap = (str(date), slot) in gap_set

        valid_wd = []
        for c in wd_pivot.columns:
            if (str(c), slot) not in gap_set:
                valid_wd.append(wd_pivot.at[slot, c] if slot in wd_pivot.index else 0)

        if len(valid_wd) < 2:
            loo_mean_val = np.nan
            loo_var_val = np.nan
            sigma_val = np.nan
            z_val = np.nan
        else:
            loo_mean_val = np.mean(valid_wd)
            loo_var_val = np.var(valid_wd, ddof=1)
            sigma_val = np.sqrt(loo_var_val + max(observed, 1))
            z_val = (observed - loo_mean_val) / sigma_val if sigma_val > 0 else np.nan

        results.append({
            "cst_date": date,
            "slot": slot,
            "cst_hour": slot // 4,
            "cst_minute": (slot % 4) * 15,
            "count": observed,
            "is_weekend": True,
            "loo_mean": round(float(loo_mean_val), 1) if not np.isnan(loo_mean_val) else np.nan,
            "loo_std": round(float(np.sqrt(loo_var_val)), 1) if not np.isnan(loo_var_val) else np.nan,
            "sigma": round(float(sigma_val), 1) if not np.isnan(sigma_val) else np.nan,
            "z": round(float(z_val), 3) if not np.isnan(z_val) else np.nan,
            "label": "weekend vs weekday baseline",
            "gap": is_gap,
        })

    result_df = pd.DataFrame(results)

    # Two-sided p-values and BH FDR (only on non-gap, non-NaN rows)
    valid = ~result_df["gap"] & result_df["z"].notna()
    result_df["p_two_sided"] = np.nan
    result_df.loc[valid, "p_two_sided"] = 2 * norm.sf(
        np.abs(result_df.loc[valid, "z"].values)
    )
    result_df["flagged"] = False
    if valid.sum() > 0:
        result_df.loc[valid, "flagged"] = _bh_fdr(
            result_df.loc[valid, "p_two_sided"].values, q=0.05
        )

    return result_df.sort_values(["cst_date", "slot"]).reset_index(drop=True)


def merge_flagged_windows(scores: pd.DataFrame) -> pd.DataFrame:
    """Merge consecutive flagged 15-min bins into windows.

    Returns DataFrame with cst_date, start_time, end_time, peak_z, excess_tweets, n_bins.
    """
    flagged = scores[scores["flagged"] & ~scores["gap"]].sort_values(["cst_date", "slot"])
    if len(flagged) == 0:
        return pd.DataFrame(columns=[
            "cst_date", "start_time", "end_time", "peak_z", "excess_tweets",
            "n_bins", "is_weekend",
        ])

    windows = []
    current = None
    for _, row in flagged.iterrows():
        if current is None or row["cst_date"] != current["cst_date"] or row["slot"] != current["last_slot"] + 1:
            if current is not None:
                windows.append(current)
            current = {
                "cst_date": row["cst_date"],
                "start_slot": row["slot"],
                "last_slot": row["slot"],
                "peak_z": row["z"],
                "excess": row["count"] - row["loo_mean"],
                "n_bins": 1,
                "is_weekend": row["is_weekend"],
            }
        else:
            current["last_slot"] = row["slot"]
            current["excess"] += row["count"] - row["loo_mean"]
            current["n_bins"] += 1
            if abs(row["z"]) > abs(current["peak_z"]):
                current["peak_z"] = row["z"]
    if current is not None:
        windows.append(current)

    result = pd.DataFrame(windows)
    result["start_time"] = result["start_slot"].apply(
        lambda s: f"{s // 4:02d}:{(s % 4) * 15:02d}"
    )
    result["end_time"] = result["last_slot"].apply(
        lambda s: f"{s // 4:02d}:{(s % 4) * 15 + 14:02d}"
    )
    result["excess_tweets"] = result["excess"].round(0).astype(int)
    return result[["cst_date", "start_time", "end_time", "peak_z", "excess_tweets",
                    "n_bins", "is_weekend"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Regional share-based anomaly scoring (1-hour CST bins)
# ---------------------------------------------------------------------------

def regional_share_scores(
    df: pd.DataFrame,
    group_col: str = "cluster_name",
    min_expected: int = 50,
    denom: str = "tz",
    gaps: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Share-based anomaly scoring for regions in 1-hour CST bins.

    denom='tz': share = region count / timezone total (within-timezone).
    denom='national': share = region count / national total.

    Gap bins are excluded from LOO baselines and from flags.

    Returns DataFrame with group, cst_date, cst_hour, observed_share,
    expected_share, n_denom, n_region, excess_tweets, z, p_two_sided, flagged, gap.
    """
    sub = df[df["in_week"]].copy()

    if gaps is None:
        gaps = detect_collection_gaps(df)
    gap_set = set(
        zip(gaps["cst_date"].astype(str), gaps["cst_hour"])
    ) if len(gaps) > 0 else set()

    # Denominator counts per (cst_date, cst_hour)
    if denom == "tz":
        # Need tz for each region
        tz_lookup = {}
        if "dominant_tz" in df.columns:
            for name in sub[group_col].dropna().unique():
                mask = sub[group_col] == name
                if mask.any():
                    tz_lookup[name] = int(sub.loc[mask, "dominant_tz"].mode().iloc[0])
        elif "tz_code" in sub.columns:
            for name in sub[group_col].dropna().unique():
                mask = sub[group_col] == name
                if mask.any():
                    tz_lookup[name] = int(sub.loc[mask, "tz_code"].mode().iloc[0])

        # Denominator = timezone total
        denom_counts = (
            sub.groupby(["tz_code", "cst_date", "cst_hour"])
            .size()
            .reset_index(name="n_denom")
        )
    else:
        denom_counts = (
            sub.groupby(["cst_date", "cst_hour"])
            .size()
            .reset_index(name="n_denom")
        )

    # Regional counts
    regional = (
        sub.groupby([group_col, "cst_date", "cst_hour"])
        .size()
        .reset_index(name="n_region")
    )

    if denom == "tz":
        regional["tz_code"] = regional[group_col].map(tz_lookup)
        regional = regional.merge(
            denom_counts, on=["tz_code", "cst_date", "cst_hour"]
        )
    else:
        regional = regional.merge(denom_counts, on=["cst_date", "cst_hour"])

    regional["share"] = regional["n_region"] / regional["n_denom"]

    # Mark gap rows
    regional["gap"] = regional.apply(
        lambda r: (str(r["cst_date"]), int(r["cst_hour"])) in gap_set,
        axis=1,
    )

    dates = sorted(regional["cst_date"].unique())

    results = []
    for region in regional[group_col].unique():
        reg_data = regional[regional[group_col] == region]
        for date in dates:
            day_data = reg_data[reg_data["cst_date"] == date]
            other_data = reg_data[(reg_data["cst_date"] != date) & ~reg_data["gap"]]

            for _, row in day_data.iterrows():
                hour = row["cst_hour"]
                obs_share = row["share"]
                n_den = row["n_denom"]
                is_gap = row["gap"]

                hour_others = other_data[other_data["cst_hour"] == hour]
                if len(hour_others) < 2:
                    continue

                loo_mean_share = hour_others["share"].mean()
                loo_var_share = hour_others["share"].var(ddof=1)

                if loo_mean_share * n_den < min_expected:
                    continue

                p = max(loo_mean_share, 1e-10)
                binom_var = p * (1 - p) / max(n_den, 1)
                sigma = np.sqrt(loo_var_share + binom_var)
                if sigma <= 0:
                    continue

                z = (obs_share - loo_mean_share) / sigma
                excess = (obs_share - loo_mean_share) * n_den

                results.append({
                    group_col: region,
                    "cst_date": date,
                    "cst_hour": hour,
                    "observed_share": round(obs_share, 6),
                    "expected_share": round(loo_mean_share, 6),
                    "n_denom": int(n_den),
                    "n_region": int(row["n_region"]),
                    "excess_tweets": round(excess, 0),
                    "z": round(z, 3),
                    "gap": is_gap,
                })

    result_df = pd.DataFrame(results)
    if len(result_df) == 0:
        result_df["p_two_sided"] = []
        result_df["flagged"] = []
        return result_df

    # FDR only on non-gap rows
    valid = ~result_df["gap"]
    result_df["p_two_sided"] = np.nan
    result_df.loc[valid, "p_two_sided"] = 2 * norm.sf(
        np.abs(result_df.loc[valid, "z"].values)
    )
    result_df["flagged"] = False
    if valid.sum() > 0:
        result_df.loc[valid, "flagged"] = _bh_fdr(
            result_df.loc[valid, "p_two_sided"].values, q=0.05
        )

    return result_df.sort_values("z", key=abs, ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# External validation helpers
# ---------------------------------------------------------------------------

def _precompute_area_shares(
    df: pd.DataFrame,
    area_mask: pd.Series,
    gaps: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Precompute national + area counts per (cst_date, cst_hour).

    Returns DataFrame with cst_date, cst_hour, n_nat, n_area, share, gap.
    """
    sub = df[df["in_week"]]
    if gaps is None:
        gaps = detect_collection_gaps(df)
    gap_set = set(
        zip(gaps["cst_date"].astype(str), gaps["cst_hour"])
    ) if len(gaps) > 0 else set()

    national = sub.groupby(["cst_date", "cst_hour"]).size().reset_index(name="n_nat")
    area_sub = sub.loc[area_mask.reindex(sub.index, fill_value=False)]
    area_counts = area_sub.groupby(["cst_date", "cst_hour"]).size().reset_index(name="n_area")

    merged = national.merge(area_counts, on=["cst_date", "cst_hour"], how="left").fillna(0)
    merged["n_area"] = merged["n_area"].astype(int)
    merged["share"] = merged["n_area"] / merged["n_nat"]
    merged["gap"] = [
        (str(d), int(h)) in gap_set
        for d, h in zip(merged["cst_date"], merged["cst_hour"])
    ]
    return merged


def _window_z_from_precomputed(
    merged: pd.DataFrame,
    cst_date,
    hour_start: int,
    hour_end: int,
) -> dict:
    """Score an area in a time window using precomputed share data."""
    target_hours = list(range(hour_start, min(hour_end + 1, 24)))
    target = merged[
        (merged["cst_date"] == cst_date) & merged["cst_hour"].isin(target_hours) & ~merged["gap"]
    ]
    others = merged[
        (merged["cst_date"] != cst_date) & merged["cst_hour"].isin(target_hours) & ~merged["gap"]
    ]

    if len(target) == 0 or len(others) < 2:
        return {"observed_share": 0, "expected_share": 0, "z": 0, "max_hourly_z": 0, "hourly_zs": []}

    hourly_zs = []
    for _, row in target.iterrows():
        h = row["cst_hour"]
        h_others = others[others["cst_hour"] == h]
        if len(h_others) < 2:
            continue
        loo_mean = h_others["share"].mean()
        loo_var = h_others["share"].var(ddof=1)
        p = max(loo_mean, 1e-10)
        sigma = np.sqrt(loo_var + p * (1 - p) / max(row["n_nat"], 1))
        if sigma > 0:
            hourly_zs.append((row["share"] - loo_mean) / sigma)

    obs_share = target["share"].mean()
    exp_share = others.groupby("cst_hour")["share"].mean().mean()

    return {
        "observed_share": round(obs_share, 6),
        "expected_share": round(exp_share, 6),
        "z": round(np.mean(hourly_zs) if hourly_zs else 0, 3),
        "max_hourly_z": round(max(hourly_zs, key=abs) if hourly_zs else 0, 3),
        "hourly_zs": hourly_zs,
    }


def area_share_z(
    df: pd.DataFrame,
    area_mask: pd.Series,
    cst_date,
    hour_start: int,
    hour_end: int,
    gaps: pd.DataFrame | None = None,
    _precomputed: pd.DataFrame | None = None,
) -> dict:
    """Compute share-based z for an area in a time window vs LOO baseline.

    Pass _precomputed (from _precompute_area_shares) to skip the groupby step.
    """
    if _precomputed is None:
        _precomputed = _precompute_area_shares(df, area_mask, gaps)
    return _window_z_from_precomputed(_precomputed, cst_date, hour_start, hour_end)


def null_rate_for_area(
    df: pd.DataFrame,
    area_mask: pd.Series,
    game_date,
    game_hour_start: int,
    game_hour_end: int,
    gaps: pd.DataFrame | None = None,
) -> dict:
    """Compute empirical null distribution of max hourly z for an area.

    Precomputes counts once, then loops over windows efficiently.
    """
    if gaps is None:
        gaps = detect_collection_gaps(df)
    gap_set = set(
        zip(gaps["cst_date"].astype(str), gaps["cst_hour"])
    ) if len(gaps) > 0 else set()

    merged = _precompute_area_shares(df, area_mask, gaps)
    dates = sorted(merged["cst_date"].unique())
    game_hours = set(range(game_hour_start, min(game_hour_end + 1, 24)))

    null_zs = []
    for d in dates:
        for start_h in range(0, 24, 4):
            end_h = start_h + 3
            window_hours = set(range(start_h, end_h + 1))
            if d == game_date and window_hours & game_hours:
                continue
            if any((str(d), h) in gap_set for h in window_hours):
                continue

            info = _window_z_from_precomputed(merged, d, start_h, end_h)
            if info["hourly_zs"]:
                null_zs.append(max(abs(z) for z in info["hourly_zs"]))

    obs_info = _window_z_from_precomputed(merged, game_date, game_hour_start, game_hour_end)
    obs_max_z = abs(obs_info["max_hourly_z"])

    if null_zs:
        p_emp = sum(1 for z in null_zs if z >= obs_max_z) / len(null_zs)
    else:
        p_emp = np.nan

    return {
        "obs_max_z": round(obs_max_z, 3),
        "n_null_windows": len(null_zs),
        "null_mean": round(np.mean(null_zs), 3) if null_zs else np.nan,
        "null_max": round(max(null_zs), 3) if null_zs else np.nan,
        "p_empirical": round(p_emp, 4) if not np.isnan(p_emp) else np.nan,
        "false_alarm_rate": round(
            sum(1 for z in null_zs if z >= 2.5) / len(null_zs), 3
        ) if null_zs else np.nan,
    }
