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
    # Find largest k where p_k <= threshold_k
    passing = sorted_p <= thresholds
    if not passing.any():
        return np.zeros(n, dtype=bool)
    max_k = np.max(np.where(passing)[0])
    significant = np.zeros(n, dtype=bool)
    significant[sorted_idx[:max_k + 1]] = True
    return significant


# ---------------------------------------------------------------------------
# National anomaly scoring (15-minute CST bins)
# ---------------------------------------------------------------------------

def national_15min_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Score national tweet counts in 15-minute CST bins using LOO baselines.

    Weekdays are scored against other weekdays. Weekend days are scored against
    the weekday baseline (labelled 'weekend vs weekday baseline').

    Returns DataFrame with columns: cst_date, slot (0-95), cst_hour, cst_minute,
    count, is_weekend, loo_mean, loo_std, sigma, z, p_two_sided, flagged.
    """
    sub = df[df["in_week"]].copy()
    sub["cst_minute"] = sub["cst_ts"].dt.minute
    sub["slot"] = sub["cst_hour"] * 4 + sub["cst_minute"] // 15
    sub["cst_dow"] = sub["cst_ts"].dt.day_of_week
    sub["is_weekend_cst"] = sub["cst_dow"].isin([5, 6])

    # Count per (cst_date, slot)
    counts = (
        sub.groupby(["cst_date", "slot", "is_weekend_cst"])
        .size()
        .reset_index(name="count")
    )
    counts["cst_hour"] = counts["slot"] // 4
    counts["cst_minute"] = (counts["slot"] % 4) * 15

    weekday_counts = counts[~counts["is_weekend_cst"]]
    weekend_counts = counts[counts["is_weekend_cst"]]

    # Build weekday baseline per slot
    wd_pivot = weekday_counts.pivot_table(
        index="slot", columns="cst_date", values="count", fill_value=0
    )

    results = []

    # Score weekdays (LOO against other weekdays)
    for date in wd_pivot.columns:
        others = wd_pivot.drop(columns=date)
        loo_mean = others.mean(axis=1)
        loo_var = others.var(axis=1, ddof=1)
        observed = wd_pivot[date]

        # Noise floor: sigma = sqrt(loo_var + Poisson variance)
        sigma = np.sqrt(loo_var.fillna(0) + observed.clip(lower=1))
        z = (observed - loo_mean) / sigma.replace(0, np.nan)

        for slot in wd_pivot.index:
            results.append({
                "cst_date": date,
                "slot": slot,
                "cst_hour": slot // 4,
                "cst_minute": (slot % 4) * 15,
                "count": int(observed.get(slot, 0)),
                "is_weekend": False,
                "loo_mean": round(float(loo_mean.get(slot, 0)), 1),
                "loo_std": round(float(np.sqrt(loo_var.get(slot, 0))), 1),
                "sigma": round(float(sigma.get(slot, 0)), 1),
                "z": round(float(z.get(slot, 0)), 3),
                "label": "weekday LOO",
            })

    # Score weekend days against weekday baseline
    wd_mean = wd_pivot.mean(axis=1)
    wd_var = wd_pivot.var(axis=1, ddof=1)
    for _, row in weekend_counts.iterrows():
        date = row["cst_date"]
        slot = row["slot"]
        observed = row["count"]
        mean_val = wd_mean.get(slot, 0)
        var_val = wd_var.get(slot, 0)
        sigma_val = np.sqrt(var_val + max(observed, 1))
        z_val = (observed - mean_val) / sigma_val if sigma_val > 0 else 0

        results.append({
            "cst_date": date,
            "slot": slot,
            "cst_hour": slot // 4,
            "cst_minute": (slot % 4) * 15,
            "count": int(observed),
            "is_weekend": True,
            "loo_mean": round(float(mean_val), 1),
            "loo_std": round(float(np.sqrt(var_val)), 1),
            "sigma": round(float(sigma_val), 1),
            "z": round(float(z_val), 3),
            "label": "weekend vs weekday baseline",
        })

    result_df = pd.DataFrame(results)

    # Two-sided p-values and BH FDR
    result_df["p_two_sided"] = 2 * norm.sf(np.abs(result_df["z"].values))
    result_df["flagged"] = _bh_fdr(result_df["p_two_sided"].values, q=0.05)

    return result_df.sort_values(["cst_date", "slot"]).reset_index(drop=True)


def merge_flagged_windows(scores: pd.DataFrame) -> pd.DataFrame:
    """Merge consecutive flagged 15-min bins into windows.

    Returns DataFrame with start_date, start_time, end_time, peak_z, excess_tweets, n_bins.
    """
    flagged = scores[scores["flagged"]].sort_values(["cst_date", "slot"])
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
) -> pd.DataFrame:
    """Share-based anomaly scoring for regions in 1-hour CST bins.

    share = region count / national count per bin.
    baseline = LOO mean share for same hour-of-day over other 6 days.
    sigma = sqrt(loo_var + p*(1-p)/N_national).

    Returns DataFrame with group, cst_date, cst_hour, observed, expected,
    excess, z, p_two_sided, flagged.
    """
    sub = df[df["in_week"]].copy()

    # National counts per (cst_date, cst_hour)
    national = sub.groupby(["cst_date", "cst_hour"]).size().reset_index(name="n_national")

    # Regional counts
    regional = (
        sub.groupby([group_col, "cst_date", "cst_hour"])
        .size()
        .reset_index(name="n_region")
    )
    regional = regional.merge(national, on=["cst_date", "cst_hour"])
    regional["share"] = regional["n_region"] / regional["n_national"]

    dates = sorted(regional["cst_date"].unique())

    results = []
    for region in regional[group_col].unique():
        reg_data = regional[regional[group_col] == region]
        for date in dates:
            day_data = reg_data[reg_data["cst_date"] == date]
            other_data = reg_data[reg_data["cst_date"] != date]

            for _, row in day_data.iterrows():
                hour = row["cst_hour"]
                obs_share = row["share"]
                n_nat = row["n_national"]
                expected_count = obs_share * n_nat  # for min_expected check

                # LOO baseline for this hour
                hour_others = other_data[other_data["cst_hour"] == hour]
                if len(hour_others) < 2:
                    continue

                loo_mean_share = hour_others["share"].mean()
                loo_var_share = hour_others["share"].var(ddof=1)

                # Expected count check
                if loo_mean_share * n_nat < min_expected:
                    continue

                # Binomial variance component
                p = max(loo_mean_share, 1e-10)
                binom_var = p * (1 - p) / max(n_nat, 1)
                sigma = np.sqrt(loo_var_share + binom_var)
                if sigma <= 0:
                    continue

                z = (obs_share - loo_mean_share) / sigma
                excess = (obs_share - loo_mean_share) * n_nat

                results.append({
                    group_col: region,
                    "cst_date": date,
                    "cst_hour": hour,
                    "observed_share": round(obs_share, 6),
                    "expected_share": round(loo_mean_share, 6),
                    "n_national": int(n_nat),
                    "n_region": int(row["n_region"]),
                    "excess_tweets": round(excess, 0),
                    "z": round(z, 3),
                })

    result_df = pd.DataFrame(results)
    if len(result_df) == 0:
        result_df["p_two_sided"] = []
        result_df["flagged"] = []
        return result_df

    result_df["p_two_sided"] = 2 * norm.sf(np.abs(result_df["z"].values))
    result_df["flagged"] = _bh_fdr(result_df["p_two_sided"].values, q=0.05)

    return result_df.sort_values("z", key=abs, ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# External validation helpers
# ---------------------------------------------------------------------------

def area_share_z(
    df: pd.DataFrame,
    area_mask: pd.Series,
    cst_date,
    hour_start: int,
    hour_end: int,
) -> dict:
    """Compute share-based z for an area in a time window vs LOO baseline.

    Returns dict with observed_share, expected_share, z, max_hourly_z.
    """
    sub = df[df["in_week"]].copy()

    national = sub.groupby(["cst_date", "cst_hour"]).size().reset_index(name="n_nat")
    area_sub = sub.loc[area_mask.reindex(sub.index, fill_value=False)]
    area_counts = area_sub.groupby(["cst_date", "cst_hour"]).size().reset_index(name="n_area")

    merged = national.merge(area_counts, on=["cst_date", "cst_hour"], how="left").fillna(0)
    merged["share"] = merged["n_area"] / merged["n_nat"]

    target_hours = list(range(hour_start, min(hour_end + 1, 24)))
    target = merged[(merged["cst_date"] == cst_date) & (merged["cst_hour"].isin(target_hours))]
    others = merged[(merged["cst_date"] != cst_date) & (merged["cst_hour"].isin(target_hours))]

    if len(target) == 0 or len(others) < 2:
        return {"observed_share": 0, "expected_share": 0, "z": 0, "max_hourly_z": 0}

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
    }
