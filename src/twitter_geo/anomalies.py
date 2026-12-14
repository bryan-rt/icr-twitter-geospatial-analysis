"""Leave-one-out baselines, national and regional (share) anomaly scoring.

All anomaly work uses CST clock and ALL rows — the CST window is complete
for every timezone.  ``in_week`` and ``covered_day_counts`` apply only to
local-clock rhythm analyses (Sections 4.2–4.4).
"""

from __future__ import annotations

import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

HOURLY_CUBE_PARQUET = "hourly_cube.parquet"

DAY_TO_DATE: dict[int, datetime.date] = {
    d: datetime.date(2013, 1, 12 + d) for d in range(7)
}
DATE_TO_DAY: dict[datetime.date, int] = {v: k for k, v in DAY_TO_DATE.items()}

# Weekend/weekday by cst_day index (0 = Sat Jan 12, 1 = Sun Jan 13)
WEEKEND_DAYS: frozenset[int] = frozenset({0, 1})
WEEKDAY_DAYS: frozenset[int] = frozenset({2, 3, 4, 5, 6})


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
    significant[sorted_idx[: max_k + 1]] = True
    return significant


def _to_7x24(df: pd.DataFrame, count_col: str = "n") -> np.ndarray:
    """Pivot a (cst_day, cst_hour, count) DataFrame into a 7×24 float64 array."""
    if len(df) == 0:
        return np.zeros((7, 24), dtype=np.float64)
    agg = df.groupby(["cst_day", "cst_hour"])[count_col].sum()
    arr = np.zeros((7, 24), dtype=np.float64)
    for (d, h), v in agg.items():
        arr[int(d), int(h)] = v
    return arr


def _gap_mask_7x24(gaps: pd.DataFrame | None, tz_code: int | None = None) -> np.ndarray:
    """Build a 7×24 boolean gap mask from the gaps DataFrame."""
    mask = np.zeros((7, 24), dtype=bool)
    if gaps is None or len(gaps) == 0:
        return mask
    sub = gaps if tz_code is None else gaps[gaps["tz_code"] == tz_code]
    for _, row in sub.iterrows():
        mask[int(row["cst_day"]), int(row["cst_hour"])] = True
    return mask


def _loo_share_z(
    region_7x24: np.ndarray,
    denom_7x24: np.ndarray,
    min_expected: int = 50,
    gap_mask_7x24: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized LOO z-scores for share = region/denom.

    Returns (z, shares, loo_mean) each 7×24.  NaN where data is insufficient.
    """
    if gap_mask_7x24 is None:
        gap_mask_7x24 = np.zeros((7, 24), dtype=bool)

    with np.errstate(divide="ignore", invalid="ignore"):
        shares = np.where(denom_7x24 > 0, region_7x24 / denom_7x24, 0.0)

    # Per-hour sums over non-gap days
    masked = np.where(~gap_mask_7x24, shares, np.nan)
    n_valid = np.sum(~gap_mask_7x24, axis=0)                 # (24,)
    sum_h = np.nansum(masked, axis=0)                         # (24,)
    sum_sq_h = np.nansum(masked ** 2, axis=0)                 # (24,)

    is_self_valid = (~gap_mask_7x24).astype(np.float64)       # (7, 24)
    loo_n = n_valid[np.newaxis, :] - is_self_valid             # (7, 24)
    loo_sum = sum_h[np.newaxis, :] - np.where(~gap_mask_7x24, shares, 0.0)
    loo_sum_sq = sum_sq_h[np.newaxis, :] - np.where(~gap_mask_7x24, shares ** 2, 0.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        loo_mean = loo_sum / loo_n
        loo_var = (loo_sum_sq - loo_n * loo_mean ** 2) / np.maximum(loo_n - 1, 1)
    loo_var = np.maximum(np.where(np.isfinite(loo_var), loo_var, 0.0), 0.0)

    p = np.maximum(np.where(np.isfinite(loo_mean), loo_mean, 0.0), 1e-10)
    binom_var = p * (1 - p) / np.maximum(denom_7x24, 1)
    sigma = np.sqrt(loo_var + binom_var)

    with np.errstate(divide="ignore", invalid="ignore"):
        z = (shares - loo_mean) / sigma

    invalid = (
        gap_mask_7x24
        | (loo_n < 2)
        | ~np.isfinite(z)
        | ~np.isfinite(loo_mean)
        | (loo_mean * denom_7x24 < min_expected)
    )
    z = np.where(invalid, np.nan, z)
    loo_mean_out = np.where(invalid, np.nan, loo_mean)

    return z, shares, loo_mean_out


# ---------------------------------------------------------------------------
# Cube building
# ---------------------------------------------------------------------------

def build_hourly_cube(
    df: pd.DataFrame,
    dest_dir: str | Path = "data",
) -> pd.DataFrame:
    """Build cell-level hourly cube from ALL rows, cached to parquet.

    Cube columns: lat_idx, lon_idx, tz_code, cst_day, cst_hour, n.
    Only in-grid rows (lat_idx >= 0) are included.
    """
    dest_dir = Path(dest_dir)
    mask = (df["lat_idx"] >= 0) & (df["lon_idx"] >= 0)
    cube = (
        df.loc[mask]
        .groupby(["lat_idx", "lon_idx", "tz_code", "cst_day", "cst_hour"])
        .size()
        .reset_index(name="n")
    )
    cube["lat_idx"] = cube["lat_idx"].astype(np.int32)
    cube["lon_idx"] = cube["lon_idx"].astype(np.int32)
    cube["tz_code"] = cube["tz_code"].astype(np.int8)
    cube["cst_day"] = cube["cst_day"].astype(np.int8)
    cube["cst_hour"] = cube["cst_hour"].astype(np.int8)
    cube["n"] = cube["n"].astype(np.int32)
    dest_dir.mkdir(parents=True, exist_ok=True)
    cube.to_parquet(dest_dir / HOURLY_CUBE_PARQUET, index=False)
    return cube


def load_hourly_cube(dest_dir: str | Path = "data") -> pd.DataFrame:
    """Load cached hourly cube."""
    p = Path(dest_dir) / HOURLY_CUBE_PARQUET
    if p.exists():
        return pd.read_parquet(p)
    raise FileNotFoundError(f"Hourly cube not found at {p}")


# ---------------------------------------------------------------------------
# Collection-gap detection
# ---------------------------------------------------------------------------

def detect_collection_gaps(
    data: pd.DataFrame,
    threshold: float = 0.05,
    min_loo_mean: int = 50,
) -> pd.DataFrame:
    """Detect (tz_code, cst_day, cst_hour) bins depleted by collection gaps.

    Accepts either an hourly cube (has ``n`` column) or a raw DataFrame.
    Uses ALL rows (no in_week filter when given a cube built from all rows).

    Returns DataFrame with tz_code, cst_day, cst_hour, cst_date, obs, loo_mean, ratio.
    """
    if "n" in data.columns:
        tz_hourly = (
            data.groupby(["tz_code", "cst_day", "cst_hour"])["n"]
            .sum()
            .reset_index()
        )
    else:
        d = data.copy()
        if "cst_day" not in d.columns:
            d["cst_day"] = (d["cst_ts"].dt.day - 12).astype(int)
        tz_hourly = (
            d.groupby(["tz_code", "cst_day", "cst_hour"])
            .size()
            .reset_index(name="n")
        )

    tz_codes = sorted(tz_hourly["tz_code"].unique())
    idx = pd.MultiIndex.from_product(
        [tz_codes, range(7), range(24)],
        names=["tz_code", "cst_day", "cst_hour"],
    )
    tz_hourly = (
        tz_hourly.set_index(["tz_code", "cst_day", "cst_hour"])
        .reindex(idx, fill_value=0)
        .reset_index()
    )

    records: list[dict] = []
    for tz in tz_codes:
        arr = _to_7x24(tz_hourly[tz_hourly["tz_code"] == tz])
        sum_h = arr.sum(axis=0, keepdims=True)
        loo_mean = (sum_h - arr) / 6.0
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(loo_mean > 0, arr / loo_mean, np.inf)
        gap = (loo_mean >= min_loo_mean) & (ratio < threshold)
        days, hours = np.where(gap)
        for d_i, h_i in zip(days, hours):
            records.append({
                "tz_code": int(tz),
                "cst_day": int(d_i),
                "cst_hour": int(h_i),
                "cst_date": DAY_TO_DATE[int(d_i)],
                "obs": int(arr[d_i, h_i]),
                "loo_mean": round(float(loo_mean[d_i, h_i]), 0),
                "ratio": round(float(ratio[d_i, h_i]), 3),
            })

    _GAP_COLS = ["tz_code", "cst_day", "cst_hour", "cst_date", "obs", "loo_mean", "ratio"]
    if not records:
        return pd.DataFrame(columns=_GAP_COLS)
    return pd.DataFrame(records)


def gap_mask(df: pd.DataFrame, gaps: pd.DataFrame | None = None) -> pd.Series:
    """Boolean mask: True for tweets inside detected collection-gap bins.

    Vectorized via integer-encoded key matching.
    """
    if gaps is None or len(gaps) == 0:
        return pd.Series(False, index=df.index)
    cst_day = df["cst_day"] if "cst_day" in df.columns else (df["cst_ts"].dt.day - 12)
    gap_code = (
        gaps["tz_code"].astype(int) * 10000
        + gaps["cst_day"].astype(int) * 100
        + gaps["cst_hour"].astype(int)
    )
    df_code = (
        df["tz_code"].astype(int) * 10000
        + cst_day.astype(int) * 100
        + df["cst_hour"].astype(int)
    )
    return df_code.isin(gap_code.values)


def gap_slot_mask(scores: pd.DataFrame, gaps: pd.DataFrame) -> pd.Series:
    """Boolean mask for 15-min score rows that fall inside gap hour bins."""
    if len(gaps) == 0:
        return pd.Series(False, index=scores.index)
    gap_code = gaps["cst_day"].astype(int) * 100 + gaps["cst_hour"].astype(int)
    score_code = scores["cst_day"].astype(int) * 100 + scores["cst_hour"].astype(int)
    return score_code.isin(gap_code.values)


# ---------------------------------------------------------------------------
# National anomaly scoring (15-minute CST bins)
# ---------------------------------------------------------------------------

def national_15min_scores(
    df: pd.DataFrame,
    gaps: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Score national tweet counts in 15-min CST bins using LOO baselines.

    Uses ALL rows (no in_week filter).  Builds a compact (7, 96) array
    internally — the only touch of the 14M-row frame is one groupby.

    Weekdays are scored LOO against other weekdays.  Weekend days are
    scored against the full weekday baseline (not LOO).
    """
    sub = df
    if "cst_day" not in sub.columns:
        sub = sub.copy()
        sub["cst_day"] = (sub["cst_ts"].dt.day - 12).astype(int)

    slot = sub["cst_hour"] * 4 + sub["cst_ts"].dt.minute // 15
    cube_15 = (
        pd.DataFrame({"cst_day": sub["cst_day"], "slot": slot})
        .groupby(["cst_day", "slot"])
        .size()
        .reset_index(name="count")
    )

    # Pivot to (7, 96) array
    arr = np.zeros((7, 96), dtype=np.float64)
    for _, row in cube_15.iterrows():
        arr[int(row["cst_day"]), int(row["slot"])] = row["count"]

    # Detect gaps if needed
    if gaps is None:
        gaps = detect_collection_gaps(df)

    # Gap mask at slot level: a gap hour affects all 4 slots in it
    gap96 = np.zeros((7, 96), dtype=bool)
    for _, g in gaps.iterrows():
        d, h = int(g["cst_day"]), int(g["cst_hour"])
        gap96[d, h * 4 : h * 4 + 4] = True

    # --- Compute LOO z-scores ---
    wd_idx = np.array(sorted(WEEKDAY_DAYS))   # [2, 3, 4, 5, 6]
    we_idx = np.array(sorted(WEEKEND_DAYS))   # [0, 1]

    z_all = np.full((7, 96), np.nan)
    lm_all = np.full((7, 96), np.nan)
    lv_all = np.full((7, 96), np.nan)
    sg_all = np.full((7, 96), np.nan)

    # Weekday LOO: precompute per-slot sums over non-gap weekdays
    wd_arr = arr[wd_idx, :]                    # (5, 96)
    wd_gap = gap96[wd_idx, :]                  # (5, 96)
    wd_masked = np.where(~wd_gap, wd_arr, np.nan)
    wd_sum = np.nansum(wd_masked, axis=0)      # (96,)
    wd_sum_sq = np.nansum(wd_masked ** 2, axis=0)
    wd_n = np.sum(~wd_gap, axis=0)            # (96,)

    for local_i, day_i in enumerate(wd_idx):
        obs = arr[day_i, :]
        is_valid = ~wd_gap[local_i, :]
        loo_n = wd_n - is_valid.astype(int)
        loo_s = wd_sum - np.where(is_valid, wd_arr[local_i, :], 0.0)
        loo_ss = wd_sum_sq - np.where(is_valid, wd_arr[local_i, :] ** 2, 0.0)

        with np.errstate(divide="ignore", invalid="ignore"):
            lm = loo_s / loo_n
            lv = (loo_ss - loo_n * lm ** 2) / np.maximum(loo_n - 1, 1)
        lv = np.maximum(np.where(np.isfinite(lv), lv, 0.0), 0.0)
        sig = np.sqrt(lv + np.maximum(obs, 1))
        z = np.where((sig > 0) & (loo_n >= 2) & np.isfinite(lm), (obs - lm) / sig, np.nan)

        z_all[day_i] = z
        lm_all[day_i] = np.where(loo_n >= 2, lm, np.nan)
        lv_all[day_i] = np.where(loo_n >= 2, lv, np.nan)
        sg_all[day_i] = np.where(loo_n >= 2, sig, np.nan)

    # Weekend vs weekday baseline (use full weekday set, not LOO)
    with np.errstate(divide="ignore", invalid="ignore"):
        wd_base_mean = wd_sum / wd_n
        wd_base_var = (wd_sum_sq - wd_n * wd_base_mean ** 2) / np.maximum(wd_n - 1, 1)
    wd_base_var = np.maximum(np.where(np.isfinite(wd_base_var), wd_base_var, 0.0), 0.0)

    for day_i in we_idx:
        obs = arr[day_i, :]
        sig = np.sqrt(wd_base_var + np.maximum(obs, 1))
        z = np.where(
            (sig > 0) & (wd_n >= 2) & np.isfinite(wd_base_mean),
            (obs - wd_base_mean) / sig,
            np.nan,
        )
        z_all[day_i] = z
        lm_all[day_i] = np.where(wd_n >= 2, wd_base_mean, np.nan)
        lv_all[day_i] = np.where(wd_n >= 2, wd_base_var, np.nan)
        sg_all[day_i] = np.where(wd_n >= 2, sig, np.nan)

    # Build result DataFrame from arrays
    days_flat = np.repeat(np.arange(7), 96)
    slots_flat = np.tile(np.arange(96), 7)

    result_df = pd.DataFrame({
        "cst_day": days_flat,
        "cst_date": [DAY_TO_DATE[int(d)] for d in days_flat],
        "slot": slots_flat,
        "cst_hour": slots_flat // 4,
        "cst_minute": (slots_flat % 4) * 15,
        "count": arr.ravel().astype(int),
        "is_weekend": np.isin(days_flat, list(WEEKEND_DAYS)),
        "loo_mean": np.round(lm_all.ravel(), 1),
        "loo_std": np.round(np.sqrt(np.where(np.isfinite(lv_all.ravel()), lv_all.ravel(), np.nan)), 1),
        "sigma": np.round(sg_all.ravel(), 1),
        "z": np.round(z_all.ravel(), 3),
        "label": np.where(
            np.isin(days_flat, list(WEEKEND_DAYS)),
            "weekend vs weekday baseline",
            "weekday LOO",
        ),
        "gap": gap96.ravel(),
    })

    # Two-sided p-values and BH FDR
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

    return result_df.sort_values(["cst_day", "slot"]).reset_index(drop=True)


def merge_flagged_windows(scores: pd.DataFrame) -> pd.DataFrame:
    """Merge consecutive flagged 15-min bins into windows.

    Returns DataFrame with cst_date, start_time, end_time, peak_z,
    excess_tweets, n_bins, is_weekend.
    """
    flagged = scores[scores["flagged"] & ~scores["gap"]].sort_values(["cst_day", "slot"])
    if len(flagged) == 0:
        return pd.DataFrame(columns=[
            "cst_date", "start_time", "end_time", "peak_z",
            "excess_tweets", "n_bins", "is_weekend",
        ])

    windows: list[dict] = []
    current: dict | None = None
    for _, row in flagged.iterrows():
        if (
            current is None
            or row["cst_day"] != current["cst_day"]
            or row["slot"] != current["last_slot"] + 1
        ):
            if current is not None:
                windows.append(current)
            current = {
                "cst_day": row["cst_day"],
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
    return result[
        ["cst_date", "start_time", "end_time", "peak_z", "excess_tweets",
         "n_bins", "is_weekend"]
    ].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Regional share-based anomaly scoring (1-hour CST bins, from cube)
# ---------------------------------------------------------------------------

def regional_share_scores(
    cube: pd.DataFrame,
    cell_regions: pd.DataFrame,
    group_col: str = "cluster_name",
    regions: list[str] | None = None,
    min_expected: int = 50,
    denom: str = "tz",
    gaps: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Share-based anomaly scoring for regions from the hourly cube.

    Parameters
    ----------
    cube : hourly cube (lat_idx, lon_idx, tz_code, cst_day, cst_hour, n).
    cell_regions : (lat_idx, lon_idx, cluster_name, dominant_tz, …).
    denom : 'tz' (within-timezone) or 'national'.
    """
    merge_cols = ["lat_idx", "lon_idx"]
    region_cols = [group_col, "dominant_tz"] if "dominant_tz" in cell_regions.columns else [group_col]
    merged = cube.merge(
        cell_regions[merge_cols + region_cols].drop_duplicates(),
        on=merge_cols,
        how="inner",
    )
    merged = merged[merged[group_col].notna() & (merged[group_col] != "")]
    if regions is not None:
        merged = merged[merged[group_col].isin(regions)]
    if len(merged) == 0:
        return pd.DataFrame()

    # Precompute denominators
    if denom == "tz":
        denom_by_tz: dict[int, np.ndarray] = {}
        for tz in cube["tz_code"].unique():
            denom_by_tz[int(tz)] = _to_7x24(cube[cube["tz_code"] == tz])
    else:
        nat_7x24 = _to_7x24(cube)

    # Gap masks per timezone
    gap_by_tz: dict[int, np.ndarray] = {}
    if gaps is not None and len(gaps) > 0:
        for tz in cube["tz_code"].unique():
            gap_by_tz[int(tz)] = _gap_mask_7x24(gaps, tz_code=int(tz))

    all_regions = sorted(merged[group_col].unique())
    results: list[dict] = []

    for region in all_regions:
        reg_sub = merged[merged[group_col] == region]
        region_7x24 = _to_7x24(reg_sub)

        if denom == "tz" and "dominant_tz" in reg_sub.columns:
            tz = int(reg_sub["dominant_tz"].mode().iloc[0])
            d_7x24 = denom_by_tz.get(tz, np.ones((7, 24)))
            gm = gap_by_tz.get(tz, np.zeros((7, 24), dtype=bool))
        else:
            d_7x24 = nat_7x24
            gm = np.zeros((7, 24), dtype=bool)
            tz = 0

        z_arr, shares_arr, loo_mean_arr = _loo_share_z(
            region_7x24, d_7x24, min_expected=min_expected, gap_mask_7x24=gm,
        )

        for d_i in range(7):
            for h_i in range(24):
                if np.isnan(z_arr[d_i, h_i]):
                    continue
                results.append({
                    group_col: region,
                    "cst_day": d_i,
                    "cst_date": DAY_TO_DATE[d_i],
                    "cst_hour": h_i,
                    "observed_share": round(float(shares_arr[d_i, h_i]), 6),
                    "expected_share": round(float(loo_mean_arr[d_i, h_i]), 6),
                    "n_denom": int(d_7x24[d_i, h_i]),
                    "n_region": int(region_7x24[d_i, h_i]),
                    "excess_tweets": round(
                        (shares_arr[d_i, h_i] - loo_mean_arr[d_i, h_i]) * d_7x24[d_i, h_i], 0
                    ),
                    "z": round(float(z_arr[d_i, h_i]), 3),
                    "gap": bool(gm[d_i, h_i]),
                })

    if not results:
        return pd.DataFrame()

    result_df = pd.DataFrame(results)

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
# External-validation helpers (area-based, from cube)
# ---------------------------------------------------------------------------

def _area_7x24_and_denom(
    cube: pd.DataFrame,
    area_cells: pd.DataFrame,
    denom: str = "national",
    tz_code: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (area_7x24, denom_7x24) arrays from cube + area cell list."""
    area_cube = cube.merge(area_cells[["lat_idx", "lon_idx"]], on=["lat_idx", "lon_idx"])
    area_7x24 = _to_7x24(area_cube)
    if denom == "tz" and tz_code is not None:
        d_7x24 = _to_7x24(cube[cube["tz_code"] == tz_code])
    else:
        d_7x24 = _to_7x24(cube)
    return area_7x24, d_7x24


def _all_z_7x24(
    area_7x24: np.ndarray,
    denom_7x24: np.ndarray,
    gap_7x24: np.ndarray,
) -> np.ndarray:
    """Compute LOO share z for every (day, hour). Returns 7×24 z array."""
    with np.errstate(divide="ignore", invalid="ignore"):
        shares = np.where(denom_7x24 > 0, area_7x24 / denom_7x24, 0.0)

    masked = np.where(~gap_7x24, shares, np.nan)
    n_valid = np.sum(~gap_7x24, axis=0)
    sum_h = np.nansum(masked, axis=0)
    sum_sq_h = np.nansum(masked ** 2, axis=0)

    is_valid = (~gap_7x24).astype(np.float64)
    loo_n = n_valid[np.newaxis, :] - is_valid
    loo_sum = sum_h[np.newaxis, :] - np.where(~gap_7x24, shares, 0.0)
    loo_sum_sq = sum_sq_h[np.newaxis, :] - np.where(~gap_7x24, shares ** 2, 0.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        loo_mean = loo_sum / loo_n
        loo_var = (loo_sum_sq - loo_n * loo_mean ** 2) / np.maximum(loo_n - 1, 1)
    loo_var = np.maximum(np.where(np.isfinite(loo_var), loo_var, 0.0), 0.0)

    p = np.maximum(np.where(np.isfinite(loo_mean), loo_mean, 0.0), 1e-10)
    binom_var = p * (1 - p) / np.maximum(denom_7x24, 1)
    sigma = np.sqrt(loo_var + binom_var)

    with np.errstate(divide="ignore", invalid="ignore"):
        z = (shares - loo_mean) / sigma

    invalid = gap_7x24 | (loo_n < 2) | ~np.isfinite(z)
    return np.where(invalid, np.nan, z)


def area_share_z(
    cube: pd.DataFrame,
    area_cells: pd.DataFrame,
    cst_day: int,
    hour_start: int,
    hour_end: int,
    denom: str = "national",
    tz_code: int | None = None,
    gaps: pd.DataFrame | None = None,
) -> dict:
    """Share-based z for an area in a time window from the hourly cube.

    area_cells: DataFrame with lat_idx, lon_idx columns.
    """
    area_7x24, d_7x24 = _area_7x24_and_denom(cube, area_cells, denom, tz_code)
    gm = _gap_mask_7x24(gaps) if gaps is not None else np.zeros((7, 24), dtype=bool)
    z_7x24 = _all_z_7x24(area_7x24, d_7x24, gm)

    with np.errstate(divide="ignore", invalid="ignore"):
        shares = np.where(d_7x24 > 0, area_7x24 / d_7x24, 0.0)

    target_hours = list(range(hour_start, min(hour_end + 1, 24)))
    hourly_zs = [
        float(z_7x24[cst_day, h])
        for h in target_hours
        if np.isfinite(z_7x24[cst_day, h])
    ]

    obs_share = float(np.mean([
        shares[cst_day, h] for h in target_hours if not gm[cst_day, h]
    ])) if target_hours else 0.0

    exp_shares = []
    for h in target_hours:
        vals = [shares[d, h] for d in range(7) if d != cst_day and not gm[d, h]]
        if vals:
            exp_shares.append(np.mean(vals))
    exp_share = float(np.mean(exp_shares)) if exp_shares else 0.0

    return {
        "observed_share": round(obs_share, 6),
        "expected_share": round(exp_share, 6),
        "z": round(float(np.mean(hourly_zs)) if hourly_zs else 0.0, 3),
        "max_hourly_z": round(float(max(hourly_zs)) if hourly_zs else 0.0, 3),
        "hourly_zs": hourly_zs,
    }


def null_rate_for_area(
    cube: pd.DataFrame,
    area_cells: pd.DataFrame,
    game_day: int,
    game_hour_start: int,
    game_hour_end: int,
    window_len: int = 5,
    denom: str = "national",
    tz_code: int | None = None,
    gaps: pd.DataFrame | None = None,
) -> dict:
    """Empirical null distribution of max signed hourly z for an area.

    Slides a *window_len*-hour window by 1 hour across all 7 days, excluding
    windows that overlap the game window.  Reports per-area p-value and
    false-alarm rate.
    """
    area_7x24, d_7x24 = _area_7x24_and_denom(cube, area_cells, denom, tz_code)
    gm = _gap_mask_7x24(gaps) if gaps is not None else np.zeros((7, 24), dtype=bool)
    z_7x24 = _all_z_7x24(area_7x24, d_7x24, gm)

    game_hours = set(range(game_hour_start, min(game_hour_end + 1, 24)))

    # Observed max signed z in game window
    obs_zs = [
        z_7x24[game_day, h] for h in game_hours if np.isfinite(z_7x24[game_day, h])
    ]
    obs_max_z = float(max(obs_zs)) if obs_zs else 0.0

    # Null windows
    null_max_zs: list[float] = []
    for d in range(7):
        for start_h in range(24 - window_len + 1):
            window_hours = set(range(start_h, start_h + window_len))
            if d == game_day and window_hours & game_hours:
                continue
            if any(gm[d, h] for h in window_hours):
                continue
            w_zs = [
                z_7x24[d, h] for h in window_hours if np.isfinite(z_7x24[d, h])
            ]
            if w_zs:
                null_max_zs.append(float(max(w_zs)))

    if null_max_zs:
        p_emp = sum(1 for z in null_max_zs if z >= obs_max_z) / len(null_max_zs)
    else:
        p_emp = np.nan

    return {
        "obs_max_z": round(obs_max_z, 3),
        "n_null_windows": len(null_max_zs),
        "null_mean": round(float(np.mean(null_max_zs)), 3) if null_max_zs else np.nan,
        "null_max": round(float(max(null_max_zs)), 3) if null_max_zs else np.nan,
        "p_empirical": round(float(p_emp), 4) if not np.isnan(p_emp) else np.nan,
        "false_alarm_rate": round(
            sum(1 for z in null_max_zs if z >= 2.5) / len(null_max_zs), 3
        ) if null_max_zs else np.nan,
    }
