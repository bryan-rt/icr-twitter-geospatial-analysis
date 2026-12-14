"""Download the UCI Twitter Geospatial dataset and cache as Parquet."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

from twitter_geo.grid import assign_cell_indices
from twitter_geo.timeutils import TZ_OFFSET_HOURS, coverage_mask, in_analysis_week

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/1050/"
    "twitter+geospatial+data.zip"
)
PARQUET_NAME = "tweets.parquet"
ZIP_NAME = "twitter geospatial data.zip"

_REQUIRED_COLS = {"covered", "in_week", "lat_idx", "lon_idx", "cst_day"}


def download_dataset(dest_dir: str | Path) -> Path:
    """Download the dataset zip if not already present. Returns the zip path."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / ZIP_NAME
    if zip_path.exists():
        if not zipfile.is_zipfile(zip_path):
            raise ValueError(f"{zip_path} exists but is not a valid zip file")
        return zip_path
    resp = requests.get(DATASET_URL, timeout=300)
    resp.raise_for_status()
    zip_path.write_bytes(resp.content)
    if not zipfile.is_zipfile(zip_path):
        zip_path.unlink()
        raise ValueError("Downloaded file is not a valid zip")
    return zip_path


def _read_csv_from_zip(zip_path: Path) -> pd.DataFrame:
    """Read the CSV from the (possibly nested) zip archive."""
    with zipfile.ZipFile(zip_path) as outer:
        names = outer.namelist()
        csv_names = [n for n in names if n.lower().endswith(".csv")]
        if csv_names:
            with outer.open(csv_names[0]) as f:
                return pd.read_csv(f)
        inner_zips = [n for n in names if n.lower().endswith(".zip")]
        for inner_name in inner_zips:
            with outer.open(inner_name) as f:
                inner_bytes = io.BytesIO(f.read())
            with zipfile.ZipFile(inner_bytes) as inner:
                csv_names = [
                    n for n in inner.namelist() if n.lower().endswith(".csv")
                ]
                if csv_names:
                    with inner.open(csv_names[0]) as cf:
                        return pd.read_csv(cf)
    raise FileNotFoundError("No CSV found inside the zip archive")


def _build_df(zip_path: Path) -> pd.DataFrame:
    """Parse raw CSV into the full DataFrame with all derived columns."""
    df = _read_csv_from_zip(zip_path)

    # Rename columns to standard names
    df.columns = [c.strip().lower() for c in df.columns]
    rename = {}
    for c in df.columns:
        if "long" in c:
            rename[c] = "longitude"
        elif "lat" in c:
            rename[c] = "latitude"
        elif "time" in c and "zone" not in c:
            rename[c] = "timestamp"
        elif "zone" in c:
            rename[c] = "tz_code"
    df = df.rename(columns=rename)

    # Parse timestamp via string -> CST datetime
    df["cst_ts"] = pd.to_datetime(
        df["timestamp"].astype(str), format="%Y%m%d%H%M%S"
    )
    df["cst_date"] = df["cst_ts"].dt.date
    df["cst_hour"] = df["cst_ts"].dt.hour

    # Local time
    offsets = df["tz_code"].map(TZ_OFFSET_HOURS)
    df["local_ts"] = df["cst_ts"] + pd.to_timedelta(offsets, unit="h")
    df["local_date"] = df["local_ts"].dt.date
    df["local_hour"] = df["local_ts"].dt.hour
    df["local_dow"] = df["local_ts"].dt.dayofweek  # 0=Mon
    df["is_weekend_local"] = df["local_dow"].isin([5, 6])  # Sat=5, Sun=6

    # Coverage and analysis-week flags
    df["covered"] = coverage_mask(df)
    df["in_week"] = in_analysis_week(df)

    # Cell indices for the 0.25° grid
    df = assign_cell_indices(df)

    # Integer day index: 0 = Sat Jan 12, …, 6 = Fri Jan 18
    df["cst_day"] = (df["cst_ts"].dt.day - 12).astype("int8")

    return df


def load_tweets(dest_dir: str | Path = "data") -> pd.DataFrame:
    """Load tweets with derived time columns. Uses Parquet cache if available."""
    dest_dir = Path(dest_dir)
    parquet_path = dest_dir / PARQUET_NAME

    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
        if _REQUIRED_COLS.issubset(df.columns):
            return df
        # Cache is stale — rebuild
        parquet_path.unlink()

    zip_path = download_dataset(dest_dir)
    df = _build_df(zip_path)
    df.to_parquet(parquet_path, index=False)
    return df
